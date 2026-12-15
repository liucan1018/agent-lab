"""跟踪任务进度、补充要求、后续队列和模型用量。"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from core.context import estimate_tokens
from core.session.entries import CompactionEntry, MessageEntry
from core.session.session import Session

from .plans import WorkMode

ProgressStatus = Literal[
    "queued",
    "running",
    "waiting_approval",
    "stopping",
    "completed",
    "aborted",
    "error",
    "interrupted",
]
SteerStatus = Literal["queued", "delivered", "undelivered"]
QueueItemStatus = Literal["queued", "running", "completed", "cancelled", "failed"]
UsageStatus = Literal["none", "complete", "partial", "missing"]


def _as_nonneg_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


@dataclass
class PricingConfig:
    """只有币种、生效时间和单价等信息齐全时才估算费用。"""

    currency: str
    effective_at: str
    input_per_million: float
    output_per_million: float
    cache_read_per_million: float | None = None
    source: str = ""

    def is_valid(self) -> bool:
        return (
            bool(self.currency.strip())
            and bool(self.effective_at.strip())
            and self.input_per_million >= 0
            and self.output_per_million >= 0
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "currency": self.currency,
            "effective_at": self.effective_at,
            "input_per_million": self.input_per_million,
            "output_per_million": self.output_per_million,
            "cache_read_per_million": self.cache_read_per_million,
            "source": self.source,
        }


@dataclass
class UsageBucket:
    """按统计维度累计模型用量，区分供应商未返回用量和实际用量为零。"""

    calls: int = 0
    usage_returned_calls: int = 0
    missing_usage_calls: int = 0
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    cache_read_tokens: int | None = None
    cache_hit_denominator: int = 0
    cache_hit_unknown_denominator: bool = False
    duration_ms: int = 0

    def record(self, usage: dict[str, Any] | None, *, duration_ms: int | None = None) -> None:
        self.calls += 1
        if isinstance(duration_ms, int) and duration_ms >= 0:
            self.duration_ms += duration_ms

        if not isinstance(usage, dict) or not usage:
            self.missing_usage_calls += 1
            return

        prompt = _as_nonneg_int(usage.get("prompt_tokens"))
        if prompt is None:
            prompt = _as_nonneg_int(usage.get("input_tokens"))

        completion = _as_nonneg_int(usage.get("completion_tokens"))
        if completion is None:
            completion = _as_nonneg_int(usage.get("output_tokens"))

        total = _as_nonneg_int(usage.get("total_tokens"))
        if total is None and prompt is not None and completion is not None:
            total = prompt + completion

        cached = _as_nonneg_int(usage.get("cache_read_tokens"))
        if cached is None:
            cached = _as_nonneg_int(usage.get("prompt_cache_hit_tokens"))

        if prompt is None and completion is None and total is None:
            self.missing_usage_calls += 1
            return

        self.usage_returned_calls += 1
        if prompt is not None:
            self.input_tokens = (self.input_tokens or 0) + prompt
        if completion is not None:
            self.output_tokens = (self.output_tokens or 0) + completion
        if total is not None:
            self.total_tokens = (self.total_tokens or 0) + total
        if cached is not None:
            self.cache_read_tokens = (self.cache_read_tokens or 0) + cached
            # 任一命中记录缺少有效输入总量时，汇总命中率也无法可靠计算。
            if prompt is not None and prompt > 0:
                self.cache_hit_denominator += prompt
            else:
                self.cache_hit_unknown_denominator = True

    def merge(self, other: UsageBucket) -> None:
        self.calls += other.calls
        self.usage_returned_calls += other.usage_returned_calls
        self.missing_usage_calls += other.missing_usage_calls
        self.duration_ms += other.duration_ms
        if other.input_tokens is not None:
            self.input_tokens = (self.input_tokens or 0) + other.input_tokens
        if other.output_tokens is not None:
            self.output_tokens = (self.output_tokens or 0) + other.output_tokens
        if other.total_tokens is not None:
            self.total_tokens = (self.total_tokens or 0) + other.total_tokens
        if other.cache_read_tokens is not None:
            self.cache_read_tokens = (self.cache_read_tokens or 0) + other.cache_read_tokens
        self.cache_hit_denominator += other.cache_hit_denominator
        if other.cache_hit_unknown_denominator:
            self.cache_hit_unknown_denominator = True

    @property
    def usage_status(self) -> UsageStatus:
        if self.calls == 0:
            return "none"
        if self.usage_returned_calls == 0:
            return "missing"
        if self.missing_usage_calls > 0:
            return "partial"
        return "complete"

    @property
    def cache_hit_rate(self) -> float | None:
        if (
            self.cache_read_tokens is None
            or self.cache_hit_unknown_denominator
            or self.cache_hit_denominator <= 0
        ):
            return None
        return round(min(1.0, max(0.0, self.cache_read_tokens / self.cache_hit_denominator)), 4)

    def to_dict(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "usage_returned_calls": self.usage_returned_calls,
            "missing_usage_calls": self.missing_usage_calls,
            "usage_status": self.usage_status,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_hit_rate": self.cache_hit_rate,
            "duration_ms": self.duration_ms,
        }


@dataclass
class UsageTracker:
    """分别统计主模型、摘要和子代理的用量。"""

    main: UsageBucket = field(default_factory=UsageBucket)
    summary: UsageBucket = field(default_factory=UsageBucket)
    subagent: UsageBucket = field(default_factory=UsageBucket)
    compaction_count: int = 0
    started_at: float | None = None
    ended_at: float | None = None
    pricing: PricingConfig | None = None

    def record_main(self, usage: dict[str, Any] | None, *, duration_ms: int | None = None) -> None:
        self.main.record(usage, duration_ms=duration_ms)

    def record_summary(self, usage: dict[str, Any] | None, *, duration_ms: int | None = None) -> None:
        self.compaction_count += 1
        self.summary.record(usage, duration_ms=duration_ms)

    def record_subagent(self, usage: dict[str, Any] | None, *, duration_ms: int | None = None) -> None:
        self.subagent.record(usage, duration_ms=duration_ms)

    def total_bucket(self) -> UsageBucket:
        total = UsageBucket()
        total.merge(self.main)
        total.merge(self.summary)
        total.merge(self.subagent)
        return total

    def estimate_cost(self) -> dict[str, Any] | None:
        """仅在计价配置可追溯且用量完整时估算费用，供界面与实际账单分开展示。"""
        if self.pricing is None or not self.pricing.is_valid():
            return None
        total = self.total_bucket()
        if total.usage_status != "complete" or total.input_tokens is None or total.output_tokens is None:
            return None
        cached = total.cache_read_tokens or 0
        uncached_input = max(0, total.input_tokens - cached)
        cache_rate = (
            self.pricing.cache_read_per_million
            if self.pricing.cache_read_per_million is not None
            else self.pricing.input_per_million
        )
        estimated = (
            (uncached_input / 1_000_000.0) * self.pricing.input_per_million
            + (cached / 1_000_000.0) * cache_rate
            + (total.output_tokens / 1_000_000.0) * self.pricing.output_per_million
        )
        return {
            "estimated_amount": round(estimated, 6),
            "currency": self.pricing.currency,
            "effective_at": self.pricing.effective_at,
            "source": self.pricing.source,
            "note": "估算费用仅供参考，不代表供应商实际账单。",
            "actual_billing": None,
        }

    def to_dict(self) -> dict[str, Any]:
        total = self.total_bucket()
        wall_ms = total.duration_ms
        if self.started_at is not None:
            end = self.ended_at if self.ended_at is not None else time.time()
            wall_ms = max(wall_ms, max(0, int((end - self.started_at) * 1000)))
        return {
            "main": self.main.to_dict(),
            "summary": self.summary.to_dict(),
            "subagent": self.subagent.to_dict(),
            "total": total.to_dict(),
            "compaction_count": self.compaction_count,
            "duration_ms": wall_ms,
            "cost_estimate": self.estimate_cost(),
        }


def aggregate_session_usage(session: Session) -> dict[str, Any]:
    """从 JSONL 会话树与归属子代理会话中汇总会话级用量（区分主模型、摘要、子代理）。"""
    tracker = UsageTracker()
    for entry in session.tree.get_current_path():
        if isinstance(entry, MessageEntry) and entry.message.role == "assistant":
            meta = entry.message.metadata or {}
            dur = meta.get("duration_ms")
            tracker.record_main(
                meta.get("usage") if isinstance(meta.get("usage"), dict) else None,
                duration_ms=dur if isinstance(dur, int) else None,
            )

    for entry in session.tree.entries.values():
        if isinstance(entry, CompactionEntry):
            md = entry.metadata or {}
            dur = md.get("duration_ms")
            tracker.record_summary(
                md.get("summary_usage") if isinstance(md.get("summary_usage"), dict) else None,
                duration_ms=dur if isinstance(dur, int) else None,
            )

    subagents_dir = session.path.parent / "subagents"
    if subagents_dir.is_dir() and not subagents_dir.is_symlink():
        for child_path in sorted(subagents_dir.glob("*.jsonl")):
            if child_path.is_symlink() or not child_path.is_file():
                continue
            try:
                raw_lines = child_path.read_text(encoding="utf-8").splitlines()
                if not raw_lines:
                    continue
                header = json.loads(raw_lines[0])
                meta = header.get("metadata") if isinstance(header, dict) else None
                if not isinstance(meta, dict) or meta.get("parent_session_id") != session.id:
                    continue
                child = Session.load(child_path, workspace=session.workspace)
                for entry in child.tree.get_current_path():
                    if isinstance(entry, MessageEntry) and entry.message.role == "assistant":
                        m = entry.message.metadata or {}
                        dur = m.get("duration_ms")
                        tracker.record_subagent(
                            m.get("usage") if isinstance(m.get("usage"), dict) else None,
                            duration_ms=dur if isinstance(dur, int) else None,
                        )
            except (OSError, ValueError):
                continue

    return tracker.to_dict()


def build_context_snapshot(agent: Any, session: Session) -> dict[str, Any]:
    """汇总当前预算、估算用量、最近一次压缩前后的用量和覆盖范围。"""
    ctx = agent.context_manager
    messages = list(getattr(agent, "messages", []) or [])
    estimated = ctx.context_tokens
    if estimated <= 0 and messages:
        estimated = estimate_tokens(messages)
    latest_compaction = session.get_latest_compaction_info()
    cache = getattr(ctx, "_cache", None)
    covered_count = (
        cache.covered_count
        if cache is not None
        else (latest_compaction.get("covered_count", 0) if latest_compaction else 0)
    )
    return {
        "estimated_tokens": estimated,
        "budget": ctx.budget,
        "threshold": ctx.budget_threshold,
        "keep_recent_tokens": ctx.keep_recent_tokens,
        "has_cache": cache is not None or latest_compaction is not None,
        "covered_count": covered_count,
        "compaction_floor": session.compaction_floor,
        "message_count": len(session.get_current_path_message_entries(hydrate_images=False)),
        "last_compaction": latest_compaction,
    }


@dataclass
class SteerRecord:
    """记录补充要求的排队、送达或未送达状态。"""

    steer_id: str
    task_id: str
    content: str
    status: SteerStatus = "queued"
    client_request_id: str | None = None
    created_at: float = field(default_factory=time.time)
    delivered_at: float | None = None
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "steer_id": self.steer_id,
            "task_id": self.task_id,
            "content": self.content,
            "status": self.status,
            "client_request_id": self.client_request_id,
            "created_at": self.created_at,
            "delivered_at": self.delivered_at,
            "reason": self.reason,
        }


@dataclass
class QueuedTaskItem:
    """当前任务结束后独立启动的队列项，拥有自己的检查点。"""

    queue_id: str
    session_id: str
    message: str
    mode: WorkMode = "agent"
    context_refs: list[dict[str, Any]] = field(default_factory=list)
    client_request_id: str | None = None
    status: QueueItemStatus = "queued"
    task_id: str | None = None
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "queue_id": self.queue_id,
            "session_id": self.session_id,
            "message": self.message,
            "mode": self.mode,
            "context_refs": list(self.context_refs),
            "client_request_id": self.client_request_id,
            "status": self.status,
            "task_id": self.task_id,
            "created_at": self.created_at,
        }


def describe_tool_activity(tool_name: str, args: dict[str, Any]) -> tuple[str, str | None]:
    """根据工具调用生成活动说明和关联文件路径。"""
    raw_path = args.get("path")
    rel_path = str(raw_path).strip() if isinstance(raw_path, str) and raw_path.strip() else None
    if tool_name == "read_file":
        return (f"正在读取文件 {rel_path}" if rel_path else "正在读取文件"), rel_path
    if tool_name == "write_file":
        return (f"正在写入文件 {rel_path}" if rel_path else "正在写入文件"), rel_path
    if tool_name == "edit_file":
        return (f"正在修改文件 {rel_path}" if rel_path else "正在修改文件"), rel_path
    if tool_name == "ls":
        return (f"正在列出目录 {rel_path}" if rel_path else "正在列出目录"), rel_path
    if tool_name == "find":
        return "正在查找工作区文件", rel_path
    if tool_name == "grep":
        pattern = str(args.get("pattern") or "").strip()
        return (f"正在搜索代码 {pattern[:32]}" if pattern else "正在搜索代码"), rel_path
    if tool_name == "bash":
        cmd = str(args.get("command") or "").strip().splitlines()[0] if args.get("command") else ""
        return (f"正在执行命令 {cmd[:48]}" if cmd else "正在执行命令"), None
    if tool_name == "task":
        return "正在运行子代理任务", None
    return f"正在调用工具 {tool_name}", rel_path


@dataclass
class TaskProgressTracker:
    """只报告已观察到的执行进度，不推算完成百分比或剩余时间。"""

    task_id: str
    session_id: str
    mode: WorkMode
    max_turns: int
    plan_id: str | None = None
    plan_version: int | None = None
    plan_steps: list[str] = field(default_factory=list)
    status: ProgressStatus = "running"
    activity: str = "正在准备执行任务"
    iteration: int = 0
    started_at: float = field(default_factory=time.time)
    ended_at: float | None = None
    stopping: bool = False
    touched_files: list[str] = field(default_factory=list)
    active_tools: dict[str, dict[str, Any]] = field(default_factory=dict)
    tool_failures: list[dict[str, Any]] = field(default_factory=list)
    retry_state: dict[str, Any] | None = None
    side_effects: dict[str, Any] | None = None

    def touch_file(self, rel_path: str | None) -> None:
        if rel_path and rel_path not in self.touched_files:
            self.touched_files.append(rel_path)

    def on_turn_start(self, iteration: int) -> None:
        self.iteration = iteration
        if not self.stopping:
            self.status = "running"
            self.activity = f"第 {iteration} 轮 · 正在等待模型响应"

    def on_tool_start(self, tool_call_id: str, tool_name: str, args: dict[str, Any]) -> None:
        activity, rel_path = describe_tool_activity(tool_name, args)
        self.touch_file(rel_path)
        self.active_tools[tool_call_id] = {
            "tool_call_id": tool_call_id,
            "tool_name": tool_name,
            "path": rel_path,
            "activity": activity,
            "status": "running",
            "started_at": time.time(),
        }
        if not self.stopping:
            self.activity = activity

    def on_tool_end(self, tool_call_id: str, tool_name: str, is_error: bool, result: str) -> None:
        entry = self.active_tools.pop(tool_call_id, None)
        if is_error:
            self.tool_failures.append(
                {
                    "tool_call_id": tool_call_id,
                    "tool_name": tool_name,
                    "path": entry.get("path") if entry else None,
                    "summary": result[:200],
                    "timestamp": time.time(),
                }
            )
            if len(self.tool_failures) > 20:
                del self.tool_failures[:-20]
        if not self.stopping:
            if self.active_tools:
                first = next(iter(self.active_tools.values()))
                self.activity = str(first.get("activity") or "正在执行工具")
            else:
                self.activity = "正在汇总工具结果"

    def on_waiting_approval(self, tool_name: str, rel_path: str | None) -> None:
        self.touch_file(rel_path)
        if not self.stopping:
            self.status = "waiting_approval"
            target = f" {rel_path}" if rel_path else ""
            self.activity = f"等待确认：{tool_name}{target}"

    def on_approval_resolved(self, *, remaining_pending: int) -> None:
        if self.stopping:
            return
        if remaining_pending == 0:
            self.status = "running"
            self.activity = "已收到审批决定，继续执行"

    def on_retry_start(self, attempt: int, max_attempts: int, delay_ms: int, error_message: str) -> None:
        self.retry_state = {
            "active": True,
            "attempt": attempt,
            "max_attempts": max_attempts,
            "delay_ms": delay_ms,
            "error_message": error_message,
        }
        if not self.stopping:
            self.activity = f"请求重试中（第 {attempt}/{max_attempts} 次）"

    def on_retry_end(self, success: bool, attempt: int, final_error: str | None) -> None:
        self.retry_state = {
            "active": False,
            "attempt": attempt,
            "success": success,
            "final_error": final_error,
        }

    def mark_stopping(self) -> None:
        self.stopping = True
        self.status = "stopping"
        self.activity = "正在停止任务，等待安全收尾"

    def finish(self, status: ProgressStatus, *, side_effects: dict[str, Any] | None = None) -> None:
        self.status = status
        self.stopping = False
        self.ended_at = time.time()
        self.active_tools.clear()
        self.side_effects = side_effects
        labels = {
            "completed": "已完成",
            "aborted": "已停止",
            "error": "执行出错",
            "interrupted": "已中断",
        }
        self.activity = labels.get(status, status)

    def to_dict(self) -> dict[str, Any]:
        end = self.ended_at if self.ended_at is not None else time.time()
        return {
            "task_id": self.task_id,
            "session_id": self.session_id,
            "mode": self.mode,
            "status": self.status,
            "activity": self.activity,
            "iteration": self.iteration,
            "max_turns": self.max_turns,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "elapsed_ms": max(0, int((end - self.started_at) * 1000)),
            "stopping": self.stopping,
            "plan_id": self.plan_id,
            "plan_version": self.plan_version,
            "plan_steps": list(self.plan_steps),
            "plan_steps_total": len(self.plan_steps) if self.plan_steps else None,
            "touched_files": list(self.touched_files),
            "active_tools": list(self.active_tools.values()),
            "tool_failures": list(self.tool_failures),
            "retry_state": self.retry_state,
            "side_effects": self.side_effects,
        }


def make_queue_item(
    session_id: str,
    message: str,
    *,
    mode: WorkMode = "agent",
    context_refs: list[dict[str, Any]] | None = None,
    client_request_id: str | None = None,
) -> QueuedTaskItem:
    return QueuedTaskItem(
        queue_id=f"q-{uuid4().hex[:10]}",
        session_id=session_id,
        message=message,
        mode=mode,
        context_refs=list(context_refs or []),
        client_request_id=client_request_id,
    )
