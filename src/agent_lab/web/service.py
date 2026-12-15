"""按会话管理后台任务、审批、检查点和可重连的事件流。"""

from __future__ import annotations

import asyncio
import contextlib
import difflib
import json
import time
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from core.agent import Agent
from core.events import (
    AgentEnd,
    AutoRetryEnd,
    AutoRetryStart,
    ContextCompacted,
    MessageEnd,
    ToolExecutionEnd,
    ToolExecutionStart,
    TurnStart,
)
from core.hooks import HookResult, ToolCallHook
from core.session import Session
from llm.providers.registry import PROVIDER_REGISTRY

from ..app import CodingAssistant, CodingAssistantConfig
from ..tools._workspace import (
    is_probably_binary,
    read_text_safely,
    resolve_workspace_path,
    to_relative_posix,
)
from .checkpoints import (
    ACTIVE_TASK_CONTEXT,
    ActiveTaskContext,
    CheckpointManager,
    file_sha256,
    sha256_bytes,
)
from .event_stream import SessionEventStream
from .models import WebModels
from .plans import PlanManager, PlanValidationError, WorkMode, mode_system_instructions
from .schemas import (
    ConfigUpdateRequest,
    HealthResponse,
    PendingApprovalInfo,
    SessionMessagesResponse,
    SessionSummary,
    ToolInfo,
    serialize_agent_event,
)
from .sessions_v04 import (
    annotate_timeline_messages,
    export_session_markdown,
    generate_local_title,
    is_before_compaction_floor,
    preview_rewind,
    search_project_sessions,
    validate_branch_point,
)
from .telemetry import (
    QueuedTaskItem,
    SteerRecord,
    TaskProgressTracker,
    UsageTracker,
    aggregate_session_usage,
    build_context_snapshot,
    make_queue_item,
)
from .workspace_files import resolve_context_references

MAX_CACHED_RUNTIMES = 32
MAX_APPROVAL_PREVIEW_CHARS = 16_000
MAX_APPROVAL_DIFF_LINES = 120


_APPROVAL_STRICTNESS: dict[str, int] = {
    "auto": 0,
    "safe": 1,
    "ask": 2,
}


class RunInProgressError(RuntimeError):
    """目标会话或全局配置更新存在运行中任务时抛出的冲突异常。"""


class SessionBranchError(RuntimeError):
    """会话分叉或回退违反工具调用配对或压缩下限时抛出的冲突异常。"""


_UNSET: Any = object()


@dataclass
class _PendingApproval:
    """单次挂起的工具审批请求。"""

    approval_id: str
    session_id: str
    task_id: str | None
    tool_name: str
    args: dict[str, Any]
    relative_path: str | None
    operation_type: Literal["create", "modify", "command", "other"]
    preview_diff: str | None
    full_content_preview: str | None
    impact_note: str | None
    file_sha256_before: str | None
    args_hash: str
    timestamp: float
    future: asyncio.Future[tuple[bool, str | None]]


@dataclass
class _SessionRuntime:
    """单个会话的独立运行态（与 HTTP/SSE 连接生命周期解耦）。"""

    session_id: str
    session: Session
    agent: Agent
    agent_mode: WorkMode = "agent"
    agent_has_plan: bool = False
    initialized: bool = False
    running: bool = False
    stopping: bool = False
    active_task_id: str | None = None
    last_task_id: str | None = None
    active_mode: WorkMode = "agent"
    run_task: asyncio.Task[None] | None = None
    stream: SessionEventStream = field(default_factory=SessionEventStream)
    pending_approvals: dict[str, _PendingApproval] = field(default_factory=dict)
    tool_starts: dict[str, tuple[float, str, dict[str, Any]]] = field(default_factory=dict)
    rejected_verifications: set[str] = field(default_factory=set)
    progress: TaskProgressTracker | None = None
    task_usage: UsageTracker | None = None
    steers: list[SteerRecord] = field(default_factory=list)
    task_queue: list[QueuedTaskItem] = field(default_factory=list)
    queue_paused: bool = False
    queue_pause_reason: str | None = None
    queue_dispatch_task: asyncio.Task[None] | None = None
    turn_started_mono: float | None = None
    last_accessed: float = field(default_factory=time.monotonic)


def _build_approval_preview(
    workspace: Path,
    tool_name: str,
    args: dict[str, Any],
) -> tuple[str | None, Literal["create", "modify", "command", "other"], str | None, str | None, str | None, str | None]:
    """为审批卡片生成操作预览，并记录目标文件指纹供批准时复核。"""
    if tool_name == "bash":
        cmd = str(args.get("command", ""))
        return (
            None,
            "command",
            cmd or None,
            None,
            "Shell 命令产生的外部变更无法通过检查点自动撤销。",
            None,
        )

    if tool_name not in ("write_file", "edit_file"):
        return None, "other", None, None, None, None

    raw_path = str(args.get("path", "")).strip()
    if not raw_path:
        return None, "other", None, None, None, None

    try:
        target = resolve_workspace_path(workspace, raw_path)
        rel = to_relative_posix(workspace, target)
    except ValueError:
        return raw_path, "modify", None, None, "目标路径超出工作区范围，执行时将被拒绝。", None

    existed = target.exists() and target.is_file()
    current_sha = file_sha256(target)
    before_text = read_text_safely(target) if existed and not is_probably_binary(target) else ""

    if tool_name == "write_file":
        op_type: Literal["create", "modify"] = "modify" if existed else "create"
        new_content = str(args.get("content", ""))
        diff_lines = list(
            difflib.unified_diff(
                before_text.splitlines() if existed else [],
                new_content.splitlines(),
                fromfile=f"a/{rel}" if existed else "/dev/null",
                tofile=f"b/{rel}",
                lineterm="",
                n=2,
            )
        )
        if len(diff_lines) > MAX_APPROVAL_DIFF_LINES:
            omitted = len(diff_lines) - MAX_APPROVAL_DIFF_LINES
            diff_lines = diff_lines[:MAX_APPROVAL_DIFF_LINES] + [f"... ({omitted} more diff lines omitted)"]
        preview_diff = "\n".join(diff_lines) if diff_lines else "(no changes)"
        full_preview = (
            new_content[:MAX_APPROVAL_PREVIEW_CHARS]
            + (f"\n... (truncated at {MAX_APPROVAL_PREVIEW_CHARS} chars)" if len(new_content) > MAX_APPROVAL_PREVIEW_CHARS else "")
        )
        impact = (
            "将新建文件；写入前会记录检查点，可在任务变更中安全移除。"
            if not existed
            else "将覆盖现有文件；首次写入前会保存原件检查点，支持安全撤销。"
        )
        return rel, op_type, preview_diff, full_preview, impact, current_sha

    old_text = str(args.get("old_text", ""))
    new_text = str(args.get("new_text", ""))
    replace_all = bool(args.get("replace_all", False))
    after_text = before_text
    if old_text and existed:
        effective_old = old_text
        effective_new = new_text
        if before_text.count(effective_old) == 0 and "\r\n" in before_text and "\r\n" not in old_text and "\n" in old_text:
            effective_old = old_text.replace("\n", "\r\n")
            effective_new = new_text.replace("\r\n", "\n").replace("\n", "\r\n")
        after_text = (
            before_text.replace(effective_old, effective_new)
            if replace_all
            else before_text.replace(effective_old, effective_new, 1)
        )
    diff_lines = list(
        difflib.unified_diff(
            before_text.splitlines(),
            after_text.splitlines(),
            fromfile=f"a/{rel}",
            tofile=f"b/{rel}",
            lineterm="",
            n=2,
        )
    )
    if len(diff_lines) > MAX_APPROVAL_DIFF_LINES:
        omitted = len(diff_lines) - MAX_APPROVAL_DIFF_LINES
        diff_lines = diff_lines[:MAX_APPROVAL_DIFF_LINES] + [f"... ({omitted} more diff lines omitted)"]
    preview_diff = "\n".join(diff_lines) if diff_lines else "(no changes or target snippet not matched)"
    full_preview = (
        after_text[:MAX_APPROVAL_PREVIEW_CHARS]
        + (f"\n... (truncated at {MAX_APPROVAL_PREVIEW_CHARS} chars)" if len(after_text) > MAX_APPROVAL_PREVIEW_CHARS else "")
    )
    impact = "将编辑现有文件；首次写入前会保存原件检查点，支持安全撤销。"
    return rel, "modify", preview_diff, full_preview, impact, current_sha


class WebAgentService:
    """协调同一项目内的多个会话，后台任务的生命周期独立于浏览器连接。"""

    def __init__(
        self,
        config: CodingAssistantConfig | None = None,
        *,
        assistant: CodingAssistant | None = None,
        llm: Any | None = None,
    ) -> None:
        self.models = llm if isinstance(llm, WebModels) else None
        self._project_id = ""
        self.session_writable = True
        self.compacting: set[str] = set()
        self._runtimes: dict[str, _SessionRuntime] = {}
        self._approval_index: dict[str, str] = {}
        self._resolved_approvals: dict[str, str] = {}

        if assistant is not None:
            self.assistant = assistant
        else:
            self.assistant = CodingAssistant(
                config or CodingAssistantConfig(),
                llm=llm,
                lazy_session=True,
            )

        self.checkpoints = CheckpointManager(self.assistant.workspace, self._project_id)
        self.plans = PlanManager(self.assistant.workspace, self._project_id)

        self._active_session_id: str | None = None
        self._min_policy = self.assistant.config.approval
        self._min_approval_rank: int = _APPROVAL_STRICTNESS.get(self.assistant.config.approval, 1)
        self._allow_shell_baseline: bool = bool(self.assistant.config.enable_shell)

        has_persisted_session = bool(self.assistant.session.path is not None and self.assistant.session.path.exists())
        if has_persisted_session:
            initial_sid = self.assistant.session.id
            self._active_session_id = initial_sid
            self.assistant.set_confirm_fn(self._make_approval_handler(initial_sid))
            self._runtimes[initial_sid] = _SessionRuntime(
                session_id=initial_sid,
                session=self.assistant.session,
                agent=self.assistant.agent,
            )

    @property
    def project_id(self) -> str:
        return self._project_id

    @project_id.setter
    def project_id(self, value: str) -> None:
        self._project_id = value
        self.checkpoints.project_id = value
        self.plans.project_id = value

    @property
    def active_session_id(self) -> str | None:
        return self._active_session_id

    def running_session_ids(self) -> list[str]:
        return [sid for sid, rt in self._runtimes.items() if rt.running]

    def running_write_session_ids(self) -> list[str]:
        return [sid for sid, rt in self._runtimes.items() if rt.running and rt.active_mode == "agent"]

    def is_session_running(self, session_id: str | None = None) -> bool:
        sid = session_id if session_id is not None else self._active_session_id
        if not sid:
            return False
        rt = self._runtimes.get(sid)
        return bool(rt and rt.running)

    @property
    def is_running(self) -> bool:
        """当前活跃会话是否正在执行。"""
        return self.is_session_running(self._active_session_id)

    @property
    def any_running(self) -> bool:
        """是否存在任意会话正在后台执行。"""
        return bool(self.compacting) or any(rt.running for rt in self._runtimes.values())

    async def initialize(self) -> None:
        rt = self._get_active_runtime()
        if rt is not None:
            await self._ensure_initialized(rt)
        else:
            await self.assistant.agent.initialize()

    async def aclose(self) -> None:
        tasks: list[asyncio.Task[None]] = []
        for rt in list(self._runtimes.values()):
            self._reject_approvals_for(rt, reason="服务正在关闭，审批已取消")
            if rt.queue_dispatch_task is not None and not rt.queue_dispatch_task.done():
                rt.queue_dispatch_task.cancel()
                tasks.append(rt.queue_dispatch_task)
            if rt.running:
                rt.agent.abort()
            if rt.run_task is not None and not rt.run_task.done():
                rt.run_task.cancel()
                tasks.append(rt.run_task)
        for task in tasks:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        for rt in list(self._runtimes.values()):
            with contextlib.suppress(Exception):
                await rt.agent.aclose()
        await self.assistant.aclose()

    def health(self) -> HealthResponse:
        cfg = self.assistant.config
        active_rt = self._get_active_runtime()
        agent = active_rt.agent if active_rt is not None else self.assistant.agent
        profile = self.models.current if self.models else None
        return HealthResponse(
            project_id=self.project_id,
            writable=not cfg.read_only,
            session_writable=self.session_writable,
            model_configured=self.models is None or bool(profile and profile.key),
            profile={**profile.public(), "testing": profile.id in self.models.probes}
            if profile and self.models
            else None,
            workspace=str(self.assistant.workspace),
            provider=profile.provider if profile else cfg.provider,
            model=profile.model if profile else ("" if self.models else self.assistant.model_name),
            approval=cfg.approval,
            min_approval=self._min_policy,
            enable_shell=cfg.enable_shell,
            max_turns=cfg.max_turns,
            session_id=active_rt.session_id if active_rt is not None else None,
            running=active_rt.running if active_rt is not None else False,
            tool_count=len(agent.registry.list()),
            providers=sorted(PROVIDER_REGISTRY),
            running_sessions=self.running_session_ids(),
            pending_approvals=(self.list_pending_approvals(active_rt.session_id) if active_rt is not None else []),
        )

    def list_sessions(self) -> list[SessionSummary]:
        current_id = self._active_session_id
        running_ids = set(self.running_session_ids())
        metas = self.assistant.list_sessions()
        return [
            SessionSummary(
                id=m.id,
                name=m.name,
                created_at=m.created_at,
                entries=m.entries,
                is_active=(m.id == current_id),
                is_running=(m.id in running_ids),
                pinned=m.pinned,
                archived=m.archived,
                manual_title=m.manual_title,
                updated_at=m.updated_at,
                compaction_floor=m.compaction_floor,
            )
            for m in metas
        ]

    def get_session_messages(self, session_id: str | None = None) -> SessionMessagesResponse:
        rt = self._resolve_runtime_sync(session_id)
        return SessionMessagesResponse(
            session_id=rt.session_id,
            messages=annotate_timeline_messages(rt.session, is_running=rt.running),
            event_seq=rt.stream.snapshot_cursor,
            active_task_id=rt.active_task_id or rt.last_task_id,
            compaction_floor=rt.session.compaction_floor,
            branches=rt.session.list_branch_leaves(),
        )

    def get_current_messages(self) -> SessionMessagesResponse:
        if self._active_session_id is None:
            return SessionMessagesResponse(session_id=None, messages=[], event_seq=0)
        return self.get_session_messages(self._active_session_id)

    def start_draft_session(self) -> SessionMessagesResponse:
        """切换到空白草稿，发送首条消息时再创建会话文件。"""
        self._active_session_id = None
        return SessionMessagesResponse(session_id=None, messages=[], event_seq=0)

    async def new_session(self) -> SessionMessagesResponse:
        session = self.assistant.session_store.create()
        rt = self._register_runtime(session)
        await self._ensure_initialized(rt)
        self._set_active_runtime(rt)
        return self.get_session_messages(rt.session_id)

    async def resume_session(self, session_id: str) -> SessionMessagesResponse:
        rt = self._resolve_runtime_sync(session_id)
        await self._ensure_initialized(rt)
        self._set_active_runtime(rt)
        return self.get_session_messages(rt.session_id)

    async def rename_session(self, session_id: str, name: str) -> SessionSummary:
        return await self.update_session(session_id, name=name)

    async def update_session(
        self,
        session_id: str,
        *,
        name: Any = _UNSET,
        pinned: bool | None = None,
        archived: bool | None = None,
    ) -> SessionSummary:
        """原子更新会话标题、置顶与归档状态。"""
        rt = self._resolve_runtime_sync(session_id)
        self._ensure_session_idle(rt.session_id)
        rt.session.update_organization(name=name, pinned=pinned, archived=archived, manual=True)
        return SessionSummary(
            id=rt.session_id,
            name=rt.session.name,
            created_at=rt.session.created_at,
            entries=len(rt.session.tree.entries),
            is_active=(rt.session_id == self._active_session_id),
            is_running=rt.running,
            pinned=rt.session.pinned,
            archived=rt.session.archived,
            manual_title=rt.session.manual_title,
            compaction_floor=rt.session.compaction_floor,
        )

    def search_sessions(
        self,
        query: str,
        *,
        scope: Literal["active", "archived", "all"] = "active",
        limit: int = 50,
    ) -> dict[str, Any]:
        """当前项目内全文搜索，支持单独检索归档会话。"""
        return search_project_sessions(self.assistant.session_store, query, scope=scope, limit=limit)

    def export_session(
        self,
        session_id: str,
        *,
        include_reasoning: bool = False,
        include_tool_outputs: bool = False,
        include_attachments: bool = False,
    ) -> dict[str, Any]:
        """生成会话 Markdown 导出预览与正文。"""
        rt = self._resolve_runtime_sync(session_id)
        return export_session_markdown(
            rt.session,
            include_reasoning=include_reasoning,
            include_tool_outputs=include_tool_outputs,
            include_attachments=include_attachments,
        )

    async def fork_session(
        self,
        session_id: str,
        entry_id: str,
        *,
        name: str | None = None,
    ) -> dict[str, Any]:
        """在工具调用配对完整的位置分叉，保留原分支和工作区文件。"""
        rt = self._resolve_runtime_sync(session_id)
        self._ensure_session_idle(rt.session_id)
        valid, reason = validate_branch_point(rt.session, entry_id)
        if not valid:
            raise SessionBranchError(reason or "无法在该位置创建分支")
        forked = self.assistant.session_store.fork(rt.session_id, entry_id)
        base_title = name.strip() if isinstance(name, str) and name.strip() else f"{rt.session.name or rt.session_id} (分支)"
        forked.metadata["parent_session_id"] = rt.session_id
        forked.metadata["forked_from_entry_id"] = entry_id
        forked.update_organization(name=base_title, pinned=False, archived=False, manual=True)
        new_rt = self._register_runtime(forked, mode=rt.agent_mode)
        await self._ensure_initialized(new_rt)
        return {
            "session": SessionSummary(
                id=new_rt.session_id,
                name=new_rt.session.name,
                created_at=new_rt.session.created_at,
                entries=len(new_rt.session.tree.entries),
                is_active=False,
                is_running=False,
                pinned=new_rt.session.pinned,
                archived=new_rt.session.archived,
                manual_title=new_rt.session.manual_title,
                compaction_floor=new_rt.session.compaction_floor,
            ).model_dump(),
            "history": self.get_session_messages(new_rt.session_id).model_dump(),
            "source_session_id": rt.session_id,
            "entry_id": entry_id,
            "disk_notice": "创建会话分支仅复制对话历史，不会修改任何磁盘源码文件。",
        }

    def preview_rewind_session(self, session_id: str, entry_id: str) -> dict[str, Any]:
        """回退前预览影响范围。"""
        rt = self._resolve_runtime_sync(session_id)
        return preview_rewind(rt.session, entry_id, is_running=rt.running)

    async def rewind_session(self, session_id: str, entry_id: str) -> SessionMessagesResponse:
        """切换当前分支指针，保留原分支和工作区文件，禁止越过压缩下限。"""
        rt = self._resolve_runtime_sync(session_id)
        self._ensure_session_idle(rt.session_id)
        valid, reason = validate_branch_point(rt.session, entry_id)
        if not valid:
            raise SessionBranchError(reason or "无法回退到该位置")
        if is_before_compaction_floor(rt.session, entry_id):
            raise SessionBranchError(
                f"禁止跨越当前压缩下限（{rt.session.compaction_floor}）回退，目标节点早于已压缩历史。"
            )
        try:
            rt.session.rewind(entry_id)
        except ValueError as exc:
            raise SessionBranchError(str(exc)) from exc
        # 回退后需同步刷新内存历史和摘要缓存，避免带入旧分支内容。
        old_agent = rt.agent
        with contextlib.suppress(Exception):
            await old_agent.aclose()
        rt.agent = self.assistant.create_agent_for_session(
            rt.session,
            confirm_fn=self._make_approval_handler(rt.session_id),
            work_mode=rt.agent_mode,
            extra_instructions=mode_system_instructions(rt.agent_mode),
        )
        rt.agent_has_plan = False
        rt.initialized = False
        await self._ensure_initialized(rt)
        if self._active_session_id == rt.session_id:
            self.assistant.agent = rt.agent
        return self.get_session_messages(rt.session_id)

    def list_session_branches(self, session_id: str) -> list[dict[str, Any]]:
        rt = self._resolve_runtime_sync(session_id)
        return rt.session.list_branch_leaves()

    async def delete_session(self, session_id: str) -> SessionMessagesResponse:
        """删除会话并返回关联检查点提示，保留工作区文件。"""
        resolved_id = self._match_cached_session_id(session_id) or session_id
        self._ensure_session_idle(resolved_id)
        notice = self.checkpoints.session_checkpoint_notice(resolved_id)
        deleting_current = self._active_session_id == resolved_id
        self.assistant.session_store.delete(session_id)
        removed = self._runtimes.pop(resolved_id, None)
        if removed is not None:
            self._reject_approvals_for(removed, reason="会话已删除，审批已取消")
            with contextlib.suppress(Exception):
                await removed.agent.aclose()
        if deleting_current:
            self._active_session_id = None
            return SessionMessagesResponse(session_id=None, messages=[], event_seq=0, checkpoint_notice=notice)
        current = self.get_current_messages()
        current.checkpoint_notice = notice
        return current

    def list_tools(self) -> list[ToolInfo]:
        active_rt = self._get_active_runtime()
        agent = active_rt.agent if active_rt is not None else self.assistant.agent
        result: list[ToolInfo] = []
        for t in agent.registry.list():
            params = getattr(t, "parameters", None)
            result.append(
                ToolInfo(
                    name=t.name,
                    description=t.description,
                    prompt_snippet=t.prompt_snippet or "",
                    is_parallel_safe=bool(getattr(t, "is_parallel_safe", False)),
                    parameters=params if isinstance(params, dict) else {},
                )
            )
        return result

    async def update_config(self, patch: ConfigUpdateRequest) -> HealthResponse:
        if self.any_running:
            raise RunInProgressError(
                "An agent turn is currently running. Abort active runs before updating global config."
            )
        updates: dict[str, Any] = {}
        if patch.approval is not None:
            requested_rank = _APPROVAL_STRICTNESS.get(patch.approval, 1)
            if requested_rank < self._min_approval_rank:
                raise PermissionError(f"Cannot relax approval policy to '{patch.approval}' below server baseline.")
            updates["approval"] = patch.approval
        if patch.max_turns is not None:
            updates["max_turns"] = patch.max_turns
        if patch.enable_shell is not None:
            if patch.enable_shell and not self._allow_shell_baseline:
                raise PermissionError("Cannot enable shell tool: disabled by server startup policy.")
            updates["enable_shell"] = patch.enable_shell
        if updates:
            old_agents = [rt.agent for rt in self._runtimes.values()]
            self.assistant.update_config(**updates)
            for old_agent in old_agents:
                with contextlib.suppress(Exception):
                    await old_agent.aclose()
            for sid, rt in self._runtimes.items():
                rt.agent = self.assistant.create_agent_for_session(
                    rt.session,
                    confirm_fn=self._make_approval_handler(sid),
                    work_mode=rt.agent_mode,
                    extra_instructions=mode_system_instructions(rt.agent_mode),
                )
                rt.agent_has_plan = False
                rt.initialized = False
            active_rt = self._get_active_runtime()
            if active_rt is not None:
                self._set_active_runtime(active_rt)
                await self._ensure_initialized(active_rt)
        return self.health()

    def clear_session(self, session_id: str | None = None) -> SessionMessagesResponse:
        if session_id is None and self._active_session_id is None:
            return SessionMessagesResponse(session_id=None, messages=[], event_seq=0)
        rt = self._resolve_runtime_sync(session_id)
        self._ensure_session_idle(rt.session_id)
        rt.agent.reset()
        rt.stream = SessionEventStream()
        rt.last_task_id = None
        rt.progress = None
        rt.task_usage = None
        rt.steers.clear()
        return self.get_session_messages(rt.session_id)

    async def compact_session(
        self,
        instructions: str | None = None,
        *,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        if session_id is None and self._active_session_id is None:
            return {
                "status": "not_compacted",
                "compacted": False,
                "reason": "当前尚未创建会话，无需压缩。",
                "context": None,
            }
        rt = self._resolve_runtime_sync(session_id)
        self._ensure_session_idle(rt.session_id)
        before_info = rt.session.get_latest_compaction_info()
        before_id = before_info.get("entry_id") if before_info else None
        self.compacting.add(rt.session_id)
        try:
            async with self._model_scope(rt):
                await self._ensure_initialized(rt)
                await rt.agent.compact(instructions=instructions)
        except (Exception, asyncio.CancelledError):
            self._pause_queue(rt, "上下文压缩失败或已取消，后续队列已暂停，请确认继续或清空。")
            raise
        finally:
            self.compacting.discard(rt.session_id)
        after_info = rt.session.get_latest_compaction_info()
        after_id = after_info.get("entry_id") if after_info else None
        compacted = after_id is not None and after_id != before_id
        context_snap = build_context_snapshot(rt.agent, rt.session)
        self._schedule_queue(rt)
        if not compacted:
            return {
                "status": "not_compacted",
                "compacted": False,
                "reason": "未生成有效摘要（对话内容不足或摘要调用未返回正文），已保留原有上下文缓存。",
                "context": context_snap,
            }
        return {
            "status": "ok",
            "compacted": True,
            "reason": None,
            "context": context_snap,
        }

    def abort(self, session_id: str | None = None) -> dict[str, Any]:
        sid = session_id if session_id is not None else self._active_session_id
        if not sid:
            return {"status": "ok", "session_id": None, "running": False, "stopping": False}
        rt = self._runtimes.get(sid)
        if rt is not None:
            side_effects = self._task_side_effects(rt.active_task_id)
            if rt.running:
                rt.stopping = True
                if rt.progress is not None:
                    rt.progress.mark_stopping()
                    self._publish(
                        rt,
                        {
                            "type": "task_progress",
                            "timestamp": time.time(),
                            "data": rt.progress.to_dict(),
                        },
                    )
            self._reject_approvals_for(rt, reason="用户已停止任务，待审批操作已取消")
            rt.agent.abort()
            return {
                "status": "ok",
                "session_id": sid,
                "running": rt.running,
                "stopping": rt.stopping,
                "task_id": rt.active_task_id,
                "side_effects": side_effects,
            }
        return {"status": "ok", "session_id": sid, "running": False, "stopping": False}

    # 运行中补充要求、后续任务队列和用量统计

    def _task_side_effects(self, task_id: str | None) -> dict[str, Any] | None:
        if not task_id:
            return None
        task = self.checkpoints.get_task(task_id)
        if task is None:
            return None
        data = self.checkpoints.serialize_task(task)
        return {
            "written_files": data["summary"]["written_files"],
            "files": [f["path"] for f in data["files"] if f["status"] in ("created", "modified", "kept")],
            "verifications": len(data["verifications"]),
            "untracked_notes": list(data["untracked_notes"]),
        }

    def _serialize_queue(self, rt: _SessionRuntime) -> dict[str, Any]:
        return {
            "session_id": rt.session_id,
            "paused": rt.queue_paused,
            "pause_reason": rt.queue_pause_reason,
            "items": [item.to_dict() for item in rt.task_queue],
        }

    def steer_session(
        self,
        session_id: str,
        message: str,
        *,
        client_request_id: str | None = None,
    ) -> dict[str, Any]:
        """按 client_request_id 去重，记录补充要求从排队到送达或未送达的状态。"""
        rt = self._resolve_runtime_sync(session_id)
        if not rt.running or not rt.active_task_id:
            raise RunInProgressError("当前会话没有运行中的任务，无法发送运行中补充要求。")
        if rt.stopping:
            raise RunInProgressError("任务正在停止，无法再注入新的补充要求。")

        cleaned = message.strip()
        if not cleaned:
            raise ValueError("补充要求不能为空")

        if client_request_id:
            for existing in rt.steers:
                if existing.task_id == rt.active_task_id and existing.client_request_id == client_request_id:
                    return existing.to_dict()

        record = SteerRecord(
            steer_id=f"steer-{uuid4().hex[:10]}",
            task_id=rt.active_task_id,
            content=cleaned,
            status="queued",
            client_request_id=client_request_id,
        )
        rt.steers.append(record)
        rt.agent.steer(cleaned)
        self._publish(
            rt,
            {
                "type": "steer_updated",
                "timestamp": time.time(),
                "task_id": rt.active_task_id,
                "data": record.to_dict(),
            },
        )
        return record.to_dict()

    def get_queue(self, session_id: str) -> dict[str, Any]:
        rt = self._resolve_runtime_sync(session_id)
        return self._serialize_queue(rt)

    async def enqueue_task(
        self,
        session_id: str,
        message: str,
        *,
        mode: WorkMode | None = None,
        context_refs: list[dict[str, Any]] | None = None,
        client_request_id: str | None = None,
    ) -> dict[str, Any]:
        """追加后续任务，每项启动时独立创建任务和检查点。"""
        rt = self._resolve_runtime_sync(session_id)
        cleaned = message.strip()
        if not cleaned:
            raise ValueError("排队任务内容不能为空")

        effective_mode: WorkMode = mode or rt.active_mode or "agent"
        if self.assistant.config.read_only and effective_mode == "agent":
            effective_mode = "ask"

        if client_request_id:
            for existing in rt.task_queue:
                if existing.client_request_id == client_request_id:
                    return {**self._serialize_queue(rt), "enqueued": existing.to_dict()}

        item = make_queue_item(
            rt.session_id,
            cleaned,
            mode=effective_mode,
            context_refs=context_refs,
            client_request_id=client_request_id,
        )
        rt.task_queue.append(item)
        payload = self._serialize_queue(rt)
        self._publish(
            rt,
            {
                "type": "queue_updated",
                "timestamp": time.time(),
                "data": payload,
            },
        )
        if self._can_dispatch(rt):
            await self._dispatch_next_queued(rt.session_id)
            payload = self._serialize_queue(rt)
        return {**payload, "enqueued": item.to_dict()}

    def reorder_queue(self, session_id: str, queue_ids: list[str]) -> dict[str, Any]:
        """重排待执行任务队列顺序。"""
        rt = self._resolve_runtime_sync(session_id)
        by_id = {item.queue_id: item for item in rt.task_queue}
        ordered: list[QueuedTaskItem] = []
        seen: set[str] = set()
        for qid in queue_ids:
            if qid in by_id and qid not in seen:
                ordered.append(by_id[qid])
                seen.add(qid)
        for item in rt.task_queue:
            if item.queue_id not in seen:
                ordered.append(item)
        rt.task_queue = ordered
        payload = self._serialize_queue(rt)
        self._publish(rt, {"type": "queue_updated", "timestamp": time.time(), "data": payload})
        return payload

    def cancel_queued_task(self, session_id: str, queue_id: str) -> dict[str, Any]:
        """取消尚未启动的队列项。"""
        rt = self._resolve_runtime_sync(session_id)
        target = next((item for item in rt.task_queue if item.queue_id == queue_id), None)
        if target is None:
            raise ValueError(f"Queued task not found: {queue_id}")
        target.status = "cancelled"
        rt.task_queue = [item for item in rt.task_queue if item.queue_id != queue_id]
        payload = self._serialize_queue(rt)
        self._publish(rt, {"type": "queue_updated", "timestamp": time.time(), "data": payload})
        return {**payload, "cancelled_id": queue_id}

    async def resume_queue(self, session_id: str) -> dict[str, Any]:
        """解除队列暂停状态，若会话空闲则立即启动下一项排队任务。"""
        rt = self._resolve_runtime_sync(session_id)
        rt.queue_paused = False
        rt.queue_pause_reason = None
        await self._dispatch_next_queued(rt.session_id)
        payload = self._serialize_queue(rt)
        self._publish(rt, {"type": "queue_updated", "timestamp": time.time(), "data": payload})
        return payload

    def clear_queue_items(self, session_id: str) -> dict[str, Any]:
        """清空剩余排队任务并重置暂停状态。"""
        rt = self._resolve_runtime_sync(session_id)
        for item in rt.task_queue:
            item.status = "cancelled"
        rt.task_queue.clear()
        rt.queue_paused = False
        rt.queue_pause_reason = None
        payload = self._serialize_queue(rt)
        self._publish(rt, {"type": "queue_updated", "timestamp": time.time(), "data": payload})
        return payload

    def _can_dispatch(self, rt: _SessionRuntime) -> bool:
        return bool(rt.task_queue) and not rt.queue_paused and not rt.running and rt.session_id not in self.compacting

    def _schedule_queue(self, rt: _SessionRuntime) -> None:
        if self._can_dispatch(rt) and (rt.queue_dispatch_task is None or rt.queue_dispatch_task.done()):
            rt.queue_dispatch_task = asyncio.create_task(self._dispatch_next_queued(rt.session_id))

    def _pause_queue(self, rt: _SessionRuntime, reason: str) -> None:
        if not rt.task_queue or rt.queue_paused:
            return
        rt.queue_paused = True
        rt.queue_pause_reason = reason
        self._publish(rt, {"type": "queue_updated", "timestamp": time.time(), "data": self._serialize_queue(rt)})

    async def _dispatch_next_queued(self, session_id: str) -> None:
        rt = self._runtimes.get(session_id)
        if rt is None or not self._can_dispatch(rt):
            return
        next_item = rt.task_queue.pop(0)
        try:
            await self.start_chat(
                next_item.message,
                session_id=rt.session_id,
                mode=next_item.mode,
                client_request_id=next_item.client_request_id,
                context_refs=next_item.context_refs,
            )
            next_item.status = "running"
            next_item.task_id = rt.active_task_id
        except Exception as exc:
            # 启动失败（如项目写锁冲突或引用变更）时放回队首并暂停询问
            next_item.status = "queued"
            rt.task_queue.insert(0, next_item)
            rt.queue_paused = True
            rt.queue_pause_reason = f"后续任务未能启动（{exc}），队列已暂停。"
        self._publish(
            rt,
            {
                "type": "queue_updated",
                "timestamp": time.time(),
                "data": self._serialize_queue(rt),
            },
        )

    def get_session_telemetry(self, session_id: str) -> dict[str, Any]:
        """汇总会话与最近任务的进度、队列、用量和上下文快照。"""
        rt = self._resolve_runtime_sync(session_id)
        latest_task_id = rt.active_task_id or rt.last_task_id
        task_usage = rt.task_usage.to_dict() if rt.task_usage is not None else None
        if task_usage is None and latest_task_id:
            cp = self.checkpoints.get_task(latest_task_id)
            if cp is not None and cp.usage is not None:
                task_usage = cp.usage
        return {
            "session_id": rt.session_id,
            "active_task_id": latest_task_id,
            "running": rt.running,
            "stopping": rt.stopping,
            "event_seq": rt.stream.seq,
            "progress": rt.progress.to_dict() if rt.progress is not None else None,
            "steers": [s.to_dict() for s in rt.steers if not latest_task_id or s.task_id == latest_task_id],
            "queue": self._serialize_queue(rt),
            "task_usage": task_usage,
            "session_usage": aggregate_session_usage(rt.session),
            "context": build_context_snapshot(rt.agent, rt.session),
        }

    def list_pending_approvals(self, session_id: str | None = None) -> list[PendingApprovalInfo]:
        """返回指定会话（或全部会话）当前等待用户确认的审批请求列表。"""
        runtimes = (
            [self._runtimes[session_id]]
            if session_id is not None and session_id in self._runtimes
            else list(self._runtimes.values())
            if session_id is None
            else []
        )
        items: list[PendingApprovalInfo] = []
        for rt in runtimes:
            for item in rt.pending_approvals.values():
                if not item.future.done():
                    items.append(
                        PendingApprovalInfo(
                            approval_id=item.approval_id,
                            session_id=item.session_id,
                            task_id=item.task_id,
                            project_id=self.project_id,
                            tool_name=item.tool_name,
                            args=item.args,
                            relative_path=item.relative_path,
                            operation_type=item.operation_type,
                            preview_diff=item.preview_diff,
                            full_content_preview=item.full_content_preview,
                            impact_note=item.impact_note,
                            file_sha256_before=item.file_sha256_before,
                            args_hash=item.args_hash,
                            timestamp=item.timestamp,
                        )
                    )
        return items

    def resolve_approval_detailed(
        self,
        approval_id: str,
        approved: bool,
        *,
        reason: str | None = None,
    ) -> dict[str, Any]:
        """处理一次审批决定，拒绝重复提交和针对旧文件版本的批准。"""
        sid = self._approval_index.pop(approval_id, None)
        if sid is None:
            prior = self._resolved_approvals.get(approval_id)
            if prior is not None:
                return {"status": "already_resolved", "prior": prior, "approval_id": approval_id}
            return {"status": "not_found", "approval_id": approval_id}

        rt = self._runtimes.get(sid)
        if rt is None:
            return {"status": "not_found", "approval_id": approval_id}
        pending = rt.pending_approvals.pop(approval_id, None)
        if pending is None or pending.future.done():
            return {"status": "already_resolved", "prior": self._resolved_approvals.get(approval_id, "done"), "approval_id": approval_id}

        # 等待用户确认期间文件可能被外部修改，发现指纹变化时使旧审批失效。
        expired = False
        effective_approved = approved
        effective_reason = reason.strip() if isinstance(reason, str) and reason.strip() else None

        if approved and pending.tool_name in ("write_file", "edit_file") and pending.relative_path:
            try:
                target = resolve_workspace_path(self.assistant.workspace, pending.relative_path)
                live_sha = file_sha256(target)
                if live_sha != pending.file_sha256_before:
                    expired = True
                    effective_approved = False
                    effective_reason = (
                        f"审批期间文件 '{pending.relative_path}' 已被外部修改，旧审批已失效，未执行写入。"
                    )
            except ValueError:
                expired = True
                effective_approved = False
                effective_reason = "目标路径无效，审批已失效。"

        self._resolved_approvals[approval_id] = "expired" if expired else ("approved" if effective_approved else "rejected")
        if len(self._resolved_approvals) > 500:
            oldest = next(iter(self._resolved_approvals))
            self._resolved_approvals.pop(oldest, None)

        pending.future.set_result((effective_approved, effective_reason))
        if rt.progress is not None:
            rt.progress.on_approval_resolved(remaining_pending=len(rt.pending_approvals))
            self._publish(rt, {"type": "task_progress", "timestamp": time.time(), "data": rt.progress.to_dict()})
        self._publish(
            rt,
            {
                "type": "approval_resolved",
                "timestamp": time.time(),
                "data": {
                    "approval_id": approval_id,
                    "session_id": sid,
                    "task_id": pending.task_id,
                    "approved": effective_approved,
                    "expired": expired,
                    "reason": effective_reason,
                },
            },
        )
        if expired:
            return {
                "status": "expired",
                "approval_id": approval_id,
                "approved": False,
                "expired": True,
                "reason": effective_reason,
            }
        return {
            "status": "ok",
            "approval_id": approval_id,
            "approved": effective_approved,
            "expired": False,
            "reason": effective_reason,
        }

    def resolve_approval(self, approval_id: str, approved: bool, *, reason: str | None = None) -> bool:
        """向后兼容的布尔返回值封装。"""
        result = self.resolve_approval_detailed(approval_id, approved, reason=reason)
        return result["status"] == "ok"

    def _model_scope(self, rt: _SessionRuntime) -> Any:
        if self.models is None:
            return contextlib.nullcontext()
        reference = f"{self.assistant.workspace} · {rt.session_id}"
        return self.models.bind(self.models.capture(reference), reference)

    async def start_chat(
        self,
        user_message: str,
        *,
        session_id: str | None = None,
        draft: bool = False,
        mode: WorkMode | None = None,
        plan_id: str | None = None,
        plan_version: int | None = None,
        acknowledge_plan_changes: bool = False,
        client_request_id: str | None = None,
        context_refs: list[dict[str, Any]] | None = None,
    ) -> _SessionRuntime:
        """校验工作模式、文件引用和计划版本后，在指定会话启动后台任务。"""
        # 重试请求命中已有任务时复用会话，避免重复执行写操作。
        if client_request_id:
            existing_task = self.checkpoints.find_by_client_request(session_id, client_request_id)
            if existing_task is not None and existing_task.session_id in self._runtimes:
                return self._runtimes[existing_task.session_id]

        effective_mode: WorkMode = mode or "agent"
        if self.assistant.config.read_only and effective_mode == "agent":
            effective_mode = "ask"

        # 启用项目模型管理时，同一项目只允许运行一个写任务。
        if (
            self.models is not None
            and not self.assistant.config.read_only
            and effective_mode == "agent"
            and self.running_write_session_ids()
        ):
            raise RunInProgressError("此项目已有写入任务运行中，请先查看任务或等待结束")

        ref_context_text, _ = resolve_context_references(self.assistant.workspace, context_refs or [])
        final_prompt = f"{user_message}\n\n{ref_context_text}" if ref_context_text else user_message

        plan_context: str | None = None
        confirmed_plan_id: str | None = None
        confirmed_plan_version: int | None = None
        confirmed_plan_steps: list[str] = []
        if effective_mode == "agent" and plan_id is not None:
            if plan_version is None:
                raise PlanValidationError("执行计划时必须指定 plan_version。", code="plan_version_required")
            confirmed = self.plans.confirm_plan(
                plan_id,
                plan_version,
                project_id=self.project_id,
                acknowledge_changes=acknowledge_plan_changes,
            )
            plan_context = confirmed.raw_content
            confirmed_plan_id = confirmed.plan_id
            confirmed_plan_version = confirmed.version
            confirmed_plan_steps = list(confirmed.steps)

        if draft or (session_id is None and self._active_session_id is None):
            session = self.assistant.session_store.create()
            rt = self._register_runtime(session, mode=effective_mode)
            self._set_active_runtime(rt)
        else:
            rt = self._resolve_runtime_sync(session_id)

        if rt.running or rt.session_id in self.compacting:
            raise RunInProgressError(f"An agent turn is already in progress for session '{rt.session_id}'.")

        # 从用户原文生成脱敏标题，避免拼入引用文件正文或覆盖手动标题。
        if not rt.session.manual_title and not rt.session.name and len(rt.session.tree.entries) == 0:
            rt.session.set_name(generate_local_title(user_message), manual=False)

        # 工作模式和计划会影响工具与系统提示，退出计划后也要重建代理。
        if rt.agent_mode != effective_mode or plan_context is not None or rt.agent_has_plan:
            old_agent = rt.agent
            with contextlib.suppress(Exception):
                await old_agent.aclose()
            rt.agent = self.assistant.create_agent_for_session(
                rt.session,
                confirm_fn=self._make_approval_handler(rt.session_id),
                work_mode=effective_mode,
                extra_instructions=mode_system_instructions(effective_mode, plan_context=plan_context),
            )
            rt.agent_mode = effective_mode
            rt.agent_has_plan = plan_context is not None
            rt.initialized = False
            if self._active_session_id == rt.session_id:
                self.assistant.agent = rt.agent

        scope = self._model_scope(rt)
        task_checkpoint = self.checkpoints.create_task(
            session_id=rt.session_id,
            mode=effective_mode,
            approval_policy=self.assistant.config.approval,
            plan_id=confirmed_plan_id or (plan_id if effective_mode == "plan" else None),
            plan_version=confirmed_plan_version,
            client_request_id=client_request_id,
        )

        progress = TaskProgressTracker(
            task_id=task_checkpoint.task_id,
            session_id=rt.session_id,
            mode=effective_mode,
            max_turns=self.assistant.config.max_turns,
            plan_id=confirmed_plan_id,
            plan_version=confirmed_plan_version,
            plan_steps=confirmed_plan_steps,
        )
        task_usage = UsageTracker(started_at=time.time())

        rt.running = True
        rt.stopping = False
        rt.active_task_id = task_checkpoint.task_id
        rt.last_task_id = task_checkpoint.task_id
        rt.active_mode = effective_mode
        rt.stream.run_start_seq = rt.stream.seq
        rt.progress = progress
        rt.task_usage = task_usage
        rt.steers = []
        rt.turn_started_mono = None
        rt.tool_starts.clear()
        rt.rejected_verifications.clear()

        async def _producer() -> None:
            task_ctx = ActiveTaskContext(
                manager=self.checkpoints,
                task_id=task_checkpoint.task_id,
                mode=effective_mode,
            )
            token = ACTIVE_TASK_CONTEXT.set(task_ctx)
            final_status: Literal["completed", "aborted", "error"] = "completed"
            final_text_for_plan: str | None = None
            initial_prompt_seen = False
            # 记录任务开始前已有的子会话，结算时只统计新增子会话。
            subagents_dir = rt.session.path.parent / "subagents"
            pre_subagent_files: set[str] = (
                {p.name for p in subagents_dir.glob("*.jsonl") if p.is_file()}
                if subagents_dir.is_dir()
                else set()
            )
            try:
                async with scope:
                    await self._ensure_initialized(rt)
                    async for event in rt.agent.prompt_stream(final_prompt):
                        if isinstance(event, TurnStart):
                            rt.turn_started_mono = time.monotonic()
                            progress.on_turn_start(event.iteration)
                            self._publish(
                                rt,
                                {
                                    "type": "task_progress",
                                    "timestamp": time.time(),
                                    "task_id": task_checkpoint.task_id,
                                    "data": progress.to_dict(),
                                },
                            )
                        elif isinstance(event, MessageEnd):
                            if event.message.role == "user":
                                if not initial_prompt_seen:
                                    initial_prompt_seen = True
                                else:
                                    text = event.message.text_content.strip()
                                    matched_steer = next(
                                        (
                                            s
                                            for s in rt.steers
                                            if s.task_id == task_checkpoint.task_id
                                            and s.status == "queued"
                                            and (s.content == text or not text)
                                        ),
                                        None,
                                    )
                                    if matched_steer is None:
                                        matched_steer = next(
                                            (
                                                s
                                                for s in rt.steers
                                                if s.task_id == task_checkpoint.task_id and s.status == "queued"
                                            ),
                                            None,
                                        )
                                    if matched_steer is not None:
                                        matched_steer.status = "delivered"
                                        matched_steer.delivered_at = time.time()
                                        self._publish(
                                            rt,
                                            {
                                                "type": "steer_updated",
                                                "timestamp": time.time(),
                                                "task_id": task_checkpoint.task_id,
                                                "data": matched_steer.to_dict(),
                                            },
                                        )
                            elif event.message.role == "assistant":
                                turn_dur = (
                                    max(0, int((time.monotonic() - rt.turn_started_mono) * 1000))
                                    if rt.turn_started_mono is not None
                                    else None
                                )
                                rt.turn_started_mono = None
                                meta = event.message.metadata or {}
                                raw_usage = meta.get("usage") if isinstance(meta.get("usage"), dict) else None
                                task_usage.record_main(raw_usage, duration_ms=turn_dur)
                        elif isinstance(event, ContextCompacted):
                            task_usage.record_summary(event.summary_usage, duration_ms=event.duration_ms)
                        elif isinstance(event, AutoRetryStart):
                            progress.on_retry_start(
                                event.attempt, event.max_attempts, event.delay_ms, event.error_message
                            )
                            self._publish(
                                rt,
                                {
                                    "type": "task_progress",
                                    "timestamp": time.time(),
                                    "task_id": task_checkpoint.task_id,
                                    "data": progress.to_dict(),
                                },
                            )
                        elif isinstance(event, AutoRetryEnd):
                            progress.on_retry_end(event.success, event.attempt, event.final_error)
                            self._publish(
                                rt,
                                {
                                    "type": "task_progress",
                                    "timestamp": time.time(),
                                    "task_id": task_checkpoint.task_id,
                                    "data": progress.to_dict(),
                                },
                            )
                        elif isinstance(event, ToolExecutionStart):
                            rt.tool_starts[event.tool_call_id] = (time.monotonic(), event.tool_name, dict(event.args))
                            progress.on_tool_start(event.tool_call_id, event.tool_name, dict(event.args))
                            self._publish(
                                rt,
                                {
                                    "type": "task_progress",
                                    "timestamp": time.time(),
                                    "task_id": task_checkpoint.task_id,
                                    "data": progress.to_dict(),
                                },
                            )
                        elif isinstance(event, ToolExecutionEnd):
                            started = rt.tool_starts.pop(event.tool_call_id, None)
                            progress.on_tool_end(event.tool_call_id, event.tool_name, event.is_error, event.result)
                            self._publish(
                                rt,
                                {
                                    "type": "task_progress",
                                    "timestamp": time.time(),
                                    "task_id": task_checkpoint.task_id,
                                    "data": progress.to_dict(),
                                },
                            )
                            if event.tool_name == "bash" and event.tool_call_id not in rt.rejected_verifications:
                                cmd = str((started[2] if started else {}).get("command", ""))
                                duration_ms = int((time.monotonic() - started[0]) * 1000) if started else None
                                v_status: Literal["passed", "failed", "aborted"] = (
                                    "failed" if event.is_error else "passed"
                                )
                                if "cancelled" in event.result.lower() or "aborted" in event.result.lower():
                                    v_status = "aborted"
                                self.checkpoints.record_verification(
                                    task_checkpoint.task_id,
                                    command=cmd,
                                    status=v_status,
                                    tool_call_id=event.tool_call_id,
                                    duration_ms=duration_ms,
                                    exit_code=1 if event.is_error else 0,
                                    output=event.result,
                                )
                        elif isinstance(event, AgentEnd):
                            if event.stop_reason == "cancelled":
                                final_status = "aborted"
                            elif event.stop_reason in ("error", "max_turns"):
                                final_status = "error"
                            else:
                                final_text_for_plan = event.final_text

                        payload = serialize_agent_event(event)
                        if payload is not None:
                            payload["task_id"] = task_checkpoint.task_id
                            if payload.get("type") == "agent_start":
                                payload["data"] = {
                                    **payload["data"],
                                    "task_id": task_checkpoint.task_id,
                                    "mode": effective_mode,
                                    "approval_policy": self.assistant.config.approval,
                                    "plan_id": confirmed_plan_id,
                                    "plan_version": confirmed_plan_version,
                                    "client_request_id": client_request_id,
                                }
                            self._publish(rt, payload)

                if effective_mode == "plan" and final_status == "completed" and final_text_for_plan:
                    plan_obj = self.plans.create_or_revise(
                        session_id=rt.session_id,
                        task_id=task_checkpoint.task_id,
                        raw_content=final_text_for_plan,
                        plan_id=plan_id,
                    )
                    self._publish(
                        rt,
                        {
                            "type": "plan_ready",
                            "timestamp": time.time(),
                            "task_id": task_checkpoint.task_id,
                            "data": self.plans.serialize_plan(plan_obj),
                        },
                    )
            except asyncio.CancelledError:
                final_status = "aborted"
                raise
            except Exception as exc:
                final_status = "error"
                self._publish(
                    rt,
                    {
                        "type": "error",
                        "timestamp": time.time(),
                        "task_id": task_checkpoint.task_id,
                        "data": {"message": "任务执行失败，请检查模型配置和工作区权限" if self.models else str(exc)},
                    },
                )
            finally:
                ACTIVE_TASK_CONTEXT.reset(token)
                self._reject_approvals_for(rt, reason="任务已结束，未确认审批已取消")

                # 本轮结束后未送达的补充要求不能带入下一项任务。
                rt.agent.message_queue.clear_steering()
                for s in rt.steers:
                    if s.task_id == task_checkpoint.task_id and s.status == "queued":
                        s.status = "undelivered"
                        s.reason = "任务在补充要求送达前已中止或结束，未自动发起新请求"
                        self._publish(
                            rt,
                            {
                                "type": "steer_updated",
                                "timestamp": time.time(),
                                "task_id": task_checkpoint.task_id,
                                "data": s.to_dict(),
                            },
                        )

                if subagents_dir.is_dir() and not subagents_dir.is_symlink():
                    for child_path in sorted(subagents_dir.glob("*.jsonl")):
                        if child_path.name in pre_subagent_files or child_path.is_symlink() or not child_path.is_file():
                            continue
                        with contextlib.suppress(OSError, ValueError):
                            child = Session.load(child_path, workspace=rt.session.workspace)
                            if child.metadata.get("parent_session_id") != rt.session_id:
                                continue
                            for entry in child.get_current_path_message_entries(hydrate_images=False):
                                if entry.message.role == "assistant":
                                    m = entry.message.metadata or {}
                                    task_usage.record_subagent(
                                        m.get("usage") if isinstance(m.get("usage"), dict) else None
                                    )

                task_usage.ended_at = time.time()
                usage_snapshot = task_usage.to_dict()
                finished = self.checkpoints.finish_task(
                    task_checkpoint.task_id,
                    final_status,
                    usage=usage_snapshot,
                )
                side_effects = self._task_side_effects(task_checkpoint.task_id)
                progress.finish(final_status, side_effects=side_effects)
                self._publish(
                    rt,
                    {
                        "type": "task_progress",
                        "timestamp": time.time(),
                        "task_id": task_checkpoint.task_id,
                        "data": progress.to_dict(),
                    },
                )
                self._publish(
                    rt,
                    {
                        "type": "usage_updated",
                        "timestamp": time.time(),
                        "task_id": task_checkpoint.task_id,
                        "data": {
                            "task_usage": usage_snapshot,
                            "session_usage": aggregate_session_usage(rt.session),
                            "context": build_context_snapshot(rt.agent, rt.session),
                        },
                    },
                )
                if finished is not None and (finished.files or finished.verifications or finished.untracked_notes):
                    self._publish(
                        rt,
                        {
                            "type": "task_updated",
                            "timestamp": time.time(),
                            "task_id": task_checkpoint.task_id,
                            "data": self.checkpoints.serialize_task(finished),
                        },
                    )

                if final_status in ("aborted", "error"):
                    self._pause_queue(
                        rt,
                        "前项任务已中止，后续队列已暂停，请确认继续或清空。"
                        if final_status == "aborted"
                        else "前项任务执行失败，后续队列已暂停，请确认继续或清空。",
                    )

                rt.running = False
                rt.stopping = False
                rt.active_task_id = None
                rt.run_task = None
                rt.stream.close_run()

                self._schedule_queue(rt)

        rt.run_task = asyncio.create_task(_producer())
        return rt

    async def stream_chat(
        self,
        user_message: str,
        *,
        session_id: str | None = None,
        mode: WorkMode | None = None,
        plan_id: str | None = None,
        plan_version: int | None = None,
        acknowledge_plan_changes: bool = False,
        client_request_id: str | None = None,
        context_refs: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """启动对话并订阅事件。客户端断开只取消订阅，后台任务继续运行。"""
        rt = await self.start_chat(
            user_message,
            session_id=session_id,
            mode=mode,
            plan_id=plan_id,
            plan_version=plan_version,
            acknowledge_plan_changes=acknowledge_plan_changes,
            client_request_id=client_request_id,
            context_refs=context_refs,
        )
        async with contextlib.aclosing(self.subscribe_session(rt.session_id)) as events:
            async for item in events:
                yield item

    async def subscribe_session(
        self,
        session_id: str | None = None,
        *,
        after_seq: int = 0,
        expected_task_id: str | None = None,
    ) -> AsyncGenerator[dict[str, Any]]:
        """按任务 ID 和事件序号续订，无法连续回放时通知客户端重新拉取快照。"""
        rt = self._resolve_runtime_sync(session_id)
        events = rt.stream.subscribe(
            project_id=self.project_id,
            session_id=rt.session_id,
            task_id=rt.active_task_id or rt.last_task_id,
            running=rt.running,
            after_seq=after_seq,
            expected_task_id=expected_task_id,
        )
        async with contextlib.aclosing(events):
            async for event in events:
                yield event

    def _get_active_runtime(self) -> _SessionRuntime | None:
        if self._active_session_id is None:
            return None
        return self._runtimes.get(self._active_session_id)

    def _set_active_runtime(self, rt: _SessionRuntime) -> None:
        rt.last_accessed = time.monotonic()
        self._active_session_id = rt.session_id
        self.assistant.session = rt.session
        self.assistant.agent = rt.agent
        self._evict_idle_runtimes()

    def _evict_idle_runtimes(self) -> None:
        """按 LRU 淘汰超限的空闲非活跃会话运行时，防止长期运行内存无限增长。"""
        if len(self._runtimes) <= MAX_CACHED_RUNTIMES:
            return
        candidates = sorted(
            (
                rt
                for sid, rt in self._runtimes.items()
                if sid != self._active_session_id
                and not rt.running
                and sid not in self.compacting
                and not rt.stream.has_subscribers
                and not rt.pending_approvals
                and not rt.task_queue
            ),
            key=lambda rt: rt.last_accessed,
        )
        overflow = len(self._runtimes) - MAX_CACHED_RUNTIMES
        for rt in candidates[:overflow]:
            self._runtimes.pop(rt.session_id, None)

    def _register_runtime(self, session: Session, *, mode: WorkMode = "agent") -> _SessionRuntime:
        sid = session.id
        existing = self._runtimes.get(sid)
        if existing is not None:
            existing.last_accessed = time.monotonic()
            return existing
        agent = self.assistant.create_agent_for_session(
            session,
            confirm_fn=self._make_approval_handler(sid),
            work_mode=mode,
            extra_instructions=mode_system_instructions(mode),
        )
        rt = _SessionRuntime(session_id=sid, session=session, agent=agent, agent_mode=mode)
        self._runtimes[sid] = rt
        self._evict_idle_runtimes()
        return rt

    def _match_cached_session_id(self, id_or_prefix: str) -> str | None:
        if id_or_prefix in self._runtimes:
            return id_or_prefix
        matches = [sid for sid in self._runtimes if sid.startswith(id_or_prefix)]
        if len(matches) == 1:
            return matches[0]
        return None

    def _resolve_runtime_sync(self, session_id: str | None) -> _SessionRuntime:
        if session_id is None:
            rt = self._get_active_runtime()
            if rt is None:
                raise ValueError("No active session.")
            rt.last_accessed = time.monotonic()
            return rt
        cached_id = self._match_cached_session_id(session_id)
        if cached_id is not None:
            rt = self._runtimes[cached_id]
            rt.last_accessed = time.monotonic()
            return rt
        session = self.assistant.session_store.open(session_id)
        return self._register_runtime(session)

    async def _ensure_initialized(self, rt: _SessionRuntime) -> None:
        if not rt.initialized:
            await rt.agent.initialize()
            rt.initialized = True

    def _ensure_session_idle(self, session_id: str) -> None:
        if self.is_session_running(session_id) or session_id in self.compacting:
            raise RunInProgressError(
                f"Session '{session_id}' has an active turn running. Abort it before modifying session state."
            )

    def _publish(self, rt: _SessionRuntime, event: dict[str, Any]) -> dict[str, Any]:
        return rt.stream.publish(
            event, project_id=self.project_id, session_id=rt.session_id, task_id=rt.active_task_id
        )

    def _make_approval_handler(self, session_id: str) -> Callable[[ToolCallHook], Any]:
        async def _handle_approval_request(hook: ToolCallHook) -> HookResult | None:
            rt = self._runtimes.get(session_id)
            if rt is None or not rt.running:
                return HookResult(block=True, reason="No active task for approval.")

            approval_id = uuid4().hex[:12]
            now = time.time()
            loop = asyncio.get_running_loop()
            future: asyncio.Future[tuple[bool, str | None]] = loop.create_future()

            args_copy = dict(hook.args)
            args_hash = sha256_bytes(json.dumps(args_copy, sort_keys=True, ensure_ascii=False).encode("utf-8"))[:16]
            rel_path, op_type, preview_diff, full_preview, impact_note, file_sha_before = _build_approval_preview(
                self.assistant.workspace,
                hook.tool_name,
                args_copy,
            )

            pending = _PendingApproval(
                approval_id=approval_id,
                session_id=session_id,
                task_id=rt.active_task_id,
                tool_name=hook.tool_name,
                args=args_copy,
                relative_path=rel_path,
                operation_type=op_type,
                preview_diff=preview_diff,
                full_content_preview=full_preview,
                impact_note=impact_note,
                file_sha256_before=file_sha_before,
                args_hash=args_hash,
                timestamp=now,
                future=future,
            )
            rt.pending_approvals[approval_id] = pending
            self._approval_index[approval_id] = session_id

            if rt.progress is not None:
                rt.progress.on_waiting_approval(hook.tool_name, rel_path)
                self._publish(rt, {"type": "task_progress", "timestamp": now, "data": rt.progress.to_dict()})

            self._publish(
                rt,
                {
                    "type": "approval_required",
                    "timestamp": now,
                    "data": {
                        "approval_id": approval_id,
                        "session_id": session_id,
                        "task_id": rt.active_task_id,
                        "project_id": self.project_id,
                        "tool_name": hook.tool_name,
                        "args": args_copy,
                        "relative_path": rel_path,
                        "operation_type": op_type,
                        "preview_diff": preview_diff,
                        "full_content_preview": full_preview,
                        "impact_note": impact_note,
                        "file_sha256_before": file_sha_before,
                        "args_hash": args_hash,
                    },
                },
            )
            try:
                allowed, custom_reason = await future
            finally:
                rt.pending_approvals.pop(approval_id, None)
                self._approval_index.pop(approval_id, None)

            if not allowed:
                if hook.tool_name == "bash" and rt.active_task_id:
                    cmd = str(args_copy.get("command", ""))
                    if hook.tool_call_id:
                        rt.rejected_verifications.add(hook.tool_call_id)
                    self.checkpoints.record_verification(
                        rt.active_task_id,
                        command=cmd,
                        status="rejected",
                        tool_call_id=hook.tool_call_id,
                        output=custom_reason or "用户拒绝执行此命令",
                    )
                return HookResult(block=True, reason=custom_reason or "Rejected by user")

            # 保留审批时的文件指纹，供工具在实际写入前再次核对。
            ctx = ACTIVE_TASK_CONTEXT.get()
            if ctx is not None and hook.tool_name in ("write_file", "edit_file") and rel_path:
                ctx.expected_file_fingerprints[rel_path] = file_sha_before
            return True

        return _handle_approval_request

    def _reject_approvals_for(self, rt: _SessionRuntime, *, reason: str = "Approval cancelled") -> None:
        for approval_id in list(rt.pending_approvals):
            pending = rt.pending_approvals.pop(approval_id, None)
            self._approval_index.pop(approval_id, None)
            self._resolved_approvals[approval_id] = "cancelled"
            if pending is not None and not pending.future.done():
                pending.future.set_result((False, reason))
