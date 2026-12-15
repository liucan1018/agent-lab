"""Web API 数据模型与 SSE 事件序列化协议。"""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, Field

from core.events import (
    AgentEnd,
    AgentStart,
    AutoRetryEnd,
    AutoRetryStart,
    ContextCompacted,
    Event,
    MessageEnd,
    MessageStart,
    MessageUpdate,
    ToolExecutionEnd,
    ToolExecutionStart,
    ToolExecutionUpdate,
    ToolsChanged,
    TurnEnd,
    TurnStart,
)
from llm.models import Message

ApprovalPolicyLiteral = Literal["auto", "safe", "ask"]
WorkModeLiteral = Literal["ask", "plan", "agent"]


class PendingApprovalInfo(BaseModel):
    approval_id: str
    session_id: str
    task_id: str | None = None
    project_id: str = ""
    tool_name: str
    args: dict[str, Any] = Field(default_factory=dict)
    relative_path: str | None = None
    operation_type: Literal["create", "modify", "command", "other"] = "other"
    preview_diff: str | None = None
    full_content_preview: str | None = None
    impact_note: str | None = None
    file_sha256_before: str | None = None
    args_hash: str | None = None
    timestamp: float


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    workspace: str
    project_id: str = ""
    writable: bool = True
    session_writable: bool = True
    model_configured: bool = True
    profile: dict[str, Any] | None = None
    provider: str
    model: str
    approval: ApprovalPolicyLiteral
    min_approval: ApprovalPolicyLiteral = "safe"
    enable_shell: bool
    max_turns: int
    session_id: str | None = None
    running: bool
    tool_count: int
    providers: list[str] = Field(default_factory=list)
    running_sessions: list[str] = Field(default_factory=list)
    pending_approvals: list[PendingApprovalInfo] = Field(default_factory=list)


class SessionSummary(BaseModel):
    id: str
    name: str | None = None
    created_at: str
    entries: int
    is_active: bool = False
    is_running: bool = False
    pinned: bool = False
    archived: bool = False
    manual_title: bool = False
    updated_at: str | None = None
    compaction_floor: str | None = None


class SessionRenameRequest(BaseModel):
    name: str | None = Field(default=None, max_length=120)
    pinned: bool | None = None
    archived: bool | None = None


class ToolInfo(BaseModel):
    name: str
    description: str
    prompt_snippet: str = ""
    is_parallel_safe: bool = False
    parameters: dict[str, Any] = Field(default_factory=dict)


class TimelineToolCall(BaseModel):
    id: str
    name: str
    args: dict[str, Any] = Field(default_factory=dict)
    status: Literal["running", "completed", "error"] = "completed"
    result: str | None = None
    is_error: bool = False


class TimelineMessage(BaseModel):
    id: str
    entry_id: str | None = None
    branch_entry_id: str | None = None
    role: Literal["user", "assistant", "system"]
    content: str = ""
    reasoning: str = ""
    tool_calls: list[TimelineToolCall] = Field(default_factory=list)
    model: str | None = None
    stop_reason: str | None = None
    timestamp: float | None = None
    can_branch: bool = False
    can_rewind: bool = False
    before_compaction_floor: bool = False


class SessionMessagesResponse(BaseModel):
    session_id: str | None = None
    messages: list[TimelineMessage] = Field(default_factory=list)
    event_seq: int = 0
    active_task_id: str | None = None
    compaction_floor: str | None = None
    branches: list[dict[str, Any]] = Field(default_factory=list)
    checkpoint_notice: dict[str, Any] | None = None


class ContextFileRef(BaseModel):
    path: str = Field(..., min_length=1, max_length=1024)
    start_line: int | None = Field(default=None, ge=1)
    end_line: int | None = Field(default=None, ge=1)
    sha256: str | None = None


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    draft: bool = False
    model_version: str | None = None
    session_id: str | None = None
    mode: WorkModeLiteral | None = None
    plan_id: str | None = None
    plan_version: int | None = None
    acknowledge_plan_changes: bool = False
    client_request_id: str | None = Field(default=None, max_length=128)
    context_refs: list[ContextFileRef] = Field(default_factory=list)


class ApprovalDecisionRequest(BaseModel):
    approved: bool
    reason: str | None = Field(default=None, max_length=500)


class TaskKeepRequest(BaseModel):
    paths: list[str] | None = None


class TaskRevertPreflightRequest(BaseModel):
    paths: list[str] | None = None


class TaskRevertRequest(BaseModel):
    paths: list[str] | None = None
    allow_partial: bool = False
    confirm_delete_new: bool = True
    expected_fingerprints: dict[str, str | None] | None = None


class PlanConfirmRequest(BaseModel):
    version: int = Field(..., ge=1)
    acknowledge_changes: bool = False


class CheckpointCleanupRequest(BaseModel):
    only_expired: bool = True


class CompactRequest(BaseModel):
    instructions: str | None = None


class SteerRequest(BaseModel):
    message: str = Field(..., min_length=1)
    client_request_id: str | None = Field(default=None, max_length=128)


class QueueEnqueueRequest(BaseModel):
    message: str = Field(..., min_length=1)
    mode: WorkModeLiteral | None = None
    context_refs: list[ContextFileRef] = Field(default_factory=list)
    client_request_id: str | None = Field(default=None, max_length=128)


class QueueReorderRequest(BaseModel):
    queue_ids: list[str] = Field(default_factory=list)


class SessionExportRequest(BaseModel):
    include_reasoning: bool = False
    include_tool_outputs: bool = False
    include_attachments: bool = False


class SessionForkRequest(BaseModel):
    entry_id: str = Field(..., min_length=1)
    name: str | None = Field(default=None, max_length=120)


class SessionRewindRequest(BaseModel):
    entry_id: str = Field(..., min_length=1)


class ConfigUpdateRequest(BaseModel):
    approval: ApprovalPolicyLiteral | None = None
    max_turns: int | None = Field(default=None, ge=1, le=200)
    enable_shell: bool | None = None


def extract_text_content(content: Any) -> str:
    """将统一消息内容（str 或多模态内容块列表）提取为可展示文本。"""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict):
                btype = block.get("type")
                if btype == "text":
                    parts.append(str(block.get("text", "")))
                elif btype == "image":
                    parts.append("[image]")
            else:
                parts.append(str(block))
        return "\n".join(p for p in parts if p)
    return str(content)


def messages_to_timeline(messages: list[Message]) -> list[TimelineMessage]:
    """将历史消息转换为时间线。按 tool_call_id 把工具结果合并到发起调用的助手消息中。"""
    timeline: list[TimelineMessage] = []
    tool_index: dict[str, TimelineToolCall] = {}

    for idx, msg in enumerate(messages):
        meta = msg.metadata or {}
        if msg.role == "tool":
            call_id = str(meta.get("tool_call_id") or "")
            result_text = extract_text_content(msg.content)
            is_error = bool(meta.get("is_error", False))
            if call_id and call_id in tool_index:
                tc = tool_index[call_id]
                tc.result = result_text
                tc.is_error = is_error
                tc.status = "error" if is_error else "completed"
            continue

        if msg.role not in ("user", "assistant", "system"):
            continue

        calls: list[TimelineToolCall] = []
        raw_calls = meta.get("tool_calls") or []
        if isinstance(raw_calls, list):
            for raw in raw_calls:
                if isinstance(raw, dict):
                    cid = str(raw.get("id") or f"call-{idx}-{len(calls)}")
                    cname = str(raw.get("name") or "unknown")
                    cargs = raw.get("args") if isinstance(raw.get("args"), dict) else {}
                else:
                    cid = str(getattr(raw, "id", f"call-{idx}-{len(calls)}"))
                    cname = str(getattr(raw, "name", "unknown"))
                    raw_args = getattr(raw, "args", {})
                    cargs = raw_args if isinstance(raw_args, dict) else {}
                tc = TimelineToolCall(id=cid, name=cname, args=cargs, status="completed")
                calls.append(tc)
                tool_index[cid] = tc

        item = TimelineMessage(
            id=f"hist-{idx}",
            role=msg.role,
            content=extract_text_content(msg.content),
            reasoning=str(meta.get("reasoning_content") or ""),
            tool_calls=calls,
            model=meta.get("model"),
            stop_reason=str(meta["stop_reason"]) if meta.get("stop_reason") else None,
        )
        timeline.append(item)

    return timeline


def serialize_agent_event(event: Event) -> dict[str, Any] | None:
    """将 core.events.Event 序列化为统一的 SSE 事件对象。"""
    ts = event.timestamp

    if isinstance(event, AgentStart):
        return {
            "type": "agent_start",
            "timestamp": ts,
            "data": {"user_input": event.user_input},
        }
    if isinstance(event, AgentEnd):
        return {
            "type": "agent_end",
            "timestamp": ts,
            "data": {
                "final_text": event.final_text,
                "iterations": event.iterations,
                "stop_reason": event.stop_reason,
            },
        }
    if isinstance(event, TurnStart):
        return {
            "type": "turn_start",
            "timestamp": ts,
            "data": {"iteration": event.iteration},
        }
    if isinstance(event, TurnEnd):
        return {
            "type": "turn_end",
            "timestamp": ts,
            "data": {},
        }
    if isinstance(event, MessageStart):
        return {
            "type": "message_start",
            "timestamp": ts,
            "data": {
                "role": event.message.role,
                "content": extract_text_content(event.message.content),
            },
        }
    if isinstance(event, MessageUpdate):
        chunk = event.chunk
        if chunk is None:
            return None
        content_delta = chunk.content or ""
        reasoning_delta = str((chunk.metadata or {}).get("reasoning_content") or "")
        if not content_delta and not reasoning_delta:
            return None
        return {
            "type": "message_delta",
            "timestamp": ts,
            "data": {
                "content": content_delta,
                "reasoning": reasoning_delta,
            },
        }
    if isinstance(event, MessageEnd):
        meta = event.message.metadata or {}
        return {
            "type": "message_end",
            "timestamp": ts,
            "data": {
                "role": event.message.role,
                "content": extract_text_content(event.message.content),
                "reasoning": str(meta.get("reasoning_content") or ""),
                "model": meta.get("model"),
                "stop_reason": meta.get("stop_reason"),
                "usage": meta.get("usage") if isinstance(meta.get("usage"), dict) else None,
            },
        }
    if isinstance(event, ToolExecutionStart):
        return {
            "type": "tool_start",
            "timestamp": ts,
            "data": {
                "tool_call_id": event.tool_call_id,
                "tool_name": event.tool_name,
                "args": event.args,
            },
        }
    if isinstance(event, ToolExecutionUpdate):
        return {
            "type": "tool_update",
            "timestamp": ts,
            "data": {
                "tool_call_id": event.tool_call_id,
                "tool_name": event.tool_name,
                "partial_result": str(event.partial_result),
            },
        }
    if isinstance(event, ToolExecutionEnd):
        return {
            "type": "tool_end",
            "timestamp": ts,
            "data": {
                "tool_call_id": event.tool_call_id,
                "tool_name": event.tool_name,
                "result": event.result,
                "is_error": event.is_error,
                "terminate": event.terminate,
            },
        }
    if isinstance(event, ContextCompacted):
        return {
            "type": "context_compacted",
            "timestamp": ts,
            "data": {
                "tokens_before": event.tokens_before,
                "tokens_after": event.tokens_after,
                "summarized_count": event.summarized_count,
                "covered_count": event.covered_count,
                "summary_usage": event.summary_usage,
                "summary_model": event.summary_model,
                "duration_ms": event.duration_ms,
            },
        }
    if isinstance(event, AutoRetryStart):
        return {
            "type": "retry_start",
            "timestamp": ts,
            "data": {
                "attempt": event.attempt,
                "max_attempts": event.max_attempts,
                "delay_ms": event.delay_ms,
                "error_message": event.error_message,
            },
        }
    if isinstance(event, AutoRetryEnd):
        return {
            "type": "retry_end",
            "timestamp": ts,
            "data": {
                "success": event.success,
                "attempt": event.attempt,
                "final_error": event.final_error,
            },
        }
    if isinstance(event, ToolsChanged):
        return {
            "type": "tools_changed",
            "timestamp": ts,
            "data": {"action": event.action, "name": event.name},
        }
    return None


def format_sse(payload: dict[str, Any]) -> str:
    """编码为 SSE 数据帧，可附带供断线续传的事件序号。"""
    event_type = payload.get("type", "message")
    body = json.dumps(payload, ensure_ascii=False)
    seq = payload.get("seq")
    if isinstance(seq, int):
        return f"event: {event_type}\ndata: {body}\nid: {seq}\n\n"
    return f"event: {event_type}\ndata: {body}\n\n"
