"""Agent Lab Web 服务子包：提供 FastAPI 路由、SSE 事件流与服务协调层。"""

from __future__ import annotations

from .schemas import (
    ApprovalDecisionRequest,
    ChatRequest,
    CompactRequest,
    ConfigUpdateRequest,
    HealthResponse,
    PendingApprovalInfo,
    SessionMessagesResponse,
    SessionSummary,
    TimelineMessage,
    TimelineToolCall,
    ToolInfo,
    format_sse,
    messages_to_timeline,
    serialize_agent_event,
)
from .server import create_app, main
from .service import RunInProgressError, WebAgentService

__all__ = [
    "ApprovalDecisionRequest",
    "ChatRequest",
    "CompactRequest",
    "ConfigUpdateRequest",
    "HealthResponse",
    "PendingApprovalInfo",
    "RunInProgressError",
    "SessionMessagesResponse",
    "SessionSummary",
    "TimelineMessage",
    "TimelineToolCall",
    "ToolInfo",
    "WebAgentService",
    "create_app",
    "format_sse",
    "main",
    "messages_to_timeline",
    "serialize_agent_event",
]
