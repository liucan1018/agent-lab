"""运行时事件只用于通知订阅者。需要阻断执行或改写参数时使用 hooks 模块。"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from llm import Message, StreamChunk

if TYPE_CHECKING:
    from core.context import CompactionInfo

__all__ = [
    "Event",
    "AgentStart",
    "AgentEnd",
    "TurnStart",
    "TurnEnd",
    "MessageStart",
    "MessageUpdate",
    "MessageEnd",
    "ToolExecutionStart",
    "ToolExecutionUpdate",
    "ToolExecutionEnd",
    "ContextCompacted",
    "ToolsChanged",
    "AutoRetryStart",
    "AutoRetryEnd",
]


@dataclass(frozen=True)
class Event:
    """事件创建时记录 Unix 时间戳，单位为秒。"""

    timestamp: float = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "timestamp", time.time())


@dataclass(frozen=True)
class AgentStart(Event):
    """一次运行开始，可包含多轮模型调用。"""

    system_prompt: str = ""
    user_input: str = ""


@dataclass(frozen=True)
class AgentEnd(Event):
    """本次运行结束，附带完整历史和停止原因。"""

    messages: list[Message]
    final_text: str | None
    iterations: int
    stop_reason: str


@dataclass(frozen=True)
class TurnStart(Event):
    """轮次编号从 1 开始。"""

    iteration: int


@dataclass(frozen=True)
class TurnEnd(Event):
    """本轮结束。若请求在调用模型前被阻断，助手消息为空。"""

    message: Message | None = None
    tool_results: list[Message] = field(default_factory=list)


@dataclass(frozen=True)
class MessageStart(Event):
    """消息加入对话流通知。"""

    message: Message


@dataclass(frozen=True)
class MessageUpdate(Event):
    """流式消息的当前快照及本次增量。"""

    message: Message
    chunk: StreamChunk | None = None


@dataclass(frozen=True)
class MessageEnd(Event):
    """一条消息已组装完成。"""

    message: Message


@dataclass(frozen=True)
class ToolExecutionStart(Event):
    """按模型给出的顺序在审批前发出，后续仍可能被拦截。"""

    tool_call_id: str
    tool_name: str
    args: dict[str, Any]


@dataclass(frozen=True)
class ToolExecutionUpdate(Event):
    """工具流式进度更新通知。"""

    tool_call_id: str
    tool_name: str
    args: dict[str, Any]
    partial_result: Any


@dataclass(frozen=True)
class ToolExecutionEnd(Event):
    """批次内按调用顺序报告最终结果，包括被拒绝或中断的调用。"""

    tool_call_id: str
    tool_name: str
    result: str
    is_error: bool
    terminate: bool = False


@dataclass(frozen=True)
class ContextCompacted(Event):
    """记录压缩前后的用量估算和本次摘要覆盖的消息数。"""

    tokens_before: int
    tokens_after: int
    summarized_count: int
    covered_count: int | None = None
    summary_usage: dict[str, Any] | None = None
    summary_model: str | None = None
    duration_ms: int | None = None

    @classmethod
    def from_info(cls, info: CompactionInfo) -> ContextCompacted:
        return cls(
            tokens_before=info.tokens_before,
            tokens_after=info.tokens_after,
            summarized_count=info.summarized_count,
            covered_count=info.covered_count,
            summary_usage=info.summary_usage,
            summary_model=info.summary_model,
            duration_ms=info.duration_ms,
        )


@dataclass(frozen=True)
class ToolsChanged(Event):
    """工具注册/注销通知。"""

    action: str
    name: str


@dataclass(frozen=True)
class AutoRetryStart(Event):
    """模型请求遇到临时错误，即将等待并重试。"""

    attempt: int
    max_attempts: int
    delay_ms: int
    error_message: str


@dataclass(frozen=True)
class AutoRetryEnd(Event):
    """记录重试是否成功及最后一次错误。"""

    success: bool
    attempt: int
    final_error: str | None = None
