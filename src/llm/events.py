"""模型流式事件。增量事件携带截至当前片段的消息快照。"""

from __future__ import annotations

from dataclasses import dataclass

from .models import Message, ToolCall

__all__ = [
    "RefusalDeltaEvent",
    "StreamDoneEvent",
    "StreamErrorEvent",
    "StreamEvent",
    "StreamStartEvent",
    "TextDeltaEvent",
    "ThinkingDeltaEvent",
    "ToolCallDeltaEvent",
    "ToolCallDoneEvent",
]


@dataclass(frozen=True)
class StreamEvent:
    """所有供应商共用的流式事件基类。"""


@dataclass(frozen=True)
class StreamStartEvent(StreamEvent):
    """首次接收响应片段时提供初始消息快照，空流也会发出此事件。"""

    partial: Message


@dataclass(frozen=True)
class TextDeltaEvent(StreamEvent):
    """正文文本增量事件。"""

    delta: str
    partial: Message


@dataclass(frozen=True)
class ThinkingDeltaEvent(StreamEvent):
    """推理内容的增量。"""

    delta: str
    partial: Message


@dataclass(frozen=True)
class RefusalDeltaEvent(StreamEvent):
    """模型拒答说明的增量。"""

    delta: str
    partial: Message


@dataclass(frozen=True)
class ToolCallDeltaEvent(StreamEvent):
    """工具调用增量。仅传递 ID 或名称时，参数 delta 为空字符串。"""

    index: int
    delta: str
    partial: Message
    id: str | None = None
    name: str | None = None


@dataclass(frozen=True)
class ToolCallDoneEvent(StreamEvent):
    """工具参数已组装并通过解析，实际执行仍由完整回复的终态决定。"""

    index: int
    tool_call: ToolCall
    partial: Message


@dataclass(frozen=True)
class StreamDoneEvent(StreamEvent):
    """响应流已结束，携带完整消息和供应商返回的用量。"""

    message: Message
    usage: dict[str, int] | None = None


@dataclass(frozen=True)
class StreamErrorEvent(StreamEvent):
    """流式异常或中途取消事件。"""

    error: Message
    stop_reason: str = "error"  # 区分请求失败和主动取消。
    exc: Exception | None = None
