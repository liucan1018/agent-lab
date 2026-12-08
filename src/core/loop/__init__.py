"""核心循环子包：取消令牌、模型推理轮次、工具批处理轮次与双层主循环。"""

from __future__ import annotations

from .cancel import CancellationToken
from .model_turn import _assistant_turn
from .runner import DEFAULT_MAX_TURNS, run_agent_loop
from .tool_turn import (
    _as_messages,
    _coerce_tool_call,
    _execute_tools_turn,
    _fail_tool_calls_from_truncated_message,
    _synthesize_interrupted_tool_calls,
)

__all__ = [
    "DEFAULT_MAX_TURNS",
    "CancellationToken",
    "_as_messages",
    "_assistant_turn",
    "_coerce_tool_call",
    "_execute_tools_turn",
    "_fail_tool_calls_from_truncated_message",
    "_synthesize_interrupted_tool_calls",
    "run_agent_loop",
]
