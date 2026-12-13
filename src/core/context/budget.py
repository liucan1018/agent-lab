"""按请求的序列化大小估算 token，按消息内容选择保留边界。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from llm.models import Message

from .cache import system_count

IMAGE_EQUIVALENT_CHARS = 4800
CHARS_PER_TOKEN = 4
DEFAULT_CONTEXT_BUDGET = 100_000


def _chars_of(messages: list[Message]) -> int:
    """计算消息列表的等效字符数。对纯文本保持原生序列化规模，对图片排除 base64 并赋予合理等效权重。"""
    base_chars = len(
        json.dumps(
            [m.model_dump(exclude={"content": {"__all__": {"data"}}}) for m in messages],
            ensure_ascii=False,
            default=str,
        )
    )
    image_count = 0
    for m in messages:
        if isinstance(m.content, list):
            image_count += sum(1 for p in m.content if isinstance(p, dict) and p.get("type") == "image")
    return base_chars + image_count * IMAGE_EQUIVALENT_CHARS


@dataclass(frozen=True)
class ViewSize:
    chars: int
    tokens: int


def measure(messages: list[Message], ratio: float | None = None) -> ViewSize:
    """保留本次序列化的字符数，供模型返回 usage 后校准。"""
    chars = _chars_of(messages)
    tokens = round(chars * ratio) if ratio is not None else chars // CHARS_PER_TOKEN
    return ViewSize(chars, max(1, tokens))


def estimate_tokens(messages: list[Message], ratio: float | None = None) -> int:
    return measure(messages, ratio).tokens


def _as_token_count(value: Any) -> int:
    """provider 返回的 token 计数 → 安全 int（None / 非数字 / NaN / Inf 一律 0）。"""
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return 0


@dataclass
class TokenEstimator:
    ratio: float | None = None
    last_view: ViewSize | None = None
    last_prompt_tokens: int = 0

    @property
    def context_tokens(self) -> int:
        return self.last_view.tokens if self.last_view else self.last_prompt_tokens

    def record_usage(self, usage: dict[str, Any] | None) -> None:
        """用上一轮输入 token 数校准估算比例。没有视图时只记录实际用量。"""
        if not usage:
            return
        if usage.get("prompt_tokens") is not None:
            # Chat Completions reports cache hits as a subset of prompt_tokens.
            total_prompt_tokens = _as_token_count(usage["prompt_tokens"])
        else:
            cache_read = _as_token_count(
                usage.get("cache_read_tokens") or usage.get("cache_read") or usage.get("cacheRead")
            )
            cache_write = _as_token_count(
                usage.get("cache_write_tokens") or usage.get("cache_write") or usage.get("cacheWrite")
            )
            total_prompt_tokens = _as_token_count(usage.get("input")) + cache_read + cache_write
        if total_prompt_tokens <= 0:
            return
        self.last_prompt_tokens = total_prompt_tokens
        if self.last_view and self.last_view.chars:
            self.ratio = max(0.1, min(total_prompt_tokens / self.last_view.chars, 2.5))


def _content_chars(message: Message) -> int:
    if isinstance(message.content, str):
        return len(message.content)
    return sum(len(part["text"]) if part["type"] == "text" else IMAGE_EQUIVALENT_CHARS for part in message.content)


def find_cut(messages: list[Message], keep_recent_tokens: int, ratio: float | None) -> int | None:
    """按内容向前保留近期消息，切点不得拆开 assistant(tool_calls) 和配套的 tool 消息。"""
    budget_chars = keep_recent_tokens / (ratio or 1 / CHARS_PER_TOKEN)
    start = system_count(messages)
    chars = 0
    for i in range(len(messages) - 1, start, -1):
        chars += _content_chars(messages[i])
        if chars >= budget_chars:
            while i > start and (messages[i].role == "tool" or (messages[i - 1].metadata or {}).get("tool_calls")):
                i -= 1
            return i if i > start else None
    return None
