"""压缩边界、保留尾部快照和请求视图重建。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from llm.models import Message

SUMMARY_MESSAGE_PREFIX = "[Context summary — earlier conversation compacted]\n\n"


@dataclass(kw_only=True)
class CompactionInfo:
    """一次成功压缩的事件数据、会话缓存和调用成本。"""

    tokens_before: int
    tokens_after: int
    summarized_count: int
    summary: str
    covered_count: int
    retained_tail: list[dict[str, Any]]
    summary_usage: dict[str, Any] | None
    summary_model: str | None
    duration_ms: int | None = None


def system_count(messages: list[Message]) -> int:
    return int(bool(messages and messages[0].role == "system"))


def summary_view(messages: list[Message], summary: str, tail: list[Message]) -> list[Message]:
    marker = Message(role="user", content=SUMMARY_MESSAGE_PREFIX + summary)
    return [*messages[: system_count(messages)], marker, *tail]


@dataclass(frozen=True)
class SummaryCache:
    summary: str
    covered_count: int
    retained_tail: list[dict[str, Any]]

    def build_view(self, messages: list[Message]) -> tuple[list[Message], int]:
        """返回请求视图及下一次增量摘要在完整历史中的起点。"""
        tail = [Message.model_validate(item) for item in self.retained_tail]
        covered = self._tail_start(messages, tail)
        start = covered + len(tail)
        while start < len(messages) and messages[start].role == "tool":
            start += 1
        return summary_view(messages, self.summary, tail + messages[start:]), covered

    def _tail_start(self, messages: list[Message], tail: list[Message]) -> int:
        """优先匹配原位置，偏移时找最近的完整尾部，避免重复短消息吞掉中间历史。"""
        first = system_count(messages)
        expected = max(first, self.covered_count)
        if not tail or messages[expected : expected + len(tail)] == tail:
            return expected
        matches = (
            i
            for i in range(first, len(messages) - len(tail) + 1)
            if messages[i] == tail[0] and messages[i : i + len(tail)] == tail
        )
        # 工具输出可能已替换成预览，无法与原始历史逐字匹配。
        return min(matches, key=lambda i: abs(i - expected), default=expected)
