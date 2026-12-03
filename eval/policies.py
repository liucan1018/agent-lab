from __future__ import annotations

from core.context import ContextManager, estimate_tokens
from llm.models import Message


class FullContext(ContextManager):
    async def prepare(self, messages: list[Message]) -> list[Message]:
        self.pending_compaction = None
        return list(messages)


class RollingSummaryContext(ContextManager):
    """After crossing the budget, update the summary whenever the tail advances."""

    def __init__(self, *, tool_schema_tokens: int = 0, **kwargs):
        super().__init__(**kwargs)
        self.tool_schema_tokens = tool_schema_tokens

    async def prepare(self, messages: list[Message]) -> list[Message]:
        self.pending_compaction = None
        covered = self._covered_count
        if covered is None:
            view = list(messages)
            if estimate_tokens(view) + self.tool_schema_tokens <= self.budget_threshold:
                return view
        else:
            view = self._build_cached_view(messages)

        cut = self._find_cut(messages)
        if cut is None or (covered is not None and cut <= covered):
            return view
        # The existing summary covers the earlier prefix. Summarize only the newly evicted messages.
        result = await self._summarize_from_cut(messages, cut, start=covered)
        return result if self.pending_compaction is not None else view

    def record_usage(self, usage: dict | None) -> None:
        # This baseline uses the fixed heuristic for both its budget and tail.
        pass


POLICIES = {
    "full": FullContext,
    "rolling": RollingSummaryContext,
    "epoch": ContextManager,
}
