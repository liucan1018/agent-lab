from __future__ import annotations

from core.context import ContextManager
from llm.models import Message


class FullContext(ContextManager):
    async def prepare(self, messages: list[Message]) -> list[Message]:
        self.pending_compaction = None
        return list(messages)


class RollingSummaryContext(ContextManager):
    """After crossing the budget, update the summary whenever the tail advances."""

    def __init__(self, *, tool_schema_tokens: int = 0, **kwargs):
        # Only the epoch policy replaces large tool results with previews.
        kwargs["results_dir"] = None
        super().__init__(**kwargs)
        self.tool_schema_tokens = tool_schema_tokens

    def _should_compact(self, tokens: int, *, has_cache: bool) -> bool:
        return has_cache or tokens + self.tool_schema_tokens > self.budget_threshold

    def record_usage(self, usage: dict | None) -> None:
        # This baseline uses the fixed heuristic for both its budget and tail.
        pass


POLICIES = {
    "full": FullContext,
    "rolling": RollingSummaryContext,
    "epoch": ContextManager,
}
