"""上下文视图的构建、自动压缩与手动压缩。"""

from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path
from typing import Any, Protocol

from llm.models import Message, Response

from .budget import DEFAULT_CONTEXT_BUDGET, TokenEstimator, estimate_tokens, find_cut, measure
from .cache import CompactionInfo, SummaryCache, summary_view, system_count
from .storage import DEFAULT_TOOL_OUTPUT_MAX_CHARS, budget_tool_results
from .summary import summary_request, summary_text

logger = logging.getLogger(__name__)


class SummaryModel(Protocol):
    async def achat(self, *, messages: list[Message], tools: list[dict[str, Any]]) -> Response: ...


class ContextManager:
    """仅变换模型请求视图，完整历史始终由调用方保留。"""

    def __init__(
        self,
        *,
        budget: int = DEFAULT_CONTEXT_BUDGET,
        llm: SummaryModel,
        keep_recent_tokens: int | None = None,
        results_dir: Path | None = None,
        tool_output_max_chars: int = DEFAULT_TOOL_OUTPUT_MAX_CHARS,
    ):
        self.llm = llm
        self.results_dir = Path(results_dir) if results_dir else None
        self.tool_output_max_chars = tool_output_max_chars
        self._custom_keep_recent = keep_recent_tokens is not None
        self.keep_recent_tokens = keep_recent_tokens or 0
        self.set_budget(budget)
        self.reset()

    def reset(self) -> None:
        """重置缓存和用量校准，保留预算配置。"""
        self._cache: SummaryCache | None = None
        self._estimator = TokenEstimator()
        self.pending_compaction: CompactionInfo | None = None

    def restore_cache(self, *, summary: str, covered_count: int, retained_tail: list[dict[str, Any]]) -> None:
        self._cache = SummaryCache(summary, covered_count, retained_tail)
        self.pending_compaction = None

    def set_budget(self, budget: int) -> None:
        self.budget = budget
        self.budget_threshold = (budget * 4) // 5
        if not self._custom_keep_recent:
            self.keep_recent_tokens = min(20_000, max(1_000, budget // 4))

    def record_usage(self, usage: dict[str, Any] | None) -> None:
        self._estimator.record_usage(usage)

    @property
    def context_tokens(self) -> int:
        return self._estimator.context_tokens

    def _should_compact(self, tokens: int, *, has_cache: bool) -> bool:
        """评测策略可覆盖触发条件，复用切点、摘要和回退逻辑。"""
        return tokens > self.budget_threshold

    async def prepare(self, messages: list[Message]) -> list[Message]:
        """复用缓存前缀，超预算时依次尝试落盘和增量摘要。"""
        self.pending_compaction = None
        cache = self._cache
        view, start = cache.build_view(messages) if cache else (list(messages), system_count(messages))
        ratio = self._estimator.ratio
        size = measure(view, ratio)
        original_tokens = None if cache else size.tokens
        should_compact = self._should_compact(size.tokens, has_cache=cache is not None)
        if should_compact and self.results_dir:
            preview = await asyncio.to_thread(budget_tool_results, view, self.tool_output_max_chars, self.results_dir)
            if preview != view:
                view = preview
                size = measure(view, ratio)
                should_compact = self._should_compact(size.tokens, has_cache=cache is not None)

        if should_compact:
            cut = find_cut(messages, self.keep_recent_tokens, ratio)
            if cut is not None and cut > start:
                # 切点属于完整历史。按尾部长度取回已处理的预览，避免重复写工具结果。
                retained = view[-(len(messages) - cut) :]
                compacted = await self._summarize(
                    messages,
                    start,
                    cut,
                    retained,
                    previous_summary=cache.summary if cache else None,
                    original_tokens=original_tokens,
                )
                if compacted is not None:
                    return compacted
        self._estimator.last_view = size
        return view

    async def compact(self, messages: list[Message] | None = None, instructions: str | None = None) -> list[Message]:
        return await self.force_compact(messages or [], instructions=instructions)

    async def force_compact(self, messages: list[Message], instructions: str | None = None) -> list[Message]:
        """从完整历史重做摘要。历史太短时摘要所有非 system 消息。"""
        self.pending_compaction = None
        start = system_count(messages)
        if len(messages) <= start:
            return list(messages)
        cut = find_cut(messages, self.keep_recent_tokens, self._estimator.ratio) or len(messages)
        view = await self._summarize(messages, start, cut, messages[cut:], instructions=instructions)
        return view if view is not None else list(messages)

    async def _summarize(
        self,
        messages: list[Message],
        start: int,
        cut: int,
        retained: list[Message],
        *,
        previous_summary: str | None = None,
        instructions: str | None = None,
        original_tokens: int | None = None,
    ) -> list[Message] | None:
        """仅在摘要成功时替换缓存并生成待写入信息。"""
        summarized = messages[start:cut]
        started_at = time.monotonic()
        try:
            request = summary_request(summarized, previous_summary, instructions)
            response = await self.llm.achat(messages=request, tools=[])
            summary = summary_text(response, summarized, previous_summary)
        except Exception:
            logger.warning("Context summarization failed; keeping previous view", exc_info=True)
            return None
        duration_ms = max(0, int((time.monotonic() - started_at) * 1000))
        if not summary:
            return None

        view = summary_view(messages, summary, retained)
        size = measure(view, self._estimator.ratio)
        tail = [m.model_dump() for m in retained]
        self.pending_compaction = CompactionInfo(
            tokens_before=original_tokens or estimate_tokens(messages, self._estimator.ratio),
            tokens_after=size.tokens,
            summarized_count=cut - start,
            summary=summary,
            covered_count=cut,
            retained_tail=list(tail),
            summary_usage=response.usage,
            summary_model=response.model,
            duration_ms=duration_ms,
        )
        self._cache = SummaryCache(summary, cut, tail)
        self._estimator.last_view = size
        return view
