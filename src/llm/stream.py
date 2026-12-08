"""
统一在模型层维护 partial: Message，消化 Token 累加、首字启动、工具拼装、取消与异常包装。
"""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import AsyncIterator
from contextlib import suppress
from typing import Any

from .events import (
    RefusalDeltaEvent,
    StreamDoneEvent,
    StreamErrorEvent,
    StreamEvent,
    StreamStartEvent,
    TextDeltaEvent,
    ThinkingDeltaEvent,
    ToolCallDoneEvent,
)
from .models import (
    Message,
    MessageRole,
    Response,
    StreamChunk,
    ToolCall,
    TurnOutcome,
    normalize_finish_reason,
)

__all__ = ["StreamAccumulator"]


class _StreamCancelled(Exception):
    pass


class StreamAccumulator:
    """流式累加器：维护单次请求的流式累加状态并输出高阶事件。"""

    def __init__(self, role: MessageRole = "assistant") -> None:
        self.role: MessageRole = role
        self.content: str = ""
        self.metadata: dict[str, Any] = {}
        self.started: bool = False
        self.tool_calls: list[ToolCall] = []
        self.last_usage: dict[str, int] | None = None
        self.final_response: Response | None = None
        self.finish_reason: str | None = None
        self._tool_events_emitted = False

    def _snapshot(self) -> Message:
        meta = dict(self.metadata) if self.metadata else {}
        if self.tool_calls:
            meta["tool_calls"] = [tc.model_dump() for tc in self.tool_calls]
        return Message(
            role=self.role,
            content=self.content,
            metadata=meta if meta else None,
        )

    def _tool_call_events(self, partial: Message, calls: list[ToolCall] | None = None) -> list[ToolCallDoneEvent]:
        source = self.tool_calls if calls is None else calls
        return [ToolCallDoneEvent(index=idx, tool_call=call.model_copy(deep=True),
                                  partial=partial.model_copy(deep=True))
                for idx, call in enumerate(source) if call.error is None]

    def feed(self, chunk: Any, *, _emit_tool_events: bool = True) -> list[StreamEvent]:
        """消化单个底层 StreamChunk / Response 并产出对应的上层高阶事件。"""
        events: list[StreamEvent] = []

        if not self.started:
            self.started = True
            events.append(StreamStartEvent(partial=self._snapshot()))

        meta = getattr(chunk, "metadata", None)
        for field, event_type in (("reasoning_content", ThinkingDeltaEvent), ("refusal", RefusalDeltaEvent)):
            delta = meta[field] if isinstance(meta, dict) and field in meta else getattr(chunk, field, None)
            if delta is not None:
                self.metadata[field] = self.metadata.get(field, "") + delta
                if delta:
                    events.append(event_type(delta=delta, partial=self._snapshot()))

        # 2. 正文文本增量 (Text Delta)
        content = getattr(chunk, "content", "") or ""
        if content:
            self.content += content
            events.append(TextDeltaEvent(delta=content, partial=self._snapshot()))

        # 3. 缓存工具调用，只有确认工具调用终态时才发出完成事件。
        tool_calls = getattr(chunk, "tool_calls", None)
        if tool_calls:
            self.tool_calls = [ToolCall.model_validate(tc) if isinstance(tc, dict) else tc
                               for tc in tool_calls]

        # 4. Usage 统计
        usage = getattr(chunk, "usage", None)
        if isinstance(usage, dict):
            self.last_usage = usage
            self.metadata["usage"] = usage

        finish_reason = getattr(chunk, "finish_reason", None)
        if finish_reason is not None:
            self.finish_reason = finish_reason

        # 5. 终态已拼装好的 Response 实体
        resp = getattr(chunk, "response", None)
        if resp is not None and isinstance(resp, Response):
            self.final_response = resp
            self.tool_calls = list(resp.tool_calls or [])
        elif isinstance(chunk, Response):
            self.final_response = chunk
            self.tool_calls = list(chunk.tool_calls or [])

        if _emit_tool_events:
            outcome = self.final_response.outcome if self.final_response is not None else self._outcome()
            if self.tool_calls and outcome == TurnOutcome.TOOL_CALLS and not self._tool_events_emitted:
                self._tool_events_emitted = True
                events.extend(self._tool_call_events(self._snapshot()))

        return events

    def _outcome(self) -> TurnOutcome:
        return normalize_finish_reason(
            self.finish_reason, bool(self.tool_calls), has_refusal=bool(self.metadata.get("refusal"))
        )

    def finish(self, stop_reason: str | None = None) -> StreamDoneEvent:
        """完成流式会话，交付最终完型的 Message 与 Usage。"""
        if not self.started:
            self.started = True

        if self.final_response is not None and hasattr(
            self.final_response, "to_message"
        ):
            msg = self.final_response.to_message(
                role=self.role, stop_reason=stop_reason
            )
            usage = self.last_usage or getattr(self.final_response, "usage", None)
            if usage and (msg.metadata or {}).get("usage") != usage:
                meta = dict(msg.metadata or {})
                meta["usage"] = usage
                msg = msg.model_copy(update={"metadata": meta})
        else:
            meta = dict(self.metadata) if self.metadata else {}
            if self.tool_calls:
                meta["tool_calls"] = [tc.model_dump() for tc in self.tool_calls]
            if self.finish_reason is not None:
                meta["finish_reason"] = self.finish_reason
            effective_stop = stop_reason or self._outcome().value
            meta["stop_reason"] = effective_stop
            msg = Message(
                role=self.role,
                content=self.content,
                metadata=meta if meta else None,
            )
            usage = self.last_usage

        return StreamDoneEvent(message=msg, usage=usage)

    def fail(
        self,
        exc: Exception | None = None,
        cancelled: bool = False,
    ) -> StreamErrorEvent:
        """遇到取消或异常时，构建安全的终态错误 Message（Never-Throw 保证）。"""
        stop_reason = "cancelled" if cancelled else "error"
        content = self.content
        if exc is not None:
            err_str = str(exc)
            content = (
                f"{content} (Error during model stream: {err_str})"
                if content
                else err_str
            )

        meta = dict(self.metadata) if self.metadata else {}
        if self.tool_calls:
            meta["tool_calls"] = [tc.model_dump() for tc in self.tool_calls]
        meta["stop_reason"] = stop_reason

        error_msg = Message(
            role=self.role,
            content=content,
            metadata=meta if meta else None,
        )
        return StreamErrorEvent(error=error_msg, stop_reason=stop_reason, exc=exc)

    async def stream(
        self,
        source: AsyncIterator[StreamChunk],
        signal: Any | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """全生命周期异步生成器：将底层 StreamChunk 转换为高阶 StreamEvent。"""
        def is_cancelled() -> bool:
            if signal is None:
                return False
            check = getattr(signal, "is_cancelled", None)
            if callable(check):
                return bool(check())
            return bool(getattr(signal, "cancelled", False))

        def check_cancelled() -> None:
            if is_cancelled():
                raise _StreamCancelled

        async def next_chunk() -> StreamChunk:
            if signal is None:
                return await anext(source)

            # A cancellation flag has no notification mechanism, so poll it
            # while waiting for the provider rather than waiting for a token.
            pending = asyncio.ensure_future(anext(source))
            try:
                while True:
                    done, _ = await asyncio.wait({pending}, timeout=0.1)
                    if done:
                        chunk = pending.result()
                        check_cancelled()
                        return chunk
                    check_cancelled()
            finally:
                if not pending.done():
                    pending.cancel()
                    with suppress(asyncio.CancelledError):
                        await pending

        try:
            try:
                while True:
                    check_cancelled()
                    try:
                        chunk = await next_chunk()
                    except StopAsyncIteration:
                        break
                    for ev in self.feed(chunk, _emit_tool_events=False):
                        check_cancelled()
                        yield ev
            finally:
                close = getattr(source, "aclose", None)
                if callable(close):
                    with suppress(Exception):
                        result = close()
                        if inspect.isawaitable(result):
                            await result
            if not self.started:
                self.started = True
                yield StreamStartEvent(partial=self._snapshot())
            check_cancelled()
            done = self.finish()
            if (done.message.metadata or {}).get("stop_reason") == TurnOutcome.TOOL_CALLS.value:
                calls = (self.final_response.tool_calls or []) if self.final_response is not None else self.tool_calls
                for event in self._tool_call_events(done.message, calls):
                    check_cancelled()
                    yield event
            check_cancelled()
            yield done
            return
        except _StreamCancelled:
            error = self.fail(cancelled=True)
        except Exception as exc:
            error = self.fail(cancelled=True) if is_cancelled() else self.fail(exc=exc)

        if not self.started:
            self.started = True
            yield StreamStartEvent(partial=self._snapshot())
        yield error
