"""聚合单次模型请求的响应片段，生成消息快照和终态事件。"""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import AsyncIterator
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any

from .events import (
    RefusalDeltaEvent,
    StreamDoneEvent,
    StreamErrorEvent,
    StreamEvent,
    StreamStartEvent,
    TextDeltaEvent,
    ThinkingDeltaEvent,
    ToolCallDeltaEvent,
    ToolCallDoneEvent,
)
from .models import (
    Message,
    MessageRole,
    Response,
    StreamChunk,
    ToolCall,
    ToolCallDelta,
    TurnOutcome,
    normalize_finish_reason,
)

__all__ = ["StreamAccumulator"]


class _StreamCancelled(Exception):
    pass


@dataclass
class _ToolCallBuffer:
    id: str = ""
    name: str = ""
    arguments: list[str] = field(default_factory=list)

    def append(self, part: ToolCallDelta) -> None:
        # 部分网关重复发送完整标识，参数片段则始终按到达顺序追加。
        if part.id and part.id != self.id:
            self.id += part.id
        if part.name and part.name != self.name:
            self.name += part.name
        if part.arguments is not None:
            self.arguments.append(part.arguments)

    def build(self) -> ToolCall:
        return ToolCall.model_validate({
            "id": self.id,
            "function": {"name": self.name, "arguments": "".join(self.arguments)},
        })


class StreamAccumulator:
    """每次请求使用独立实例，避免混用不同响应的工具参数和用量。"""

    def __init__(self, role: MessageRole = "assistant", *, model: str = "") -> None:
        self.role: MessageRole = role
        self.model = model
        self.content: str = ""
        self.metadata: dict[str, Any] = {}
        self.started: bool = False
        self.tool_calls: list[ToolCall] = []
        self._fragments: dict[int, _ToolCallBuffer] = {}
        self._call_indices: list[int] = []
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

    def _tool_call_events(self, partial: Message) -> list[ToolCallDoneEvent]:
        indices = self._call_indices or range(len(self.tool_calls))
        return [ToolCallDoneEvent(index=idx, tool_call=call.model_copy(deep=True),
                                  partial=partial.model_copy(deep=True))
                for idx, call in zip(indices, self.tool_calls, strict=True) if call.error is None]

    def feed(self, chunk: Any, *, _emit_tool_events: bool = True) -> list[StreamEvent]:
        """接收响应片段或完整响应，返回本次新增的事件。"""
        events: list[StreamEvent] = []

        if not self.started:
            self.started = True
            events.append(StreamStartEvent(partial=self._snapshot()))

        self.model = getattr(chunk, "model", None) or self.model
        meta = getattr(chunk, "metadata", None)
        for field, event_type in (("reasoning_content", ThinkingDeltaEvent), ("refusal", RefusalDeltaEvent)):
            delta = meta[field] if isinstance(meta, dict) and field in meta else getattr(chunk, field, None)
            if delta is not None:
                self.metadata[field] = self.metadata.get(field, "") + delta
                if delta:
                    events.append(event_type(delta=delta, partial=self._snapshot()))

        content = getattr(chunk, "content", "") or ""
        if content:
            self.content += content
            events.append(TextDeltaEvent(delta=content, partial=self._snapshot()))

        for part in getattr(chunk, "tool_call_deltas", None) or []:
            if part.index not in self._fragments:
                self._fragments[part.index] = _ToolCallBuffer()
            self._fragments[part.index].append(part)
            events.append(ToolCallDeltaEvent(
                index=part.index, delta=part.arguments or "", partial=self._snapshot(),
                id=part.id, name=part.name,
            ))

        # 兼容已有的完整调用和完整响应输入。
        tool_calls = getattr(chunk, "tool_calls", None)
        if tool_calls:
            self.tool_calls = [ToolCall.model_validate(tc) if isinstance(tc, dict) else tc
                               for tc in tool_calls]

        usage = getattr(chunk, "usage", None)
        if isinstance(usage, dict):
            self.last_usage = usage
            self.metadata["usage"] = usage

        finish_reason = getattr(chunk, "finish_reason", None)
        if finish_reason is not None:
            self.finish_reason = finish_reason

        resp = getattr(chunk, "response", None)
        if resp is not None and isinstance(resp, Response):
            self.final_response = resp
            self.tool_calls = list(resp.tool_calls or [])
        elif isinstance(chunk, Response):
            self.final_response = chunk
            self.tool_calls = list(chunk.tool_calls or [])

        if _emit_tool_events and not self._fragments:
            outcome = self.final_response.outcome if self.final_response is not None else self._outcome()
            if self.tool_calls and outcome == TurnOutcome.TOOL_CALLS and not self._tool_events_emitted:
                self._tool_events_emitted = True
                events.extend(self._tool_call_events(self._snapshot()))

        return events

    def _outcome(self) -> TurnOutcome:
        return normalize_finish_reason(
            self.finish_reason, bool(self.tool_calls or self._fragments), has_refusal=bool(self.metadata.get("refusal"))
        )

    def finish_response(self) -> Response:
        """源流正常耗尽后解析参数，显式提供的完整响应优先。"""
        if self.final_response is None:
            if self._fragments:
                outcome = self._outcome()
                calls = []
                for index, buffer in sorted(self._fragments.items()):
                    if outcome != TurnOutcome.TOOL_CALLS and (not buffer.id.strip() or not buffer.name.strip()):
                        # 截断时可能还没有可配对的调用标识。
                        continue
                    calls.append(buffer.build())
                    self._call_indices.append(index)
                self.tool_calls = calls
            self.final_response = Response(
                model=self.model, content=self.content,
                reasoning_content=self.metadata.get("reasoning_content"),
                refusal=self.metadata.get("refusal"),
                tool_calls=self.tool_calls or None,
                finish_reason=self.finish_reason, usage=self.last_usage,
            )
        elif self.last_usage is not None and self.last_usage != self.final_response.usage:
            self.final_response = self.final_response.model_copy(update={"usage": self.last_usage})
        self._fragments.clear()
        self.tool_calls = list(self.final_response.tool_calls or [])
        return self.final_response

    def finish(self, stop_reason: str | None = None) -> StreamDoneEvent:
        """将本轮最终响应转换为完整助手消息。"""
        self.started = True
        response = self.finish_response()
        msg = response.to_message(role=self.role, stop_reason=stop_reason)
        if not response.model and msg.metadata:
            msg.metadata.pop("model", None)
        return StreamDoneEvent(message=msg, usage=response.usage)

    def fail(
        self,
        exc: Exception | None = None,
        cancelled: bool = False,
    ) -> StreamErrorEvent:
        """将取消或请求异常转换为携带当前消息的错误事件。"""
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
        """迭代底层响应流，将请求异常和协作式取消统一转为错误事件。"""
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

            # 取消标记可能没有通知机制，等待响应时也要轮询，避免被下一段输出阻塞。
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
                for event in self._tool_call_events(done.message):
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
