"""模型推理轮次：转译底层高阶 StreamEvent，并按 AutoRetryPolicy 执行可中断指数退避重试。"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator
from typing import Any

from core.events import (
    AutoRetryEnd,
    AutoRetryStart,
    Event,
    MessageEnd,
    MessageStart,
    MessageUpdate,
)
from core.retry import AutoRetryPolicy, extract_retry_after
from core.types import ContextManagerProtocol, LLMProtocol
from llm.events import (
    StreamDoneEvent,
    StreamErrorEvent,
    StreamStartEvent,
    TextDeltaEvent,
    ThinkingDeltaEvent,
    ToolCallDoneEvent,
)
from llm.models import Message, StreamChunk
from llm.stream import StreamAccumulator

from .cancel import CancellationToken


async def _assistant_turn(
    *,
    llm: LLMProtocol | Any,
    view: list[Message],
    tool_schemas: list[dict[str, Any]],
    model: str | None = None,
    signal: CancellationToken | None = None,
    context_manager: ContextManagerProtocol | Any | None = None,
    retry_policy: AutoRetryPolicy | None = None,
) -> AsyncIterator[Event]:
    """专职大模型推理车间：纯粹转译模型层产出的高阶 StreamEvent（对标 Tau 并支持智能重试退避）。"""
    policy = retry_policy or AutoRetryPolicy(max_retries=0)
    attempt = 0

    while True:
        attempt += 1
        is_retry = attempt > 1

        event_stream: Any
        call_kwargs: dict[str, Any] = {}
        if getattr(llm, "supports_retry_override", False):
            # core/loop 的 AutoRetryPolicy 统一接管重试，禁用 SDK 隐式重试以防乘法放大并保证零延迟取消
            call_kwargs["max_retries"] = 0
        astream_fn = getattr(llm, "astream_events", None)
        if callable(astream_fn):
            event_stream = astream_fn(
                messages=view,
                tools=tool_schemas,
                model=model,
                signal=signal,
                **call_kwargs,
            )
        else:
            acc = StreamAccumulator()
            event_stream = acc.stream(
                llm.achat_stream(
                    messages=view,
                    tools=tool_schemas,
                    model=model,
                    **call_kwargs,
                ),
                signal=signal,
            )

        events_yielded: list[Event] = []
        has_emitted_start = False
        has_emitted_output = False
        error_event: StreamErrorEvent | None = None

        async for ev in event_stream:
            if isinstance(ev, StreamErrorEvent):
                error_event = ev
                break
            elif isinstance(ev, StreamStartEvent):
                events_yielded.append(MessageStart(ev.partial))
            elif isinstance(ev, TextDeltaEvent):
                while events_yielded:
                    has_emitted_start = True
                    yield events_yielded.pop(0)
                has_emitted_output = True
                yield MessageUpdate(
                    message=ev.partial, chunk=StreamChunk(content=ev.delta)
                )
            elif isinstance(ev, ThinkingDeltaEvent):
                while events_yielded:
                    has_emitted_start = True
                    yield events_yielded.pop(0)
                has_emitted_output = True
                yield MessageUpdate(
                    message=ev.partial,
                    chunk=StreamChunk(
                        content="", metadata={"reasoning_content": ev.delta}
                    ),
                )
            elif isinstance(ev, ToolCallDoneEvent):
                while events_yielded:
                    has_emitted_start = True
                    yield events_yielded.pop(0)
                has_emitted_output = True
                yield MessageUpdate(
                    message=ev.partial,
                    chunk=StreamChunk(content="", tool_calls=[ev.tool_call]),
                )
            elif isinstance(ev, StreamDoneEvent):
                while events_yielded:
                    has_emitted_start = True
                    yield events_yielded.pop(0)
                if not has_emitted_start:
                    has_emitted_start = True
                    yield MessageStart(Message(role="assistant", content=""))
                if ev.usage and context_manager is not None:
                    rec_fn = getattr(context_manager, "record_usage", None)
                    if callable(rec_fn):
                        with contextlib.suppress(Exception):
                            rec_fn(ev.usage)
                yield MessageEnd(ev.message)

        if error_event is not None:
            # 1. 用户主动取消信号触发，直接终止，绝不重试
            if signal is not None and signal.is_cancelled():
                while events_yielded:
                    has_emitted_start = True
                    yield events_yielded.pop(0)
                if not has_emitted_start:
                    yield MessageStart(Message(role="assistant", content=""))
                yield MessageEnd(error_event.error)
                return

            exc = error_event.exc
            err_msg = str(exc) if exc is not None else str(error_event.error.content)

            # 2. 判定是否满足重试条件 (尚未向下游发出增量、未超过最大重试次数且属于可重试瞬时异常)
            if (
                not has_emitted_output
                and exc is not None
                and policy.is_retryable(exc)
                and attempt <= policy.max_retries
            ):
                retry_after = extract_retry_after(exc)
                try:
                    delay_ms = int(
                        policy.compute_delay_ms(
                            attempt=attempt, retry_after=retry_after
                        )
                    )
                except Exception:
                    delay_ms = 1000

                yield AutoRetryStart(
                    attempt=attempt,
                    max_attempts=policy.max_retries,
                    delay_ms=delay_ms,
                    error_message=err_msg,
                )

                # 可中断的延迟等待（优先使用取消回调零延迟唤醒，回退短轮询）
                sleep_sec = delay_ms / 1000.0
                cancelled_during_wait = False
                if signal is not None:
                    if signal.is_cancelled():
                        cancelled_during_wait = True
                    elif sleep_sec > 0:
                        add_cb = getattr(signal, "add_callback", None)
                        if callable(add_cb):
                            cancel_ev = asyncio.Event()
                            loop_ref = asyncio.get_running_loop()
                            add_cb(lambda: loop_ref.call_soon_threadsafe(cancel_ev.set))
                            try:
                                await asyncio.wait_for(cancel_ev.wait(), timeout=sleep_sec)
                                cancelled_during_wait = signal.is_cancelled()
                            except TimeoutError:
                                cancelled_during_wait = signal.is_cancelled()
                        else:
                            step = 0.05
                            slept = 0.0
                            while slept < sleep_sec:
                                if signal.is_cancelled():
                                    cancelled_during_wait = True
                                    break
                                wait_slice = min(step, sleep_sec - slept)
                                await asyncio.sleep(wait_slice)
                                slept += wait_slice
                else:
                    await asyncio.sleep(sleep_sec)

                if cancelled_during_wait:
                    yield AutoRetryEnd(
                        success=False, attempt=attempt, final_error="Cancelled by user"
                    )
                    cancel_msg = Message(
                        role="assistant",
                        content="",
                        metadata={"stop_reason": "cancelled"},
                    )
                    if not has_emitted_start:
                        yield MessageStart(Message(role="assistant", content=""))
                    yield MessageEnd(cancel_msg)
                    return

                continue
            else:
                if is_retry:
                    yield AutoRetryEnd(
                        success=False, attempt=attempt - 1, final_error=err_msg
                    )
                while events_yielded:
                    has_emitted_start = True
                    yield events_yielded.pop(0)
                if not has_emitted_start:
                    yield MessageStart(Message(role="assistant", content=""))
                yield MessageEnd(error_event.error)
                return
        else:
            if is_retry:
                yield AutoRetryEnd(success=True, attempt=attempt - 1)
            return


__all__ = ["_assistant_turn"]
