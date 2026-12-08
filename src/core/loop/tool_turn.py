"""工具执行轮次：Preflight 广播、Hook 审批与改参、并发/串行批执行与异常中断配对合成。"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import threading
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from typing import Any

from core.events import (
    Event,
    MessageEnd,
    MessageStart,
    ToolExecutionEnd,
    ToolExecutionStart,
    ToolExecutionUpdate,
)
from core.hooks import HookResult, ToolCallHook, ToolResultHook
from core.registry import ToolRegistry
from core.tool_history import _INTERRUPTED_TOOL_RESULT
from core.tools import ToolResult
from llm.models import Message, MessageContent, ToolCall

from .cancel import CancellationToken


def _as_messages(items: Sequence[Message | MessageContent]) -> list[Message]:
    """安全归一化字符串或消息序列为标准 Message 列表。"""
    return [
        m if isinstance(m, Message) else Message(role="user", content=m) for m in items
    ]


def _coerce_tool_call(tc: Any) -> ToolCall:
    """安全归一化工具调用为 ToolCall 实体，Never-Throw 捕获畸形入参。"""
    if isinstance(tc, ToolCall):
        return tc
    try:
        if isinstance(tc, dict) and "id" not in tc:
            tc = {**tc, "id": ""}
        return ToolCall.model_validate(tc)
    except Exception as exc:
        raw_id = getattr(tc, "id", None)
        if not raw_id:
            raw_id = tc.get("id", "") if isinstance(tc, dict) else ""
        raw_name = getattr(tc, "name", None)
        if not raw_name:
            raw_name = tc.get("name", "") if isinstance(tc, dict) else ""
        return ToolCall(
            id=str(raw_id if raw_id else ""),
            name=str(raw_name if raw_name else ""),
            error=f"Invalid tool call: {exc}",
        )


def _synthesize_interrupted_tool_calls(
    tool_calls: Sequence[Any],
    *,
    reason: str = _INTERRUPTED_TOOL_RESULT,
) -> list[Message]:
    """统一生成标准的中断工具结果，保证 assistant(tool_calls) 与 tool 结果配对闭合。"""
    res = []
    for tc in tool_calls:
        c = _coerce_tool_call(tc)
        res.append(
            Message(
                role="tool",
                content=reason,
                metadata={"tool_call_id": c.id, "tool_name": c.name, "is_error": True},
            )
        )
    return res


async def _fail_tool_calls_from_truncated_message(
    tool_calls: Sequence[Any],
) -> AsyncIterator[Event]:
    """当模型因触达 Token 上限导致输出截断 (stop_reason='length') 时，安全拦截所有工具调用。"""
    for tc in tool_calls:
        call = _coerce_tool_call(tc)
        yield ToolExecutionStart(
            tool_call_id=call.id,
            tool_name=call.name,
            args=call.args,
        )
        err_msg = (
            f'Tool call "{call.name}" was not executed: the response hit the output '
            "token limit, so its arguments may be truncated. Re-issue the tool call with complete arguments."
        )
        yield ToolExecutionEnd(
            tool_call_id=call.id,
            tool_name=call.name,
            result=err_msg,
            is_error=True,
        )
        tool_msg = Message(
            role="tool",
            content=err_msg,
            metadata={
                "tool_call_id": call.id,
                "tool_name": call.name,
                "is_error": True,
            },
        )
        yield MessageStart(tool_msg)
        yield MessageEnd(tool_msg)


async def _execute_tools_turn(
    *,
    tool_calls: Sequence[Any],
    registry: ToolRegistry,
    before_tool_call: (
        Callable[[ToolCallHook], Awaitable[HookResult | None] | HookResult | None]
        | None
    ) = None,
    after_tool_call: (
        Callable[[ToolResultHook], Awaitable[HookResult | None] | HookResult | None]
        | None
    ) = None,
    signal: CancellationToken | None = None,
) -> AsyncIterator[Event]:
    """专职工具批处理执行车间：Preflight 广播 -> 审批改参 -> 并发批执行 -> 结果改写 -> 结果广播。"""
    parsed_calls: list[ToolCall] = [_coerce_tool_call(tc) for tc in tool_calls]
    for call in parsed_calls:
        yield ToolExecutionStart(
            tool_call_id=call.id, tool_name=call.name, args=call.args
        )

    prepared_calls: list[tuple[int, ToolCall, dict[str, Any]]] = []
    direct_results: dict[int, ToolResult] = {}

    for idx, call in enumerate(parsed_calls):
        if call.error is not None:
            direct_results[idx] = ToolResult(ok=False, error=call.error)
            continue

        if signal is not None and signal.is_cancelled():
            direct_results[idx] = ToolResult(ok=False, error=_INTERRUPTED_TOOL_RESULT)
            continue

        current_args = call.args
        err: str | None = None
        block_terminate: bool = False
        if before_tool_call is not None:
            try:
                decision = before_tool_call(
                    ToolCallHook(
                        tool_call_id=call.id, tool_name=call.name, args=current_args
                    )
                )
                if inspect.isawaitable(decision):
                    decision = await decision
                if decision is not None:
                    if decision.block:
                        err = f"Tool '{call.name}' blocked: {decision.reason or 'blocked by policy'}"
                        if decision.terminate is not None:
                            block_terminate = decision.terminate
                    elif decision.updated_args is not None:
                        current_args = decision.updated_args
            except Exception as exc:
                err = f"Error in before_tool_call for '{call.name}': {exc}"

        if err is not None:
            direct_results[idx] = ToolResult(
                ok=False, error=err, terminate=block_terminate
            )
        else:
            prepared_calls.append((idx, call, current_args))

    cancelled_exc: asyncio.CancelledError | None = None
    if signal is not None and signal.is_cancelled():
        for idx, _, _ in prepared_calls:
            direct_results[idx] = ToolResult(ok=False, error=_INTERRUPTED_TOOL_RESULT)
    elif prepared_calls:
        queue: asyncio.Queue[Event | object] = asyncio.Queue()
        _SENTINEL = object()
        loop = asyncio.get_running_loop()
        loop_thread_id = threading.get_ident()

        def safe_put(item: Event | object) -> None:
            if threading.get_ident() == loop_thread_id:
                queue.put_nowait(item)
            else:
                with contextlib.suppress(RuntimeError):
                    loop.call_soon_threadsafe(queue.put_nowait, item)

        def make_on_update(
            call_id: str, tool_name: str, args: dict[str, Any]
        ) -> Callable[[Any], None]:
            def on_update(partial: Any) -> None:
                safe_put(
                    ToolExecutionUpdate(
                        tool_call_id=call_id,
                        tool_name=tool_name,
                        args=args,
                        partial_result=partial,
                    )
                )

            return on_update

        calls_to_run = [
            (
                call.name,
                current_args,
                make_on_update(call.id, call.name, current_args),
                call.id,
            )
            for _, call, current_args in prepared_calls
        ]

        async def _run_batch() -> list[ToolResult]:
            try:
                return await registry.execute_batch(calls_to_run, signal=signal)
            finally:
                safe_put(_SENTINEL)

        runner = asyncio.create_task(_run_batch())
        try:
            while True:
                item = await queue.get()
                if item is _SENTINEL:
                    break
                if isinstance(item, Event):
                    yield item
            batch_out = await runner
            for (idx, _, _), res in zip(prepared_calls, batch_out, strict=False):
                direct_results[idx] = res
        except asyncio.CancelledError as exc:
            cancelled_exc = exc
            for idx, _, _ in prepared_calls:
                if idx not in direct_results:
                    direct_results[idx] = ToolResult(
                        ok=False, error=_INTERRUPTED_TOOL_RESULT
                    )
        except Exception as exc:
            for idx, _, _ in prepared_calls:
                if idx not in direct_results:
                    direct_results[idx] = ToolResult(
                        ok=False, error=f"Tool execution failed: {exc}"
                    )
        finally:
            if not runner.done():
                runner.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await runner

    for idx, call in enumerate(parsed_calls):
        res = direct_results.get(
            idx, ToolResult(ok=False, error=_INTERRUPTED_TOOL_RESULT)
        )
        obs = res.serialize()
        is_err = not res.ok
        effective_terminate = res.terminate

        if isinstance(obs, list):
            text_view = (
                "\n".join(
                    str(item.get("text", ""))
                    for item in obs
                    if isinstance(item, dict) and item.get("type") == "text"
                )
                or "[Multimodal content]"
            )
        else:
            text_view = str(obs)

        if (
            after_tool_call is not None
            and cancelled_exc is None
            and not (signal is not None and signal.is_cancelled())
        ):
            try:
                decision = after_tool_call(
                    ToolResultHook(
                        tool_call_id=call.id,
                        tool_name=call.name,
                        result=text_view,
                        is_error=is_err,
                        terminate=effective_terminate,
                    )
                )
                if inspect.isawaitable(decision):
                    decision = await decision
                if decision is not None:
                    if decision.block:
                        obs = f"Tool '{call.name}' blocked: {decision.reason or 'blocked by policy'}"
                        text_view = obs
                        is_err = True
                    elif decision.updated_result is not None:
                        obs = decision.updated_result
                        text_view = str(decision.updated_result)
                        if decision.is_error is not None:
                            is_err = decision.is_error
                    elif decision.is_error is not None:
                        is_err = decision.is_error
                    if decision.terminate is not None:
                        effective_terminate = decision.terminate
            except Exception as exc:
                obs = f"Error in after_tool_call for '{call.name}': {exc}"
                text_view = obs
                is_err = True

        yield ToolExecutionEnd(
            tool_call_id=call.id,
            tool_name=call.name,
            result=text_view,
            is_error=is_err,
            terminate=effective_terminate,
        )

        tool_msg = Message(
            role="tool",
            content=obs,
            metadata={
                "tool_call_id": call.id,
                "tool_name": call.name,
                "is_error": is_err,
                "terminate": effective_terminate,
            },
        )
        yield MessageStart(tool_msg)
        yield MessageEnd(tool_msg)

    if cancelled_exc is not None:
        raise cancelled_exc


__all__ = [
    "_as_messages",
    "_coerce_tool_call",
    "_execute_tools_turn",
    "_fail_tool_calls_from_truncated_message",
    "_synthesize_interrupted_tool_calls",
]
