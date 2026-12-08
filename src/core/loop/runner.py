"""Agent 双层主循环（微观 ReAct + Steer / 宏观 Follow-up）与截断续写保护。"""

from __future__ import annotations

import inspect
import logging
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from typing import Any

from core.events import (
    AgentEnd,
    AgentStart,
    ContextCompacted,
    Event,
    MessageEnd,
    MessageStart,
    TurnEnd,
    TurnStart,
)
from core.hooks import BeforeModelCallHook, HookResult, ToolCallHook, ToolResultHook
from core.registry import ToolRegistry
from core.retry import AutoRetryPolicy
from core.tool_history import _INTERRUPTED_TOOL_RESULT, clean_provider_context
from core.types import ContextManagerProtocol, LLMProtocol
from llm.models import Message, MessageContent, TurnOutcome

from .cancel import CancellationToken
from .model_turn import _assistant_turn
from .tool_turn import (
    _as_messages,
    _execute_tools_turn,
    _fail_tool_calls_from_truncated_message,
    _synthesize_interrupted_tool_calls,
)

logger = logging.getLogger(__name__)

DEFAULT_MAX_TURNS = 32


async def run_agent_loop(
    *,
    llm: LLMProtocol | Any,
    messages: list[Message],
    tools: ToolRegistry | Sequence[Any] | None = None,
    context_manager: ContextManagerProtocol | Any | None = None,
    model: str | None = None,
    system: str = "",
    prompts: Sequence[Message | MessageContent] = (),
    signal: CancellationToken | None = None,
    get_steering_messages: (
        Callable[[], Sequence[Message | MessageContent]] | None
    ) = None,
    get_follow_up_messages: (
        Callable[[], Sequence[Message | MessageContent]] | None
    ) = None,
    before_model_call: (
        Callable[
            [BeforeModelCallHook], Awaitable[HookResult | None] | HookResult | None
        ]
        | None
    ) = None,
    before_tool_call: (
        Callable[[ToolCallHook], Awaitable[HookResult | None] | HookResult | None]
        | None
    ) = None,
    after_tool_call: (
        Callable[[ToolResultHook], Awaitable[HookResult | None] | HookResult | None]
        | None
    ) = None,
    retry_policy: AutoRetryPolicy | None = None,
    max_turns: int = DEFAULT_MAX_TURNS,
) -> AsyncIterator[Event]:
    """驱动模型和工具的异步循环，并限制本次运行的轮次。"""
    if type(max_turns) is not int or max_turns < 1:
        raise ValueError("max_turns must be a positive integer")

    if isinstance(tools, ToolRegistry):
        registry = tools
    else:
        registry = ToolRegistry()
        for t in tools or ():
            registry.register(t)

    if signal is not None and signal.is_cancelled():
        yield AgentEnd(
            messages=list(messages),
            final_text=None,
            iterations=0,
            stop_reason="cancelled",
        )
        return

    if system and (not messages or messages[0].role != "system"):
        messages.insert(0, Message(role="system", content=system))
    elif not system and messages and messages[0].role == "system":
        system = messages[0].text_content

    converted_prompts = _as_messages(prompts)
    user_input = converted_prompts[0].text_content if converted_prompts else ""

    yield AgentStart(system_prompt=system, user_input=user_input)
    for p_msg in converted_prompts:
        messages.append(p_msg)
        yield MessageStart(p_msg)
        yield MessageEnd(p_msg)

    iteration = 0
    final_text: str | None = None
    pending_messages: list[Message] = []
    length_continuations = 0
    MAX_LENGTH_CONTINUATIONS = 3
    if not converted_prompts and get_steering_messages is not None:
        init_steer = get_steering_messages()
        if init_steer:
            pending_messages.extend(_as_messages(init_steer))

    while True:
        has_more_tools = True

        while has_more_tools or pending_messages:
            if iteration >= max_turns:
                yield AgentEnd(
                    messages=list(messages),
                    final_text=None,
                    iterations=iteration,
                    stop_reason="max_turns",
                )
                return
            iteration += 1

            if pending_messages:
                for p_msg in pending_messages:
                    messages.append(p_msg)
                    yield MessageStart(p_msg)
                    yield MessageEnd(p_msg)
                pending_messages = []

            yield TurnStart(iteration)

            view = (
                await context_manager.prepare(messages) if context_manager else messages
            )
            view = clean_provider_context(view)

            comp_info = (
                getattr(context_manager, "pending_compaction", None)
                if context_manager is not None
                else None
            )
            if comp_info is not None:
                yield ContextCompacted(
                    tokens_before=comp_info.tokens_before,
                    tokens_after=comp_info.tokens_after,
                    summarized_count=comp_info.summarized_count,
                )

            if before_model_call is not None:
                try:
                    decision = before_model_call(
                        BeforeModelCallHook(messages=list(view), iteration=iteration)
                    )
                    if inspect.isawaitable(decision):
                        decision = await decision
                    if decision is not None:
                        if decision.block:
                            reason = f": {decision.reason}" if decision.reason else ""
                            yield TurnEnd(message=None, tool_results=[])
                            yield AgentEnd(
                                messages=list(messages),
                                final_text=f"(blocked{reason})",
                                iterations=iteration,
                                stop_reason="blocked",
                            )
                            return
                        if decision.updated_messages is not None:
                            view = decision.updated_messages
                except Exception as exc:
                    logger.warning("Error in before_model_call callback: %s", exc)

            assistant: Message | None = None
            async for ev in _assistant_turn(
                llm=llm,
                view=view,
                tool_schemas=registry.get_schemas(),
                model=model,
                signal=signal,
                context_manager=context_manager,
                retry_policy=retry_policy,
            ):
                yield ev
                if isinstance(ev, MessageEnd):
                    assistant = ev.message

            if assistant is None:
                assistant = Message(
                    role="assistant",
                    content="Provider produced no assistant message",
                    metadata={"stop_reason": "error"},
                )
                yield MessageStart(assistant)
                yield MessageEnd(assistant)

            messages.append(assistant)

            metadata = assistant.metadata or {}
            outcome = metadata.get("stop_reason")
            calls = metadata.get("tool_calls") or []
            is_truncated = outcome == TurnOutcome.LENGTH.value
            is_tool_turn = outcome == TurnOutcome.TOOL_CALLS.value

            stop_reason = None
            if outcome in ("cancelled", TurnOutcome.ABORTED.value):
                stop_reason = "cancelled"
            elif outcome in (TurnOutcome.REFUSAL.value, TurnOutcome.CONTENT_FILTER.value):
                stop_reason = outcome
            elif (
                outcome in ("error", TurnOutcome.PROVIDER_ERROR.value, TurnOutcome.UNKNOWN.value)
                or (calls and not (is_tool_turn or is_truncated))
            ):
                stop_reason = "error"

            if stop_reason is not None:
                tool_reason = (
                    _INTERRUPTED_TOOL_RESULT
                    if stop_reason == "cancelled"
                    else f"Tool execution blocked by model outcome: {outcome or 'missing'}"
                )
                synth_tools = _synthesize_interrupted_tool_calls(calls, reason=tool_reason)
                for s in synth_tools:
                    messages.append(s)
                    yield MessageStart(s)
                    yield MessageEnd(s)
                yield TurnEnd(message=assistant, tool_results=synth_tools)
                final_text = None
                if stop_reason == "error":
                    final_text = assistant.text_content or (
                        f"Invalid model outcome: {outcome or 'missing'}"
                    )
                elif stop_reason != "cancelled":
                    final_text = assistant.text_content or metadata.get("refusal")
                yield AgentEnd(
                    messages=list(messages),
                    final_text=final_text,
                    iterations=iteration,
                    stop_reason=stop_reason,
                )
                return

            tool_results: list[Message] = []
            if calls:
                length_continuations = 0
                tool_stream = (
                    _fail_tool_calls_from_truncated_message(calls)
                    if is_truncated
                    else _execute_tools_turn(
                        tool_calls=calls,
                        registry=registry,
                        before_tool_call=before_tool_call,
                        after_tool_call=after_tool_call,
                        signal=signal,
                    )
                )
                async for ev in tool_stream:
                    yield ev
                    if isinstance(ev, MessageEnd) and ev.message.role == "tool":
                        tool_results.append(ev.message)
                        messages.append(ev.message)

                terminating_obs = [
                    m.text_content
                    for m in tool_results
                    if (m.metadata or {}).get("terminate")
                ]
                if terminating_obs:
                    has_more_tools = False
                    final_text = assistant.text_content or terminating_obs[-1]
                else:
                    has_more_tools = True
            elif is_truncated and length_continuations < MAX_LENGTH_CONTINUATIONS:
                length_continuations += 1
                continuation_msg = Message(
                    role="user",
                    content="[System: Your previous response reached the maximum output token limit. Please continue your response and proceed to call tools to execute your plan.]",
                )
                messages.append(continuation_msg)
                yield MessageStart(continuation_msg)
                yield MessageEnd(continuation_msg)
                has_more_tools = True
            else:
                has_more_tools = False
                final_text = assistant.text_content

            yield TurnEnd(message=assistant, tool_results=tool_results)

            if signal is not None and signal.is_cancelled():
                yield AgentEnd(
                    messages=list(messages),
                    final_text=final_text,
                    iterations=iteration,
                    stop_reason="cancelled",
                )
                return

            if iteration < max_turns and get_steering_messages is not None:
                steer_msgs = get_steering_messages()
                if steer_msgs:
                    pending_messages = _as_messages(steer_msgs)

        if iteration < max_turns and get_follow_up_messages is not None:
            followups = get_follow_up_messages()
            if followups:
                pending_messages = _as_messages(followups)
                continue
        break

    yield AgentEnd(
        messages=list(messages),
        final_text=final_text,
        iterations=iteration,
        stop_reason="end_turn",
    )


__all__ = ["DEFAULT_MAX_TURNS", "run_agent_loop"]
