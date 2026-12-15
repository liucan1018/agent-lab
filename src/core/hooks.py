"""运行时钩子允许回调阻断执行或改写数据，生命周期事件只负责通知。"""

from __future__ import annotations

import contextlib
import inspect
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

from llm import Message, MessageContent

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class UserInputHook:
    """在用户输入写入会话前检查或改写内容。"""

    input_content: MessageContent


@dataclass(frozen=True)
class AgentStartHook:
    """启动前可阻断本次运行或临时替换系统提示。"""

    system_prompt: str


@dataclass(frozen=True)
class BeforeModelCallHook:
    """请求模型前检查或替换本轮消息视图。"""

    messages: list[Message]
    iteration: int


@dataclass(frozen=True)
class ToolCallHook:
    """执行前审批工具调用，必要时改写参数。"""

    tool_call_id: str
    tool_name: str
    args: dict[str, Any]


@dataclass(frozen=True)
class ToolResultHook:
    """在工具结果写回历史前调整内容、错误标记或终止标记。"""

    tool_call_id: str
    tool_name: str
    result: str
    is_error: bool
    terminate: bool = False


@dataclass(frozen=True)
class HookResult:
    """回调返回 None 表示不干预。返回 HookResult 时，未指定的字段保留前序回调的决定。"""

    block: bool = False
    reason: str | None = None
    updated_input: MessageContent | None = None
    updated_system_prompt: str | None = None
    updated_messages: list[Message] | None = None
    updated_args: dict[str, Any] | None = None
    updated_result: str | None = None
    is_error: bool | None = None
    terminate: bool | None = None


class HookRegistry:
    """按注册顺序调用同一类型的同步或异步回调。"""

    def __init__(self) -> None:
        self._handlers: dict[type, list[Callable[..., Any]]] = {}

    def register(self, hook_cls: type, callback: Callable[..., Any]) -> None:
        self._handlers.setdefault(hook_cls, []).append(callback)

    def unregister(self, hook_cls: type, callback: Callable[..., Any]) -> None:
        with contextlib.suppress(ValueError):
            self._handlers.get(hook_cls, []).remove(callback)

    def iter_hooks(
        self, hook_types: Sequence[type] | None = None
    ) -> list[tuple[type, Callable[..., Any]]]:
        """按类型导出回调，供子代理继承工具审批和结果处理规则。"""
        types = tuple(hook_types) if hook_types is not None else tuple(self._handlers)
        return [
            (hook_cls, cb)
            for hook_cls in types
            for cb in self._handlers.get(hook_cls, ())
        ]

    @staticmethod
    def _apply_to_payload(payload: Any, result: HookResult) -> Any:
        if isinstance(payload, UserInputHook) and result.updated_input is not None:
            return replace(payload, input_content=result.updated_input)
        if isinstance(payload, AgentStartHook) and result.updated_system_prompt is not None:
            return replace(payload, system_prompt=result.updated_system_prompt)
        if isinstance(payload, BeforeModelCallHook) and result.updated_messages is not None:
            return replace(payload, messages=result.updated_messages)
        if isinstance(payload, ToolCallHook) and result.updated_args is not None:
            return replace(payload, args=result.updated_args)
        if isinstance(payload, ToolResultHook):
            updates: dict[str, Any] = {}
            if result.updated_result is not None:
                updates["result"] = result.updated_result
            if result.is_error is not None:
                updates["is_error"] = result.is_error
            if result.terminate is not None:
                updates["terminate"] = result.terminate
            if updates:
                return replace(payload, **updates)
        return payload

    @staticmethod
    def _merge_results(base: HookResult | None, incoming: HookResult) -> HookResult:
        if base is None:
            return incoming
        return HookResult(
            block=base.block or incoming.block,
            reason=incoming.reason if incoming.reason is not None else base.reason,
            updated_input=incoming.updated_input if incoming.updated_input is not None else base.updated_input,
            updated_system_prompt=(
                incoming.updated_system_prompt
                if incoming.updated_system_prompt is not None
                else base.updated_system_prompt
            ),
            updated_messages=(
                incoming.updated_messages if incoming.updated_messages is not None else base.updated_messages
            ),
            updated_args=incoming.updated_args if incoming.updated_args is not None else base.updated_args,
            updated_result=incoming.updated_result if incoming.updated_result is not None else base.updated_result,
            is_error=incoming.is_error if incoming.is_error is not None else base.is_error,
            terminate=incoming.terminate if incoming.terminate is not None else base.terminate,
        )

    async def emit(self, hook_payload: Any) -> HookResult | None:
        """阻断决定立即生效。每次改写都传给后续回调，使审批检查实际使用的参数。

        工具审批回调异常时拒绝执行，其他回调异常只记录日志并继续。
        """
        current_payload = hook_payload
        merged: HookResult | None = None
        for cb in list(self._handlers.get(type(hook_payload), [])):
            try:
                if inspect.iscoroutinefunction(cb):
                    result = await cb(current_payload)
                else:
                    result = cb(current_payload)
                    if inspect.isawaitable(result):
                        result = await result
                if isinstance(result, HookResult):
                    if result.block:
                        return self._merge_results(merged, result)
                    merged = self._merge_results(merged, result)
                    current_payload = self._apply_to_payload(current_payload, result)
                elif result is not None:
                    return result
            except Exception as e:
                logger.error(
                    "Hook callback %r failed on %s: %s",
                    cb,
                    type(hook_payload).__name__,
                    e,
                    exc_info=True,
                )
                if isinstance(hook_payload, ToolCallHook):
                    return HookResult(block=True, reason="Tool approval hook failed")
        return merged
