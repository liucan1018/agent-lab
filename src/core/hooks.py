"""专职 Hook 拦截点契约与 HookRegistry —— Agent 关键节点双向拦截干预与控制流门禁。

架构设计（对齐 Pi 架构）：
1. 专职 Hook 拦截点契约（*Hook）：独立于 Event，专职控制流拦截、入参安全审批与出参改写。
2. 统一干预结果模型（HookResult）：携带 block、reason、updated_* 属性，指示核心状态机如何处置。
3. HookRegistry：负责拦截钩子的注册、注销、async/sync 混合调用及严格的 Never-Throw 异常隔离。
"""

from __future__ import annotations

import contextlib
import inspect
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

from llm import Message, MessageContent

logger = logging.getLogger(__name__)


# ── 五大专职 Hook 拦截点契约（独立门禁系统，非 Event）
@dataclass(frozen=True)
class UserInputHook:
    """Hook 1 (input): 拦截或改写用户原始输入内容。"""

    input_content: MessageContent


@dataclass(frozen=True)
class AgentStartHook:
    """Hook 2 (before_agent_start): 拦截启动或动态重写 system_prompt。"""

    system_prompt: str


@dataclass(frozen=True)
class BeforeModelCallHook:
    """Hook 3 (context): 调模型前 1ms 审查或临时改写发送视图。"""

    messages: list[Message]
    iteration: int


@dataclass(frozen=True)
class ToolCallHook:
    """Hook 4 (tool_call): 工具执行前安全审批、阻断高危命令或改写入参。"""

    tool_call_id: str
    tool_name: str
    args: dict[str, Any]


@dataclass(frozen=True)
class ToolResultHook:
    """Hook 5 (tool_result): 工具执行后改写返回内容或篡改报错状态。"""

    tool_call_id: str
    tool_name: str
    result: str
    is_error: bool
    terminate: bool = False


@dataclass(frozen=True)
class HookResult:
    """Hook 拦截点的统一干预结果。返回 None = 纯观察，返回 HookResult = 干预。

    - UserInputHook 用 block / reason / updated_input（拦截 / 改写用户输入）
    - AgentStartHook 用 block / reason / updated_system_prompt（拦截 / 改写 system prompt）
    - BeforeModelCallHook 用 block / reason / updated_messages（拦截 / 临时改写送给 LLM 的 messages 视图）
    - ToolCallHook 用 block / reason / updated_args（拦截 / 改参数）
    - ToolResultHook 用 updated_result（改结果）
    """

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
    """Hook 注册表：Hook 类型 → callback 列表。

    支持 async / sync 钩子混合执行与 Never-Throw 异常捕获隔离。
    """

    def __init__(self) -> None:
        self._handlers: dict[type, list[Callable[..., Any]]] = {}

    def register(self, hook_cls: type, callback: Callable[..., Any]) -> None:
        """挂一个 hook 回调到 hook 类型。同一 hook 可挂多个，按注册顺序触发。"""
        self._handlers.setdefault(hook_cls, []).append(callback)

    def unregister(self, hook_cls: type, callback: Callable[..., Any]) -> None:
        """移除 hook 回调。"""
        with contextlib.suppress(ValueError):
            self._handlers.get(hook_cls, []).remove(callback)

    def iter_hooks(
        self, hook_types: Sequence[type] | None = None
    ) -> list[tuple[type, Callable[..., Any]]]:
        """导出已注册的 (hook_cls, callback) 列表（可按类型过滤，供子代理继承安全门禁）。"""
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
        """异步触发 hook 的所有回调，支持协程与普通函数。

        - 任一回调返回 block=True 时立即短路阻断。
        - 仅做改写（updated_* / terminate）的回调会把更新结果链式传递给后续回调，
          确保后续安全审批钩子不会被前面的改写钩子绕过。
        - 记录回调异常。工具审批异常时阻断工具，其余钩子继续执行后续回调。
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
