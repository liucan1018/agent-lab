from __future__ import annotations

import asyncio
import contextlib
import copy
import inspect
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from core.background import BackgroundRunner
from core.context import ContextManager, ContextSessionBridge
from core.ecosystem import AgentEcosystem
from core.events import (
    AgentEnd,
    ContextCompacted,
    Event,
    MessageEnd,
)
from core.extensions import ExtensionManager
from core.hooks import (
    AgentStartHook,
    HookRegistry,
    UserInputHook,
)
from core.loop import DEFAULT_MAX_TURNS, CancellationToken, run_agent_loop
from core.memory import MemoryStore
from core.message_queue import MessageQueue, QueuedMessage
from core.plugins import PluginManager
from core.registry import ToolRegistry
from core.scheduler.resources import WorkspaceLockManager
from core.retry import AutoRetryPolicy
from core.session import Session
from core.skills import Skill, SkillManager
from core.subagents import SubagentManager
from core.task_store import TaskStore
from core.tool_history import clean_provider_context
from core.tools import Tool
from llm.client import LLM
from llm.models import Message, MessageContent, TurnOutcome

_UNSET: Any = object()


@dataclass(frozen=True)
class AgentConfig:
    """可在多个代理间复用的运行时配置。"""

    system_prompt: str | None = None
    model: str | None = None
    context_budget: int | None = None
    keep_recent_tokens: int | None = None
    context_manager_factory: Callable[..., ContextManager] = ContextManager
    skill_dirs: Sequence[str | Path] | None = None
    subagent_dirs: Sequence[str | Path] | None = None
    extension_dirs: Sequence[str | Path] | None = None
    plugin_dirs: Sequence[str | Path] | None = None
    memory_dir: str | Path | None | Literal[False] = None
    task_store: TaskStore | Path | str | None | Literal[False] = None
    steering_mode: Literal["one-at-a-time", "all"] = "one-at-a-time"
    followup_mode: Literal["one-at-a-time", "all"] = "one-at-a-time"
    hooks: Sequence[tuple[type, Callable[..., Any]]] | None = None
    retry_policy: AutoRetryPolicy | None = None
    max_turns: int = DEFAULT_MAX_TURNS
    ecosystem: AgentEcosystem | None = None

    def _with_overrides(self, **options: Any) -> AgentConfig:
        """只忽略未传入的选项，显式 None 和 False 均可覆盖已有值。"""
        return replace(self, **{key: value for key, value in options.items() if value is not _UNSET})


class Agent:
    """装配运行时，协调输入钩子、核心循环、会话写入和事件订阅。"""

    def __init__(
        self,
        *,
        llm: LLM,
        tools: list[Tool],
        session: Session,
        config: AgentConfig | None = None,
        lock_manager: WorkspaceLockManager | None = None,
        system_prompt: str | None = _UNSET,
        context_budget: int | None = _UNSET,
        keep_recent_tokens: int | None = _UNSET,
        context_manager_factory: Callable[..., ContextManager] = _UNSET,
        skill_dirs: Sequence[str | Path] | None = _UNSET,
        model: str | None = _UNSET,
        subagent_dirs: Sequence[str | Path] | None = _UNSET,
        extension_dirs: Sequence[str | Path] | None = _UNSET,
        plugin_dirs: Sequence[str | Path] | None = _UNSET,
        memory_dir: str | Path | None | Literal[False] = _UNSET,
        task_store: TaskStore | Path | str | None | Literal[False] = _UNSET,
        steering_mode: Literal["one-at-a-time", "all"] = _UNSET,
        followup_mode: Literal["one-at-a-time", "all"] = _UNSET,
        hooks: Sequence[tuple[type, Callable[..., Any]]] | None = _UNSET,
        retry_policy: AutoRetryPolicy | None = _UNSET,
        max_turns: int = _UNSET,
        ecosystem: AgentEcosystem | None = _UNSET,
    ):
        resolved = (config or AgentConfig())._with_overrides(
            system_prompt=system_prompt,
            context_budget=context_budget,
            keep_recent_tokens=keep_recent_tokens,
            context_manager_factory=context_manager_factory,
            skill_dirs=skill_dirs,
            model=model,
            subagent_dirs=subagent_dirs,
            extension_dirs=extension_dirs,
            plugin_dirs=plugin_dirs,
            memory_dir=memory_dir,
            task_store=task_store,
            steering_mode=steering_mode,
            followup_mode=followup_mode,
            hooks=hooks,
            retry_policy=retry_policy,
            max_turns=max_turns,
            ecosystem=ecosystem,
        )
        self.config = resolved
        self.llm = llm
        self.model = resolved.model  # 未指定模型时沿用客户端配置。
        self.session = session
        self._system_prompt = resolved.system_prompt
        self._current_signal: CancellationToken | None = None
        self._subscribers: list[Callable[[Event], Any]] = []
        self.hooks = HookRegistry()
        self.registry = ToolRegistry(
            lock_manager=lock_manager or WorkspaceLockManager.for_workspace(session.workspace)
        )
        self.ecosystem = (
            resolved.ecosystem
            if resolved.ecosystem is not None
            else AgentEcosystem.from_workspace(
                self.session.workspace,
                plugin_dirs=resolved.plugin_dirs,
                skill_dirs=resolved.skill_dirs,
                subagent_dirs=resolved.subagent_dirs,
                memory_dir=resolved.memory_dir,
                task_store=resolved.task_store,
            )
        )
        self.retry_policy = resolved.retry_policy or AutoRetryPolicy()
        self.max_turns = resolved.max_turns
        self.message_queue = MessageQueue(
            steering_mode=resolved.steering_mode, followup_mode=resolved.followup_mode
        )
        self.background_runner = BackgroundRunner(
            self.message_queue
        )
        self._cancel_tasks: set[asyncio.Task[None]] = set()

        self._register_tools(tools)
        self.extension_manager = ExtensionManager(
            self, resolved.extension_dirs
        )
        self._extensions_loaded = False
        self.messages = self._init_messages(
            session, resolved.system_prompt
        )
        self._base_system_messages = [m for m in self.messages if m.role == "system"]
        self._init_context(
            session,
            resolved.context_budget,
            resolved.keep_recent_tokens,
            resolved.context_manager_factory,
        )
        self._register_hooks(resolved.hooks)

    @property
    def plugin_manager(self) -> PluginManager:
        return self.ecosystem.plugin_manager

    @property
    def skill_manager(self) -> SkillManager:
        return self.ecosystem.skill_manager

    @property
    def subagent_manager(self) -> SubagentManager:
        return self.ecosystem.subagent_manager

    @property
    def memory_store(self) -> MemoryStore | None:
        return self.ecosystem.memory_store

    @property
    def task_store(self) -> TaskStore | None:
        return self.ecosystem.task_store

    def _register_tools(self, tools: list[Tool]) -> None:
        """先注册调用方提供的工具，挂载内置工具时若发现重名则抛出异常。"""
        for t in tools:
            self.registry.register(t)
        self.ecosystem.attach_to(self)

    def _init_messages(
        self, session: Session, system_prompt: str | None
    ) -> list[Message]:
        """根据当前配置重新生成系统提示，再接上会话当前分支的对话。"""
        parts = [
            p
            for p in (system_prompt or "", *self.ecosystem.system_prompt_sections())
            if p
        ]
        messages = session.get_full_history_messages()
        if parts:
            messages.insert(0, Message(role="system", content="\n\n".join(parts)))
        return messages

    def _init_context(
        self,
        session: Session,
        context_budget: int | None,
        keep_recent_tokens: int | None,
        context_manager_factory: Callable[..., ContextManager],
    ) -> None:
        """初始化上下文管理器并恢复会话中的摘要缓存。"""
        self._ctx_bridge = ContextSessionBridge(session)
        self._ctx = context_manager_factory(
            llm=self.llm,
            keep_recent_tokens=keep_recent_tokens,
            results_dir=self._ctx_bridge.results_dir(),
            **({} if context_budget is None else {"budget": context_budget}),
        )
        self._ctx_bridge.restore_cache(self._ctx)

    def _register_hooks(
        self, hooks: Sequence[tuple[type, Callable[..., Any]]] | None
    ) -> None:
        for target, callback in hooks or []:
            self.hooks.register(target, callback)

    @property
    def context_manager(self) -> ContextManager:
        return self._ctx

    @property
    def skills(self) -> list[Skill]:
        return self.skill_manager.list()

    @property
    def system_prompt(self) -> str | None:
        """Agent 配置的初始系统提示词。"""
        return self._system_prompt

    @property
    def is_running(self) -> bool:
        """当前是否正在执行 prompt_stream 轮次。"""
        return self._current_signal is not None

    def abort(self) -> None:
        """请求中止当前运行，清空排队消息并取消后台作业。"""
        if self._current_signal is not None:
            self._current_signal.cancel()
        self.message_queue.clear()
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self.background_runner._sync_cleanup()
        else:
            task = loop.create_task(self.background_runner.cancel_all())
            self._cancel_tasks.add(task)
            task.add_done_callback(self._cancel_tasks.discard)

    def subscribe(self, listener: Callable[[Event], Any]) -> Callable[[], None]:
        """订阅所有生命周期事件通知，返回取消订阅的回调函数。"""
        self._subscribers.append(listener)

        def unsubscribe() -> None:
            if listener in self._subscribers:
                self._subscribers.remove(listener)

        return unsubscribe

    def steer(self, message: MessageContent) -> None:
        """在下一轮模型请求前补充要求。"""
        self.message_queue.add_steering(message)

    def follow_up(self, message: MessageContent) -> None:
        """当前任务结束后继续处理追问。"""
        self.message_queue.add_followup(message)

    def clear_queue(self) -> list[QueuedMessage]:
        """清空转向消息和追问，返回被移除的内容。"""
        return self.message_queue.clear()

    def _get_steering_messages(self) -> Sequence[MessageContent]:
        return [m.content for m in self.message_queue.get_steering_messages()]

    def _get_follow_up_messages(self) -> Sequence[MessageContent]:
        return [m.content for m in self.message_queue.get_followup_messages()]

    async def initialize(self) -> None:
        """显式初始化延迟加载的扩展（幂等）。"""
        if not self._extensions_loaded:
            await self.extension_manager.load()
            self._extensions_loaded = True

    async def aclose(self) -> None:
        """释放扩展与后台运行器资源（幂等）。"""
        if self._extensions_loaded:
            await self.extension_manager.aclose()
            self._extensions_loaded = False
        await self.background_runner.cancel_all()

    def _blocked(self, reason: str | None) -> AgentEnd:
        return AgentEnd(
            messages=list(self.messages),
            final_text=f"(blocked: {reason})" if reason else "(blocked)",
            iterations=0,
            stop_reason="blocked",
        )

    async def _prepare_run(self, user_input: MessageContent) -> tuple[Message, str] | AgentEnd:
        """钩子可在输入落盘前阻断请求，系统提示改写只对本次运行生效。"""
        prompt = Message(role="user", content=user_input)
        decision = await self.hooks.emit(UserInputHook(input_content=copy.deepcopy(prompt.content)))
        if decision is not None:
            if decision.block:
                return self._blocked(decision.reason)
            if decision.updated_input is not None:
                prompt.content = copy.deepcopy(decision.updated_input)

        # 每次从当前分支恢复，避免回退后继续使用旧历史或上轮临时提示。
        restored = self._base_system_messages + self.session.get_full_history_messages()
        self.messages = clean_provider_context(restored)
        system_prompt = next((m.text_content for m in self.messages if m.role == "system"), self.system_prompt or "")
        decision = await self.hooks.emit(AgentStartHook(system_prompt=system_prompt))
        if decision is not None:
            if decision.block:
                return self._blocked(decision.reason)
            if decision.updated_system_prompt is not None:
                system_prompt = decision.updated_system_prompt
                if self.messages and self.messages[0].role == "system":
                    self.messages[0] = Message(role="system", content=system_prompt)
                elif system_prompt:
                    self.messages.insert(0, Message(role="system", content=system_prompt))
        return prompt, system_prompt

    async def prompt_stream(self, user_input: MessageContent) -> AsyncIterator[Event]:
        """驱动一次运行，按落盘、通知订阅者、交给调用方的顺序发布事件。"""
        if self.is_running:
            raise RuntimeError(
                "Agent is already running; wait for the current turn to complete or call abort() first."
            )
        self._current_signal = CancellationToken()
        try:
            await self.initialize()
            prepared = await self._prepare_run(user_input)
            if isinstance(prepared, AgentEnd):
                await self._notify(prepared)
                yield prepared
                return

            prompt, system_prompt = prepared
            loop_gen = run_agent_loop(
                llm=self.llm,
                messages=self.messages,
                tools=self.registry,
                context_manager=self._ctx,
                model=self.model,
                system=system_prompt,
                prompts=[prompt],
                signal=self._current_signal,
                get_steering_messages=self._get_steering_messages,
                get_follow_up_messages=self._get_follow_up_messages,
                before_model_call=self.hooks.emit,
                before_tool_call=self.hooks.emit,
                after_tool_call=self.hooks.emit,
                retry_policy=self.retry_policy,
                max_turns=self.max_turns,
            )

            async for event in loop_gen:
                await self._publish(event)
                yield event
        finally:
            self._current_signal = None

    async def run(self, user_input: MessageContent) -> str | None:
        """先让事件流的 finally 完成清理，再按终态返回或抛错。"""
        end = None
        async for event in self.prompt_stream(user_input):
            if isinstance(event, AgentEnd):
                end = event
        if end is None:
            return None
        if end.stop_reason == "cancelled":
            return "(cancelled)"
        if end.stop_reason == "blocked":
            return end.final_text or "(blocked)"
        if end.stop_reason == "error":
            raise RuntimeError(end.final_text or "Error during model stream")
        if end.stop_reason == "max_turns":
            raise RuntimeError(f"Agent reached its maximum of {self.max_turns} turns")
        return end.final_text

    async def invoke_skill(self, name: str, instructions: str = "") -> str | None:
        """将指定技能的正文和附言组合成一次用户请求。"""
        return await self.run(self.skill_manager.format_invocation(name, instructions))

    def reset(self) -> None:
        """清空会话和干预队列，刷新记忆快照并重建系统提示。"""
        self.message_queue.clear()
        self.session.reset()
        self.ecosystem.reload_snapshots()
        self.messages = self._init_messages(self.session, self._system_prompt)
        self._base_system_messages = [m for m in self.messages if m.role == "system"]
        self._ctx.reset()

    async def compact(self, instructions: str | None = None) -> None:
        """手动生成摘要并更新缓存，保留完整对话历史。"""
        await self._ctx.compact(self.messages, instructions=instructions)
        info = self._ctx.pending_compaction
        if info is not None:
            await self._publish(ContextCompacted.from_info(info))

    async def _publish(self, event: Event) -> None:
        """自动和手动压缩共享同一写入顺序，持久化失败时不广播成功事件。"""
        if isinstance(event, MessageEnd):
            await self._persist_message(event.message)
        elif isinstance(event, ContextCompacted):
            await asyncio.to_thread(self._ctx_bridge.write_compaction, self._ctx)
            self._ctx.pending_compaction = None
        await self._notify(event)

    async def _persist_message(self, message: Message) -> None:
        metadata = message.metadata or {}
        if message.role == "system":
            return
        # 取消的纯文本片段无需保存，含工具调用时仍要保留调用和结果配对。
        if (
            message.role == "assistant"
            and not metadata.get("tool_calls")
            and metadata.get("stop_reason") in ("cancelled", TurnOutcome.ABORTED.value)
        ):
            return
        entry = await asyncio.to_thread(self.session.add_message, message.role, message.content, **metadata)
        message.content = entry.content

    async def _notify(self, event: Event) -> None:
        """通知所有订阅者，单个订阅者失败时继续分发。"""
        for sub in list(self._subscribers):
            with contextlib.suppress(Exception):
                res = sub(event)
                if inspect.isawaitable(res):
                    await res
