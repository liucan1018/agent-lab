from __future__ import annotations

import asyncio
import contextlib
import copy
import inspect
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass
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
    HookResult,
    UserInputHook,
)
from core.loop import DEFAULT_MAX_TURNS, CancellationToken, run_agent_loop
from core.memory import MemoryStore
from core.message_queue import MessageQueue, QueuedMessage
from core.plugins import PluginManager
from core.registry import ToolRegistry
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
    """结构化 Agent 运行时配置，用于收敛构造参数并在上层装配时复用。"""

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


class Agent:
    """单层 Agent：持有 llm / 工具注册表 / 消息，内联 ReAct 异步循环。"""

    # ── 构造与装配 ──────────────────────────────────────────

    def __init__(
        self,
        *,
        llm: LLM,
        tools: list[Tool],
        session: Session,
        config: AgentConfig | None = None,
        system_prompt: Any = _UNSET,
        context_budget: Any = _UNSET,
        keep_recent_tokens: Any = _UNSET,
        context_manager_factory: Any = _UNSET,
        skill_dirs: Any = _UNSET,
        model: Any = _UNSET,
        subagent_dirs: Any = _UNSET,
        extension_dirs: Any = _UNSET,
        plugin_dirs: Any = _UNSET,
        memory_dir: Any = _UNSET,
        task_store: Any = _UNSET,
        steering_mode: Any = _UNSET,
        followup_mode: Any = _UNSET,
        hooks: Any = _UNSET,
        retry_policy: Any = _UNSET,
        max_turns: Any = _UNSET,
        ecosystem: Any = _UNSET,
    ):
        base = config or AgentConfig()
        resolved = AgentConfig(
            system_prompt=base.system_prompt if system_prompt is _UNSET else system_prompt,
            model=base.model if model is _UNSET else model,
            context_budget=base.context_budget if context_budget is _UNSET else context_budget,
            keep_recent_tokens=base.keep_recent_tokens if keep_recent_tokens is _UNSET else keep_recent_tokens,
            context_manager_factory=(
                base.context_manager_factory
                if context_manager_factory is _UNSET
                else context_manager_factory
            ),
            skill_dirs=base.skill_dirs if skill_dirs is _UNSET else skill_dirs,
            subagent_dirs=base.subagent_dirs if subagent_dirs is _UNSET else subagent_dirs,
            extension_dirs=base.extension_dirs if extension_dirs is _UNSET else extension_dirs,
            plugin_dirs=base.plugin_dirs if plugin_dirs is _UNSET else plugin_dirs,
            memory_dir=base.memory_dir if memory_dir is _UNSET else memory_dir,
            task_store=base.task_store if task_store is _UNSET else task_store,
            steering_mode=base.steering_mode if steering_mode is _UNSET else steering_mode,
            followup_mode=base.followup_mode if followup_mode is _UNSET else followup_mode,
            hooks=base.hooks if hooks is _UNSET else hooks,
            retry_policy=base.retry_policy if retry_policy is _UNSET else retry_policy,
            max_turns=base.max_turns if max_turns is _UNSET else max_turns,
            ecosystem=base.ecosystem if ecosystem is _UNSET else ecosystem,
        )

        self.config = resolved
        self.llm = llm
        self.model = resolved.model  # 缺省 inherit：None 时 llm.chat 用 LLM 自身配置
        self.session = session
        self._system_prompt = resolved.system_prompt  # 保存，reset 重拼用
        self._aborted = False  # 中止状态标记
        self._running = False  # 运行中防重入标记
        self._current_signal: CancellationToken | None = None
        self._subscribers: list[Callable[[Event], Any]] = []
        self.hooks = HookRegistry()
        self.registry = ToolRegistry()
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
        self.retry_policy = resolved.retry_policy or AutoRetryPolicy()  # 大模型自动重试策略
        self.max_turns = resolved.max_turns
        self.message_queue = MessageQueue(
            steering_mode=resolved.steering_mode, followup_mode=resolved.followup_mode
        )  # 动态干预消息队列 (Pi-style steer & followup)
        self.background_runner = BackgroundRunner(
            self.message_queue
        )  # 后台异步执行器与孤儿进程防御调度引擎
        self._cancel_tasks: set[asyncio.Task[None]] = set()

        self._register_tools(tools)  # ① 用户工具 + 生态内置工具与守卫
        self.extension_manager = ExtensionManager(
            self, resolved.extension_dirs
        )  # extension 装配
        self._extensions_loaded = False
        self.messages = self._init_messages(
            session, resolved.system_prompt
        )  # ② 拼 system + 恢复
        self._base_system_messages = [m for m in self.messages if m.role == "system"]
        self._init_context(
            session,
            resolved.context_budget,
            resolved.keep_recent_tokens,
            resolved.context_manager_factory,
        )  # ③ context 装配
        self._register_hooks(resolved.hooks)  # ④ hooks 批量注册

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
        """注册用户工具并挂载生态内置工具与守卫（撞名 ValueError）。"""
        for t in tools:
            self.registry.register(t)
        self.ecosystem.attach_to(self)

    def _init_messages(
        self, session: Session, system_prompt: str | None
    ) -> list[Message]:
        """拼 system（Agent 配置 + 生态片段）+ 恢复 session 纯对话，合成初始 messages。"""
        parts = [
            p
            for p in (system_prompt or "", *self.ecosystem.system_prompt_sections())
            if p
        ]
        messages = session.get_full_history_messages()  # 纯对话（不含 system）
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
        """装配 context 管理（默认启用）：context_budget None → 用 ContextManager 默认 budget。"""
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
        """构造时批量注册 hooks / 决策回调（对称 _register_tools）。"""
        for target, callback in hooks or []:
            self.hooks.register(target, callback)

    # ── 公共 API ────────────────────────────────────────────

    @property
    def context_manager(self) -> ContextManager:
        """底层上下文管理器。"""
        return self._ctx

    @property
    def skills(self) -> list[Skill]:
        """动态获取当前注册的全部技能列表。"""
        return self.skill_manager.list()

    @property
    def system_prompt(self) -> str | None:
        """Agent 配置的初始系统提示词。"""
        return self._system_prompt

    @property
    def is_running(self) -> bool:
        """当前是否正在执行 prompt_stream 轮次。"""
        return self._running

    def abort(self) -> None:
        """中止当前运行中的任务（取消流式输出，丢弃未完成半截文本并清空干预队列）。"""
        self._aborted = True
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
        """注入即时转向指令（在下一个安全点打断/干预模型执行路线）。"""
        self.message_queue.add_steering(message)

    def follow_up(self, message: MessageContent) -> None:
        """追加排队追问指令（在当前任务彻底完成后自动开启下一段任务）。"""
        self.message_queue.add_followup(message)

    def clear_queue(self) -> list[QueuedMessage]:
        """清空当前排队的干预消息（包含 Steering 与 Follow-up），并返回被清除的消息列表。"""
        return self.message_queue.clear()

    def _get_steering_messages(self) -> Sequence[MessageContent]:
        """为底层循环提取当前排队的 steer 消息。"""
        if self.message_queue.has_steering():
            return [m.content for m in self.message_queue.get_steering_messages()]
        return []

    def _get_follow_up_messages(self) -> Sequence[MessageContent]:
        """为底层循环提取当前排队的 follow-up 消息。"""
        if self.message_queue.has_followup():
            return [m.content for m in self.message_queue.get_followup_messages()]
        return []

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

    async def prompt_stream(self, user_input: MessageContent) -> AsyncIterator[Event]:
        """原生事件流一等公民接口：调用 run_agent_loop 执行 ReAct 循环，逐一产生生命周期事件，并更新 session 与 messages。"""
        if self._running:
            raise RuntimeError(
                "Agent is already running; wait for the current turn to complete or call abort() first."
            )
        self._running = True
        self._aborted = False
        self._current_signal = CancellationToken()

        try:
            await self.initialize()

            # ── Hook 1: UserInputHook 拦截与改写（在进入 Session 和消息历史之前触发）
            prompt = Message(role="user", content=user_input)
            user_input_decision = await self.hooks.emit(
                UserInputHook(input_content=copy.deepcopy(prompt.content))
            )
            if isinstance(user_input_decision, HookResult):
                if user_input_decision.block:
                    reason = (
                        f": {user_input_decision.reason}"
                        if user_input_decision.reason
                        else ""
                    )
                    end_ev = AgentEnd(
                        messages=list(self.messages),
                        final_text=f"(blocked{reason})",
                        iterations=0,
                        stop_reason="blocked",
                    )
                    await self._notify(end_ev)
                    yield end_ev
                    return
                if user_input_decision.updated_input is not None:
                    prompt.content = copy.deepcopy(user_input_decision.updated_input)

            # 同步到 session 当前指针：rewind 后同 Agent 续跑时，内存 transcript 以文件为准。
            # 始终基于初始 _base_system_messages 重建，避免单次 AgentStartHook 改写永久污染后续轮次。
            system = list(self._base_system_messages)
            restored = system + self.session.get_full_history_messages()
            # 对齐 Tau: 执行对话历史自愈与清洗，剔除无效断头，保证送入模型的转录本闭合
            self.messages = clean_provider_context(restored)

            # 准备 system_prompt
            system_prompt = self.system_prompt or ""
            system_msgs = [m for m in self.messages if m.role == "system"]
            if system_msgs:
                system_prompt = system_msgs[0].text_content

            # ── Hook 2: AgentStartHook 拦截启动或动态重写 system_prompt
            start_decision = await self.hooks.emit(
                AgentStartHook(system_prompt=system_prompt)
            )
            if isinstance(start_decision, HookResult):
                if start_decision.block:
                    reason = f": {start_decision.reason}" if start_decision.reason else ""
                    end_ev = AgentEnd(
                        messages=list(self.messages),
                        final_text=f"(blocked{reason})",
                        iterations=0,
                        stop_reason="blocked",
                    )
                    await self._notify(end_ev)
                    yield end_ev
                    return
                if start_decision.updated_system_prompt is not None:
                    system_prompt = start_decision.updated_system_prompt
                    if self.messages and self.messages[0].role == "system":
                        self.messages[0] = Message(role="system", content=system_prompt)
                    elif system_prompt:
                        self.messages.insert(
                            0, Message(role="system", content=system_prompt)
                        )

            # 委托核心 ReAct 纯函数微内核驱动事件流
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
                # 同步 Session 状态与压缩写回
                if isinstance(event, MessageEnd):
                    msg = event.message
                    is_cancelled_partial_text = (
                        msg.role == "assistant"
                        and not (msg.metadata and msg.metadata.get("tool_calls"))
                        and bool(
                            msg.metadata
                            and msg.metadata.get("stop_reason") in (
                                "cancelled", TurnOutcome.ABORTED.value,
                            )
                        )
                    )
                    if msg.role != "system" and not is_cancelled_partial_text:
                        entry = await asyncio.to_thread(
                            self.session.add_message,
                            msg.role,
                            msg.content,
                            **(msg.metadata or {}),
                        )
                        msg.content = entry.content
                elif isinstance(event, ContextCompacted):
                    await asyncio.to_thread(self._ctx_bridge.write_compaction, self._ctx)
                    self._ctx.pending_compaction = None

                # 分发到订阅者
                await self._notify(event)

                yield event
        finally:
            self._running = False
            self._current_signal = None

    async def run(self, user_input: MessageContent) -> str | None:
        """追加 user 消息 → 内部消费 prompt_stream 事件流 → 返回最终文本。"""
        final_text = None
        async for event in self.prompt_stream(user_input):
            if isinstance(event, AgentEnd):
                if event.stop_reason == "cancelled":
                    return "(cancelled)"
                if event.stop_reason == "blocked":
                    return event.final_text or "(blocked)"
                if event.stop_reason == "error":
                    raise RuntimeError(event.final_text or "Error during model stream")
                if event.stop_reason == "max_turns":
                    raise RuntimeError(f"Agent reached its maximum of {self.max_turns} turns")
                final_text = event.final_text
        return final_text

    async def invoke_skill(self, name: str, instructions: str = "") -> str | None:
        """显式调用：skill_manager.format_invocation 包装（未知名 ValueError）→
        self.run(包装文本) 跑一轮。"""
        return await self.run(self.skill_manager.format_invocation(name, instructions))

    def reset(self) -> None:
        """清空对话（保留 system）。session 树清空 + 重载 memory 快照并重拼 system，清空干预队列。"""
        self._aborted = False
        self.message_queue.clear()
        self.session.reset()
        self.ecosystem.reload_snapshots()
        self.messages = self._init_messages(self.session, self._system_prompt)
        self._base_system_messages = [m for m in self.messages if m.role == "system"]
        self._ctx.reset()

    async def compact(self, instructions: str | None = None) -> None:
        """手动触发压缩：无条件执行一次 compact 结构化摘要（写缓存 + 事件），不动 messages。"""
        await self._ctx.compact(self.messages, instructions=instructions)
        await self._handle_compaction()

    # ── 内部实现 ─────────────────────────────────────────────

    async def _notify(self, event: Event) -> None:
        """将生命周期事件安全广播给所有旁路订阅者（对标 Tau AgentHarness._notify）。"""
        for sub in list(self._subscribers):
            with contextlib.suppress(Exception):
                res = sub(event)
                if inspect.isawaitable(res):
                    await res

    async def _handle_compaction(self) -> None:
        """prepare/force_compact 触发压缩后：写回 session（桥）+ 事件。"""
        await asyncio.to_thread(self._ctx_bridge.write_compaction, self._ctx)
        info = self._ctx.pending_compaction
        self._ctx.pending_compaction = None
        if info is not None:
            ev = ContextCompacted(
                tokens_before=info.tokens_before,
                tokens_after=info.tokens_after,
                summarized_count=info.summarized_count,
            )
            await self._notify(ev)
