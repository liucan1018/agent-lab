"""extension 机制 —— 外部扩展加载（事件订阅 + 工具注册 + 命令）。

ExtensionAPI 是传给 extension 的能力面（on / tool / command 三件套）；
ExtensionManager 是 Repository（发现 / 加载 / 命令调度），对标 SkillManager /
SubagentManager。加载协议：扩展文件定义 `def extension(api)`（或 default /
第一个形参名含 api 的函数），由 importlib 动态加载。
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import importlib.util
import inspect
import logging
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, overload

from core.events import Event, ToolsChanged
from core.tools import Tool
from core.tools import tool as _tool

if TYPE_CHECKING:
    from core.agent import Agent

logger = logging.getLogger(__name__)
CommandHandler = Callable[..., Any]


class ExtensionAPI:
    """暴露给 extension 的能力面：事件订阅 + 工具注册 + 命令。"""

    def __init__(self, agent: Agent) -> None:
        self.agent = agent
        self._commands: dict[str, CommandHandler] = {}
        self._descriptions: dict[str, str] = {}
        self._unsubscribers: list[Callable[[], None]] = []
        self._hook_registrations: list[tuple[type, Callable[..., Any]]] = []
        self._registered_tools: list[str] = []
        self._disposers: list[Callable[[], Any]] = []
        self._pending_events: list[Event] = []

    # ── 事件订阅 / Hook 拦截注册（支持 @api.on 作装饰器）────────

    @overload
    def on(
        self, target: type, handler: None = None
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]: ...

    @overload
    def on(self, target: type, handler: Callable[..., Any]) -> None: ...

    def on(self, target: type, handler: Callable[..., Any] | None = None) -> Any:
        """注册只读事件订阅（Event 监听）或双向 Hook 拦截点回调（Hook 拦截干预）。

        handler 签名统一为 (payload, api)。
        - 若 target 是 Event 子类：注册至 agent.subscribe() 作为只读通知，忽略返回值；
        - 否则：注册至 agent.hooks.register()，可返回 HookResult 进行干预。
        """

        def _register(h: Callable[..., Any]) -> Callable[..., Any]:
            if isinstance(target, type) and issubclass(target, Event):

                def event_listener(event: Event) -> Any:
                    if isinstance(event, target):
                        return h(event, self)

                unsub = self.agent.subscribe(event_listener)
                self._unsubscribers.append(unsub)
            else:
                if inspect.iscoroutinefunction(h):

                    async def wrapped_async(hook_payload: Any) -> Any:
                        return await h(hook_payload, self)

                    self.agent.hooks.register(target, wrapped_async)
                    self._hook_registrations.append((target, wrapped_async))
                else:

                    def wrapped_sync(hook_payload: Any) -> Any:
                        return h(hook_payload, self)

                    self.agent.hooks.register(target, wrapped_sync)
                    self._hook_registrations.append((target, wrapped_sync))
            return h

        if handler is not None:
            _register(handler)
            return None
        return _register

    # ── 工具注册（复用 @tool）────────────────────────────────────────

    def register_tool(self, tool: Tool) -> None:
        """注册工具 → agent.registry，并入队 ToolsChanged 事件通知。"""
        self.agent.registry.register(tool)
        if tool.name not in self._registered_tools:
            self._registered_tools.append(tool.name)
        self._pending_events.append(ToolsChanged(action="registered", name=tool.name))

    def unregister_tool(self, name: str) -> None:
        """注销工具 → agent.registry，并入队 ToolsChanged 事件通知。"""
        self.agent.registry.unregister(name)
        if name in self._registered_tools:
            self._registered_tools.remove(name)
        self._pending_events.append(ToolsChanged(action="unregistered", name=name))

    def on_dispose(self, callback: Callable[[], Any]) -> None:
        """注册扩展卸载/关闭时的清理回调（支持同步或异步函数）。"""
        self._disposers.append(callback)

    async def flush_events(self) -> None:
        """将扩展注册阶段产生的 ToolsChanged 等事件异步分发给 Agent 订阅者。"""
        pending = list(self._pending_events)
        self._pending_events.clear()
        for ev in pending:
            await self.agent._notify(ev)

    def tool(self, **kwargs: Any):
        """@api.tool(description=...) 装饰器：@tool 包装 + register_tool。"""

        def decorator(func) -> Tool:
            t = _tool(**kwargs)(func)
            self.register_tool(t)
            return t

        return decorator

    # ── 命令（注册 + 存表，调度在 ExtensionManager）────────────────────

    def register_command(
        self, name: str, handler: CommandHandler, description: str = ""
    ) -> None:
        """注册命令（name 不含 /）。"""
        self._commands[name] = handler
        self._descriptions[name] = description

    def command(self, name: str, description: str = ""):
        """@api.command("now") 装饰器。"""

        def decorator(func: CommandHandler) -> CommandHandler:
            self.register_command(name, func, description)
            return func

        return decorator

    def get_commands(self) -> dict[str, CommandHandler]:
        """已注册命令的拷贝（name → handler）。"""
        return self._commands.copy()


class ExtensionManager:
    """扩展管理器（Repository）：发现 / 加载 / 命令调度。"""

    def __init__(
        self, agent: Agent, extension_dirs: Sequence[str | Path] | None = None
    ):
        """仅加载调用方显式指定的可信扩展目录。"""
        self.agent = agent
        self.api = ExtensionAPI(agent)
        self.extensions: dict[str, Any] = {}
        self._dirs = [Path(directory) for directory in extension_dirs or ()]

    def discover(self, directory: Path | str) -> list[Path]:
        """扫目录下 **/*.py（递归），跳过 _ 开头私有文件；目录不存在 → []。"""
        directory = Path(directory)
        if not directory.exists():
            return []
        return [p for p in directory.glob("**/*.py") if not p.name.startswith("_")]

    async def load_extension(self, path: Path | str) -> None:
        """importlib 动态加载 .py；找 extension → default → 第一个形参名含 api 的函数；
        找不到 → ValueError；找到则 extension_func(self.api) 执行并登记。支持 async/sync 扩展。"""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Extension not found: {path}")
        resolved = path.resolve()
        module_name = f"agent_lab_ext_{path.stem}_{hashlib.sha1(str(resolved).encode('utf-8')).hexdigest()[:8]}"
        spec = importlib.util.spec_from_file_location(module_name, resolved)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load extension: {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        extension_func = None
        if hasattr(module, "extension"):
            extension_func = module.extension
        elif hasattr(module, "default"):
            extension_func = module.default
        else:
            for _name, obj in inspect.getmembers(module, inspect.isfunction):
                sig = inspect.signature(obj)
                params = list(sig.parameters.values())
                if params and "api" in params[0].name.lower():
                    extension_func = obj
                    break
        if extension_func is None:
            raise ValueError(
                f"Extension {path} must define an 'extension' function that takes ExtensionAPI"
            )
        if inspect.iscoroutinefunction(extension_func):
            await extension_func(self.api)
        else:
            extension_func(self.api)
        key = path.name if path.name not in self.extensions else str(resolved)
        self.extensions[key] = module
        await self.api.flush_events()

    async def aclose(self) -> None:
        """卸载已加载扩展：逆序执行清理回调与模块 teardown，并回收事件订阅、Hook 与注册工具。"""
        for disposer in reversed(self.api._disposers):
            try:
                res = disposer()
                if inspect.isawaitable(res):
                    await res
            except Exception as exc:
                logger.warning("Extension dispose callback failed: %s", exc, exc_info=True)
        self.api._disposers.clear()

        for module in reversed(list(self.extensions.values())):
            teardown = getattr(module, "teardown", None) or getattr(module, "cleanup", None)
            if callable(teardown):
                try:
                    sig = inspect.signature(teardown)
                    res = teardown(self.api) if len(sig.parameters) > 0 else teardown()
                    if inspect.isawaitable(res):
                        await res
                except Exception as exc:
                    logger.warning("Extension teardown failed: %s", exc, exc_info=True)

        for unsub in self.api._unsubscribers:
            with contextlib.suppress(Exception):
                unsub()
        self.api._unsubscribers.clear()

        for hook_cls, cb in self.api._hook_registrations:
            with contextlib.suppress(Exception):
                self.agent.hooks.unregister(hook_cls, cb)
        self.api._hook_registrations.clear()

        for tool_name in list(self.api._registered_tools):
            self.api.unregister_tool(tool_name)
        await self.api.flush_events()

        self.api._commands.clear()
        self.api._descriptions.clear()
        self.extensions.clear()

    async def load(self) -> None:
        """遍历 self._dirs 逐个 load_extension；单个失败仅记录告警不抛（隔离坏扩展）。"""
        for directory in self._dirs:
            for path in self.discover(directory):
                try:
                    await self.load_extension(path)
                except Exception as exc:
                    logger.warning("Failed to load extension %s: %s", path, exc, exc_info=True)

    def handle_command(self, command: str, args: str | None = None) -> Any:
        """查表调用同步命令（未知命令 ValueError；0 参直接调，>0 参传 args）。"""
        commands = self.api.get_commands()
        if command not in commands:
            raise ValueError(f"Unknown command: /{command}")
        handler = commands[command]
        if len(inspect.signature(handler).parameters) > 0:
            return handler(args)
        return handler()

    async def ahandle_command(self, command: str, args: str | None = None) -> Any:
        """查表调用命令，同时支持同步与异步命令处理函数。"""
        result = self.handle_command(command, args)
        if inspect.isawaitable(result):
            return await result
        return result


__all__ = ["CommandHandler", "ExtensionAPI", "ExtensionManager"]
