"""注册工具，协调单次调用与批量调用的并发访问。"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

from core.scheduler.executor import execute
from core.scheduler.resources import Access, WorkspaceLockManager
from core.scheduler.rwlock import AsyncRWLock
from core.tools.core import _is_cancelled
from core.tools import Tool, ToolResult, tool

__all__ = ["Tool", "ToolRegistry", "ToolResult", "tool"]


class ToolRegistry:
    """同一注册表限制本地并发，共享工作区的注册表还会协调文件访问。"""

    def __init__(
        self, *, max_concurrency: int = 8, lock_manager: WorkspaceLockManager | None = None
    ):
        self.lock_manager = lock_manager or WorkspaceLockManager()
        self._lock = AsyncRWLock(max_concurrency)
        self._tools: dict[str, Tool] = {}
        self._unfinished_writes = self.lock_manager._unfinished_writes

    @property
    def max_concurrency(self) -> int:
        return self._lock.limit

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def unregister(self, name: str) -> None:
        self._tools.pop(name, None)

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def list(self) -> list[Tool]:
        """当前全部工具（发现顺序）。"""
        return list(self._tools.values())

    def get_schemas(self) -> list[dict[str, Any]]:
        """生成全部工具的 OpenAI tools 参数。"""
        return [t.to_openai_schema() for t in self._tools.values()]

    async def execute_tool(
        self,
        tool_call: Any = None,
        *,
        name: str | None = None,
        args: dict[str, Any] | str | None = None,
        signal: Any | None = None,
        on_update: Callable[[Any], None] | None = None,
        tool_call_id: str | None = None,
    ) -> ToolResult:
        """接受工具名与参数、调用元组、ToolCall 或协议字典，校验失败时返回错误结果。"""
        if _is_cancelled(signal):
            return ToolResult(ok=False, error="Tool call interrupted by user")

        prepared = self._prepare(tool_call, name, args, on_update, tool_call_id)
        if isinstance(prepared, ToolResult):
            return prepared
        target, final_args, on_update, tool_call_id = prepared
        final_args = dict(final_args)
        access = self._access(target, final_args)
        check = None if signal is None else lambda: _is_cancelled(signal)
        # 委派时独占父注册表，工作区锁留给子代理按实际工具获取。
        async with self._lock.hold(not target.delegates, check) as acquired:
            if not acquired:
                return ToolResult(ok=False, error="Tool call interrupted by user")
            if target.delegates:
                return await target.execute(final_args, signal, on_update, tool_call_id)
            async with self.lock_manager.hold(access, target.name, check) as lease:
                if isinstance(lease, str):
                    return ToolResult(ok=False, error=lease)
                # 排队期间符号链接等可能改变指向，取得锁后重新核对目标。
                if access.path is not None and self._access(target, final_args) != access:
                    return ToolResult(ok=False, error="File resource changed while waiting for lock")
                return await target.execute(
                    final_args, signal=signal, on_update=on_update, tool_call_id=tool_call_id,
                    file_locked=access.path is not None, on_detach=lease.detach,
                )

    @staticmethod
    def _access(target: Tool, args: dict[str, Any]) -> Access:
        if target.file_resource is not None:
            try:
                path = target.file_resource(args)
                if path is not None:
                    path = path.resolve()
                    # 硬链接允许多个路径指向同一文件，按单一路径加锁会漏掉冲突。
                    if not path.exists() or (path.is_file() and path.stat().st_nlink == 1):
                        return Access(target.is_parallel_safe, path)
            except Exception:
                # 路径无法解析时扩大锁范围，参数错误仍由工具校验并报告。
                pass
        return Access(target.is_parallel_safe)

    def _prepare(
        self, tool_call: Any, name: str | None = None,
        args: dict[str, Any] | str | None = None,
        on_update: Callable[[Any], None] | None = None,
        tool_call_id: str | None = None,
    ) -> tuple[Tool, dict[str, Any], Callable[[Any], None] | None, str | None] | ToolResult:
        target_name = name
        target_args = args

        if target_name is None:
            if isinstance(tool_call, tuple):
                if len(tool_call) >= 2:
                    target_name, target_args = str(tool_call[0]), tool_call[1]
                if len(tool_call) >= 3 and on_update is None and callable(tool_call[2]):
                    on_update = tool_call[2]  # pyright: ignore[reportAssignmentType]
                if len(tool_call) >= 4 and tool_call_id is None:
                    tool_call_id = str(tool_call[3])
            elif isinstance(tool_call, dict):
                if "function" in tool_call:
                    fn = tool_call.get("function") or {}
                    target_name = fn.get("name", "")
                    target_args = fn.get("arguments", "{}")
                else:
                    target_name = tool_call.get("name", "")
                    target_args = tool_call.get("args", {})
                if tool_call_id is None:
                    tool_call_id = tool_call.get("id")
            elif isinstance(tool_call, str):
                target_name = tool_call
            elif tool_call is not None:
                target_name = getattr(
                    tool_call, "name", ""
                )  # pyright: ignore[reportAttributeAccessIssue]
                target_args = getattr(
                    tool_call, "args", {}
                )  # pyright: ignore[reportAttributeAccessIssue]
                if tool_call_id is None:
                    tool_call_id = getattr(
                        tool_call, "id", None
                    )  # pyright: ignore[reportAttributeAccessIssue]

        final_args: dict[str, Any]
        if isinstance(target_args, str):
            try:
                parsed = json.loads(target_args) if target_args.strip() else {}
                if not isinstance(parsed, dict):
                    return ToolResult(
                        ok=False,
                        error=f"Invalid JSON arguments for tool '{target_name}': expected object dict",
                    )
                final_args = parsed
            except (json.JSONDecodeError, TypeError) as exc:
                return ToolResult(
                    ok=False,
                    error=f"Invalid JSON arguments for tool '{target_name}': {exc}",
                )
        elif isinstance(target_args, dict):
            final_args = target_args
        elif target_args is None:
            final_args = {}
        else:
            return ToolResult(
                ok=False,
                error=f"Invalid arguments for tool '{target_name}': expected dict, got {type(target_args).__name__}",
            )

        target = self._tools.get(target_name or "")
        if target is None:
            available = ", ".join(sorted(self._tools))
            return ToolResult(
                ok=False, error=f"Unknown tool '{target_name}'. Available: {available}"
            )
        return target, final_args, on_update, tool_call_id

    async def execute_batch(
        self,
        tool_calls: Sequence[Any],
        signal: Any | None = None,
        on_updates: Sequence[Callable[[Any], None] | None] | None = None,
        on_update_factory: (
            Callable[[int, Any], Callable[[Any], None] | None] | None
        ) = None,
        *,
        requires: Mapping[int, Iterable[int]] | None = None,
    ) -> list[ToolResult]:
        """按输入顺序返回结果。requires 用从零开始的下标指定必须成功的前置调用。"""
        tool_calls = tuple(tool_calls)

        def _get_update_cb(idx: int, tc: Any) -> Callable[[Any], None] | None:
            if isinstance(tc, tuple) and len(tc) >= 3 and callable(tc[2]):
                return tc[2]  # pyright: ignore[reportReturnType]
            if on_updates is not None and idx < len(on_updates):
                return on_updates[idx]
            if on_update_factory is not None:
                return on_update_factory(idx, tc)
            return None

        accesses = []
        for tc in tool_calls:
            prepared = self._prepare(tc)
            accesses.append(
                Access(False) if isinstance(prepared, ToolResult)
                else self._access(prepared[0], prepared[1])
            )

        async def run(i: int) -> ToolResult:
            tc = tool_calls[i]
            return await self.execute_tool(
                tc, signal=signal, on_update=_get_update_cb(i, tc)
            )

        return await execute(accesses, run, self._lock.limit, requires)
