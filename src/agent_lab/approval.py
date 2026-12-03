"""编码助手安全审批 Hook：对高危命令或写操作执行前置确认门禁。"""

from __future__ import annotations

import inspect
import re
from collections.abc import Callable
from typing import Any, Literal

from core.hooks import HookResult, ToolCallHook

ApprovalPolicy = Literal["auto", "safe", "ask"]
ConfirmFn = Callable[[ToolCallHook], Any]

MUTATING_TOOLS: frozenset[str] = frozenset({"write_file", "edit_file", "bash"})

_DANGEROUS_COMMAND_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\brm\s+-[a-z]*[rf]", re.IGNORECASE),
    re.compile(r"\brmdir\s+/s\b", re.IGNORECASE),
    re.compile(r"\bdel\s+/[sqf]", re.IGNORECASE),
    re.compile(r"\bRemove-Item\b.*-Recurse", re.IGNORECASE),
    re.compile(r"\bgit\s+(reset\s+--hard|clean\s+-[a-z]*f|push\s+.*(--force|-f)\b)", re.IGNORECASE),
    re.compile(r"\b(format|mkfs|dd|shutdown|reboot)\b", re.IGNORECASE),
    re.compile(r"\bcurl\b.*\|\s*(sh|bash|pwsh|powershell)\b", re.IGNORECASE),
)


def is_dangerous_command(command: str) -> bool:
    """判断 shell 命令是否命中高危破坏性模式。"""
    return any(pattern.search(command) for pattern in _DANGEROUS_COMMAND_PATTERNS)


def make_approval_hook(
    policy: ApprovalPolicy = "safe",
    confirm_fn: ConfirmFn | None = None,
) -> Callable[[ToolCallHook], Any]:
    """构建挂接在 `ToolCallHook` 上的审批回调函数。

    - `auto`：全部自动放行；
    - `safe`：仅对高危破坏性 shell 命令请求确认（无确认回调时直接拦截）；
    - `ask`：对所有写文件/编辑/命令执行请求确认（无确认回调时直接拦截）。
    """

    async def approval_hook(hook: ToolCallHook) -> HookResult | None:
        if policy == "auto":
            return None

        needs_approval = False
        reason_hint = ""
        if policy == "ask" and hook.tool_name in MUTATING_TOOLS:
            needs_approval = True
            reason_hint = f"Approval required for mutating tool '{hook.tool_name}'"
        elif policy == "safe" and hook.tool_name == "bash":
            cmd = str(hook.args.get("command", ""))
            if is_dangerous_command(cmd):
                needs_approval = True
                reason_hint = f"Dangerous command blocked without approval: {cmd}"

        if not needs_approval:
            return None

        if confirm_fn is None:
            return HookResult(block=True, reason=reason_hint)

        decision = confirm_fn(hook)
        if inspect.isawaitable(decision):
            decision = await decision
        if bool(decision):
            return None
        return HookResult(block=True, reason="Rejected by user")

    return approval_hook


__all__ = [
    "ApprovalPolicy",
    "ConfirmFn",
    "MUTATING_TOOLS",
    "is_dangerous_command",
    "make_approval_hook",
]
