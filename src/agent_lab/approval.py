"""根据审批策略在写文件和执行命令前请求确认。"""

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
    """检查命令是否匹配已知的高风险模式。"""
    return any(pattern.search(command) for pattern in _DANGEROUS_COMMAND_PATTERNS)


def make_approval_hook(
    policy: ApprovalPolicy = "safe",
    confirm_fn: ConfirmFn | None = None,
) -> Callable[[ToolCallHook], Any]:
    """按策略决定是否请求确认。需要确认却未提供回调时，拒绝执行。

    auto 直接放行，safe 仅确认匹配高风险模式的命令，ask 确认所有文件写入、编辑和命令执行。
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
        if isinstance(decision, HookResult):
            return decision
        if isinstance(decision, tuple) and len(decision) == 2:
            allowed, custom_reason = decision
            if bool(allowed):
                return None
            return HookResult(block=True, reason=str(custom_reason or "Rejected by user"))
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
