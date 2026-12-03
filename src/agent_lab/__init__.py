"""Agent Lab 编码助手产品层：组装大模型、通用 Agent 内核、代码操作工具与终端界面。"""

from __future__ import annotations

from .app import CodingAssistant, CodingAssistantConfig
from .approval import ApprovalPolicy, is_dangerous_command, make_approval_hook
from .cli import main
from .prompts import build_coding_system_prompt
from .tools import create_coding_tools
from .ui import TerminalRenderer

__all__ = [
    "ApprovalPolicy",
    "CodingAssistant",
    "CodingAssistantConfig",
    "TerminalRenderer",
    "build_coding_system_prompt",
    "create_coding_tools",
    "is_dangerous_command",
    "main",
    "make_approval_hook",
]
