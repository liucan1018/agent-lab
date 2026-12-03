"""编码助手内置代码操作工具集工厂。"""

from __future__ import annotations

from pathlib import Path

from core.tools import Tool

from .filesystem import (
    make_edit_file_tool,
    make_find_tool,
    make_ls_tool,
    make_read_file_tool,
    make_write_file_tool,
)
from .search import make_grep_tool
from .shell import make_bash_tool


def create_coding_tools(
    workspace: Path | str,
    *,
    enable_shell: bool = True,
) -> list[Tool]:
    """为指定工作区组装全套代码理解、读写与命令执行工具。"""
    root = Path(workspace).resolve()
    tools: list[Tool] = [
        make_ls_tool(root),
        make_find_tool(root),
        make_grep_tool(root),
        make_read_file_tool(root),
        make_edit_file_tool(root),
        make_write_file_tool(root),
    ]
    if enable_shell:
        tools.append(make_bash_tool(root))
    return tools


__all__ = [
    "create_coding_tools",
    "make_bash_tool",
    "make_edit_file_tool",
    "make_find_tool",
    "make_grep_tool",
    "make_ls_tool",
    "make_read_file_tool",
    "make_write_file_tool",
]
