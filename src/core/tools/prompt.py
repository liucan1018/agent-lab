"""生成系统提示中的工具清单、使用规则和工作区路径。"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from core.tools.core import Tool


def format_tools_section(tools: Sequence[Tool]) -> str:
    """仅列出提供简短说明的工具。"""
    visible_tools = [t for t in tools if t.prompt_snippet]
    if visible_tools:
        tools_text = "\n".join(f"- {t.name}: {t.prompt_snippet}" for t in visible_tools)
    else:
        tools_text = "(none)"

    footer = "In addition to the tools above, you may have access to other custom tools depending on the project."
    return f"<tools>\n{tools_text}\n\n{footer}\n</tools>"


def format_rules_section(
    tools: Sequence[Tool],
    prompt_guidelines: Sequence[str] | None = None,
) -> str:
    """按首次出现的顺序合并工具规则、外部规则和通用规则。"""
    rules: list[str] = []
    seen: set[str] = set()

    def add_rule(rule: str) -> None:
        normalized = rule.strip()
        if not normalized or normalized in seen:
            return
        seen.add(normalized)
        rules.append(f"- {normalized}")

    tool_names = {t.name for t in tools}
    has_bash = "bash" in tool_names or "powershell" in tool_names
    has_grep = "grep" in tool_names
    has_find = "find" in tool_names
    has_ls = "ls" in tool_names

    # 没有专用检索工具时才建议使用命令行，避免与已有工具的规则冲突。
    if has_bash and not (has_grep or has_find or has_ls):
        add_rule("Use bash for file operations like ls, rg, find")

    for t in tools:
        for guideline in t.prompt_guidelines:
            add_rule(guideline)

    if prompt_guidelines:
        for guideline in prompt_guidelines:
            add_rule(guideline)

    add_rule("Be concise in your responses")
    add_rule("Show file paths clearly when working with files")

    return "<rules>\n" + "\n".join(rules) + "\n</rules>"


def format_cwd_section(workspace: Path | str) -> str:
    """将工作区绝对路径统一为正斜杠格式。"""
    normalized_path = str(Path(workspace).resolve()).replace("\\", "/")
    return f"<cwd>\n{normalized_path}\n</cwd>"
