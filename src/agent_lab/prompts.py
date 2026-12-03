"""编码助手产品层 System Prompt 组装器。"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from core.tools import Tool
from core.tools.prompt import (
    format_cwd_section,
    format_rules_section,
    format_tools_section,
)

MAX_PROJECT_GUIDE_CHARS = 8_000

BASE_CODING_PROMPT = (
    "You are Agent Lab, an expert software engineering assistant operating inside the user's workspace.\n"
    "Understand the codebase before making changes, prefer minimal and surgical edits, "
    "and verify your changes by running relevant tests or commands when appropriate."
)


def _load_project_guide(workspace: Path) -> str | None:
    """若工作区存在 AGENTS.md，则读取作为项目级开发约定注入上下文。"""
    guide_path = workspace / "AGENTS.md"
    if not guide_path.is_file():
        return None
    try:
        content = guide_path.read_text(encoding="utf-8-sig", errors="replace").strip()
    except OSError:
        return None
    if not content:
        return None
    if len(content) > MAX_PROJECT_GUIDE_CHARS:
        content = content[:MAX_PROJECT_GUIDE_CHARS] + "\n... (AGENTS.md truncated)"
    return f"<project_guidelines source=\"AGENTS.md\">\n{content}\n</project_guidelines>"


def build_coding_system_prompt(
    workspace: Path | str,
    tools: Sequence[Tool],
    *,
    extra_instructions: str | None = None,
    extra_guidelines: Sequence[str] | None = None,
) -> str:
    """组装编码助手完整 System Prompt（角色 + 工作区路径 + 工具清单 + 规则 + 项目指南）。"""
    root = Path(workspace).resolve()
    sections: list[str] = [
        BASE_CODING_PROMPT,
        format_cwd_section(root),
        format_tools_section(tools),
        format_rules_section(tools, prompt_guidelines=extra_guidelines),
    ]
    project_guide = _load_project_guide(root)
    if project_guide:
        sections.append(project_guide)
    if extra_instructions and extra_instructions.strip():
        sections.append(extra_instructions.strip())
    return "\n\n".join(sections)


__all__ = ["BASE_CODING_PROMPT", "build_coding_system_prompt"]
