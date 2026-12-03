"""跨平台工作区代码检索工具：grep。"""

from __future__ import annotations

import fnmatch
import re
from pathlib import Path

from core.tools import Tool, tool

from ._workspace import (
    is_ignored_path,
    is_probably_binary,
    read_text_safely,
    resolve_workspace_path,
    to_relative_posix,
)

MAX_GREP_MATCHES = 100
MAX_FILE_BYTES = 2 * 1024 * 1024  # 跳过超过 2MB 的超大单文件


def make_grep_tool(workspace: Path) -> Tool:
    """在工作区代码中执行正则或字面量检索。"""

    @tool(
        name="grep",
        is_parallel_safe=True,
        prompt_snippet="Search code across workspace files using regex or literal text",
        prompt_guidelines=["Use grep to locate symbol definitions and references quickly"],
    )
    def grep(
        pattern: str,
        path: str = ".",
        glob: str | None = None,
        ignore_case: bool = False,
        literal: bool = False,
        max_results: int = 50,
    ) -> str:
        """Search text or regex pattern across files in the workspace."""
        if not pattern:
            raise ValueError("pattern must not be empty")
        target = resolve_workspace_path(workspace, path)
        if not target.exists():
            raise FileNotFoundError(f"Path not found: {path}")

        flags = re.IGNORECASE if ignore_case else 0
        try:
            regex = re.compile(re.escape(pattern) if literal else pattern, flags)
        except re.error as exc:
            raise ValueError(f"Invalid regular expression '{pattern}': {exc}") from exc

        limit = max(1, min(max_results, MAX_GREP_MATCHES))
        files = [target] if target.is_file() else sorted(p for p in target.rglob("*") if p.is_file())

        hits: list[str] = []
        truncated = False
        for file_path in files:
            if file_path != target and is_ignored_path(workspace, file_path):
                continue
            rel = to_relative_posix(workspace, file_path)
            if glob and not (fnmatch.fnmatch(file_path.name, glob) or fnmatch.fnmatch(rel, glob)):
                continue
            try:
                if file_path.stat().st_size > MAX_FILE_BYTES:
                    continue
            except OSError:
                continue
            if is_probably_binary(file_path):
                continue

            try:
                text = read_text_safely(file_path)
            except OSError:
                continue
            for line_no, line in enumerate(text.splitlines(), start=1):
                if regex.search(line):
                    snippet = line.rstrip()
                    if len(snippet) > 300:
                        snippet = snippet[:300] + "..."
                    hits.append(f"{rel}:{line_no}: {snippet}")
                    if len(hits) >= limit:
                        truncated = True
                        break
            if truncated:
                break

        if not hits:
            return f"No matches for '{pattern}' in {to_relative_posix(workspace, target)}."
        result = "\n".join(hits)
        if truncated:
            result += f"\n... (truncated at {limit} matches)"
        return result

    return grep
