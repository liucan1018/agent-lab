"""工作区文件系统工具：ls、find、read_file、write_file、edit_file。"""

from __future__ import annotations

import difflib
from pathlib import Path

from core.tools import Tool, tool

from ._workspace import (
    DEFAULT_IGNORED_DIRS,
    is_ignored_path,
    is_probably_binary,
    read_text_safely,
    resolve_workspace_path,
    to_relative_posix,
)

MAX_READ_LINES = 400
MAX_LIST_ENTRIES = 200
MAX_FIND_RESULTS = 200
MAX_DIFF_LINES = 120


def _unified_diff(before: str, after: str, rel_path: str) -> str:
    diff_lines = list(
        difflib.unified_diff(
            before.splitlines(),
            after.splitlines(),
            fromfile=f"a/{rel_path}",
            tofile=f"b/{rel_path}",
            lineterm="",
            n=2,
        )
    )
    if not diff_lines:
        return "(no changes)"
    if len(diff_lines) > MAX_DIFF_LINES:
        omitted = len(diff_lines) - MAX_DIFF_LINES
        diff_lines = diff_lines[:MAX_DIFF_LINES] + [f"... ({omitted} more diff lines omitted)"]
    return "\n".join(diff_lines)


def make_ls_tool(workspace: Path) -> Tool:
    """列出工作区目录内容。"""

    @tool(
        name="ls",
        is_parallel_safe=True,
        prompt_snippet="List files and directories inside the workspace",
        prompt_guidelines=["Use ls or find to inspect project structure before editing files"],
    )
    def ls(path: str = ".", show_hidden: bool = False) -> str:
        """List files and subdirectories in a workspace directory."""
        target = resolve_workspace_path(workspace, path)
        if not target.exists():
            raise FileNotFoundError(f"Directory not found: {path}")
        if not target.is_dir():
            raise NotADirectoryError(f"Not a directory: {path}")

        entries: list[str] = []
        for child in sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
            if not show_hidden and child.name.startswith("."):
                continue
            if child.is_dir() and child.name in DEFAULT_IGNORED_DIRS and not show_hidden:
                continue
            suffix = "/" if child.is_dir() else f" ({child.stat().st_size} bytes)"
            entries.append(f"{child.name}{suffix}")
            if len(entries) >= MAX_LIST_ENTRIES:
                entries.append(f"... (truncated at {MAX_LIST_ENTRIES} entries)")
                break

        header = f"Directory: {to_relative_posix(workspace, target)}"
        if not entries:
            return f"{header}\n(empty)"
        return f"{header}\n" + "\n".join(entries)

    return ls


def make_find_tool(workspace: Path) -> Tool:
    """按 glob 模式查找工作区文件。"""

    @tool(
        name="find",
        is_parallel_safe=True,
        prompt_snippet="Find files by glob pattern in the workspace",
    )
    def find(pattern: str = "*", path: str = ".", max_results: int = 100) -> str:
        """Find files matching a glob pattern (e.g. '*.py', '**/*.md') under a directory."""
        target = resolve_workspace_path(workspace, path)
        if not target.exists():
            raise FileNotFoundError(f"Directory not found: {path}")
        if not target.is_dir():
            raise NotADirectoryError(f"Not a directory: {path}")

        limit = max(1, min(max_results, MAX_FIND_RESULTS))
        glob_pattern = pattern if ("/" in pattern or "**" in pattern) else f"**/{pattern}"
        matches: list[str] = []
        truncated = False
        for item in sorted(target.glob(glob_pattern)):
            if not item.is_file():
                continue
            if is_ignored_path(workspace, item):
                continue
            matches.append(to_relative_posix(workspace, item))
            if len(matches) >= limit:
                truncated = True
                break

        if not matches:
            return f"No files matched pattern '{pattern}' in {to_relative_posix(workspace, target)}."
        body = "\n".join(matches)
        if truncated:
            body += f"\n... (truncated at {limit} matches)"
        return body

    return find


def make_read_file_tool(workspace: Path) -> Tool:
    """按行号范围读取工作区文本文件。"""

    @tool(
        name="read_file",
        is_parallel_safe=True,
        prompt_snippet="Read file contents with 1-based line numbers",
        prompt_guidelines=["Always read a file before editing it to ensure exact context"],
    )
    def read_file(path: str, start_line: int = 1, end_line: int | None = None) -> str:
        """Read a UTF-8 text file from the workspace with line numbers (1-based inclusive)."""
        target = resolve_workspace_path(workspace, path)
        if not target.exists():
            raise FileNotFoundError(f"File not found: {path}")
        if target.is_dir():
            raise IsADirectoryError(f"Path is a directory, use ls instead: {path}")
        if is_probably_binary(target):
            raise ValueError(f"Refusing to read binary file: {path}")

        lines = read_text_safely(target).splitlines()
        total = len(lines)
        rel = to_relative_posix(workspace, target)
        if total == 0:
            return f"File: {rel} (empty, 0 lines)"

        start = max(1, start_line)
        if start > total:
            return f"File: {rel} has only {total} lines (requested start_line={start})."
        stop = total if end_line is None else min(total, max(start, end_line))
        truncated = False
        if stop - start + 1 > MAX_READ_LINES:
            stop = start + MAX_READ_LINES - 1
            truncated = True

        width = len(str(stop))
        rendered = [
            f"{line_no:>{width}} | {lines[line_no - 1]}"
            for line_no in range(start, stop + 1)
        ]
        header = f"File: {rel} (lines {start}-{stop} of {total})"
        footer = (
            f"\n... (truncated at {MAX_READ_LINES} lines; pass start_line={stop + 1} to continue)"
            if truncated
            else ""
        )
        return f"{header}\n" + "\n".join(rendered) + footer

    return read_file


def make_write_file_tool(workspace: Path) -> Tool:
    """创建或覆盖工作区内的文本文件。"""

    @tool(
        name="write_file",
        is_parallel_safe=False,
        prompt_snippet="Create a new file or overwrite an existing file in the workspace",
        prompt_guidelines=["Prefer edit_file over write_file for targeted edits to existing files"],
    )
    def write_file(path: str, content: str) -> str:
        """Create or overwrite a text file inside the workspace (creates parent directories automatically)."""
        target = resolve_workspace_path(workspace, path)
        if target.exists() and target.is_dir():
            raise IsADirectoryError(f"Cannot overwrite directory: {path}")

        rel = to_relative_posix(workspace, target)
        existed = target.exists()
        before = read_text_safely(target) if existed and not is_probably_binary(target) else ""

        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        line_count = len(content.splitlines())
        byte_count = len(content.encode("utf-8"))

        if not existed:
            return f"Created {rel} ({line_count} lines, {byte_count} bytes)."
        diff = _unified_diff(before, content, rel)
        return f"Updated {rel} ({line_count} lines, {byte_count} bytes).\n{diff}"

    return write_file


def make_edit_file_tool(workspace: Path) -> Tool:
    """对工作区文件执行精确文本替换并返回 unified diff。"""

    @tool(
        name="edit_file",
        is_parallel_safe=False,
        prompt_snippet="Replace exact text snippets in an existing workspace file",
        prompt_guidelines=[
            "When using edit_file, include enough surrounding context in old_text so it matches uniquely"
        ],
    )
    def edit_file(
        path: str,
        old_text: str,
        new_text: str,
        replace_all: bool = False,
    ) -> str:
        """Replace old_text with new_text in a workspace file. Fails if old_text is not found or ambiguous."""
        if not old_text:
            raise ValueError("old_text must not be empty")
        target = resolve_workspace_path(workspace, path)
        if not target.exists():
            raise FileNotFoundError(f"File not found: {path}")
        if target.is_dir():
            raise IsADirectoryError(f"Path is a directory: {path}")
        if is_probably_binary(target):
            raise ValueError(f"Refusing to edit binary file: {path}")

        rel = to_relative_posix(workspace, target)
        before = read_text_safely(target)
        occurrences = before.count(old_text)
        if occurrences == 0:
            raise ValueError(
                f"old_text was not found in {rel}. Read the file again to verify exact whitespace and lines."
            )
        if occurrences > 1 and not replace_all:
            raise ValueError(
                f"old_text matched {occurrences} locations in {rel}. "
                "Provide more surrounding context or pass replace_all=True."
            )

        after = before.replace(old_text, new_text) if replace_all else before.replace(old_text, new_text, 1)
        target.write_text(after, encoding="utf-8")
        diff = _unified_diff(before, after, rel)
        replaced_count = occurrences if replace_all else 1
        return f"Edited {rel} ({replaced_count} replacement(s)).\n{diff}"

    return edit_file
