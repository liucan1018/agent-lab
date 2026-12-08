"""工作区文件系统工具：ls、find、read_file、write_file、edit_file。"""

from __future__ import annotations

import difflib
import fnmatch
from pathlib import Path, PurePosixPath

from core.tools import Tool, tool

from ._workspace import (
    DEFAULT_IGNORED_DIRS,
    atomic_write_text,
    is_probably_binary,
    iter_workspace_files,
    read_text_safely,
    read_text_strict,
    resolve_workspace_path,
    to_relative_posix,
)

MAX_READ_LINES = 400
MAX_READ_FILE_BYTES = 10 * 1024 * 1024  # 单文件读取上限 10MB，防止大日志 OOM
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


def _matches_find_pattern(rel_posix: str, filename: str, pattern: str) -> bool:
    """兼容简单通配（*.py）与含路径/双星号 glob（src/*.py, **/*.md）。"""
    normalized = pattern.replace("\\", "/")
    if "/" not in normalized and "**" not in normalized:
        return fnmatch.fnmatch(filename, normalized)
    if PurePosixPath(rel_posix).match(normalized):
        return True
    return fnmatch.fnmatch(rel_posix, normalized)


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
    """按 glob 模式查找工作区文件（目录层级剪枝，跳过 node_modules/.venv/.git 等大目录）。"""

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
        matches: list[str] = []
        truncated = False
        for item in iter_workspace_files(workspace, target):
            rel_from_target = item.relative_to(target).as_posix()
            if not _matches_find_pattern(rel_from_target, item.name, pattern):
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
    """按行号范围流式读取工作区文本文件（带文件大小保护）。"""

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

        file_size = target.stat().st_size
        if file_size > MAX_READ_FILE_BYTES:
            raise ValueError(
                f"File '{path}' is too large to read ({file_size} bytes > {MAX_READ_FILE_BYTES} bytes limit)."
            )

        rel = to_relative_posix(workspace, target)
        start = max(1, start_line)
        requested_end = None if end_line is None else max(start, end_line)
        window_limit = start + MAX_READ_LINES - 1
        effective_stop = window_limit if requested_end is None else min(requested_end, window_limit)

        selected: list[tuple[int, str]] = []
        total = 0
        with target.open("r", encoding="utf-8-sig", errors="replace") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                total = line_no
                if start <= line_no <= effective_stop:
                    selected.append((line_no, raw_line.rstrip("\r\n")))

        if total == 0:
            return f"File: {rel} (empty, 0 lines)"
        if start > total:
            return f"File: {rel} has only {total} lines (requested start_line={start})."

        actual_stop = selected[-1][0] if selected else min(total, effective_stop)
        final_requested = total if requested_end is None else min(total, requested_end)
        truncated = actual_stop < final_requested

        width = len(str(actual_stop))
        rendered = [f"{line_no:>{width}} | {text}" for line_no, text in selected]
        header = f"File: {rel} (lines {start}-{actual_stop} of {total})"
        footer = (
            f"\n... (truncated at {MAX_READ_LINES} lines; pass start_line={actual_stop + 1} to continue)"
            if truncated
            else ""
        )
        return f"{header}\n" + "\n".join(rendered) + footer

    return read_file


def make_write_file_tool(workspace: Path) -> Tool:
    """原子创建或覆盖工作区内的文本文件。"""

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

        atomic_write_text(target, content, encoding="utf-8")
        line_count = len(content.splitlines())
        byte_count = len(content.encode("utf-8"))

        if not existed:
            return f"Created {rel} ({line_count} lines, {byte_count} bytes)."
        diff = _unified_diff(before, content, rel)
        return f"Updated {rel} ({line_count} lines, {byte_count} bytes).\n{diff}"

    return write_file


def make_edit_file_tool(workspace: Path) -> Tool:
    """对工作区文件执行严格 UTF-8 校验、保留换行符的原子精确文本替换并返回 unified diff。"""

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
        before, encoding = read_text_strict(target)

        effective_old = old_text
        effective_new = new_text
        occurrences = before.count(effective_old)
        # 兼容 Windows CRLF 文件：若调用方传入 LF 片段，则自动按原文件 CRLF 匹配与替换以保留行尾风格
        if occurrences == 0 and "\r\n" in before and "\r\n" not in old_text and "\n" in old_text:
            crlf_old = old_text.replace("\n", "\r\n")
            crlf_occurrences = before.count(crlf_old)
            if crlf_occurrences > 0:
                effective_old = crlf_old
                effective_new = new_text.replace("\r\n", "\n").replace("\n", "\r\n")
                occurrences = crlf_occurrences

        if occurrences == 0:
            raise ValueError(
                f"old_text was not found in {rel}. Read the file again to verify exact whitespace and lines."
            )
        if occurrences > 1 and not replace_all:
            raise ValueError(
                f"old_text matched {occurrences} locations in {rel}. "
                "Provide more surrounding context or pass replace_all=True."
            )

        after = (
            before.replace(effective_old, effective_new)
            if replace_all
            else before.replace(effective_old, effective_new, 1)
        )
        atomic_write_text(target, after, encoding=encoding)
        diff = _unified_diff(before, after, rel)
        replaced_count = occurrences if replace_all else 1
        return f"Edited {rel} ({replaced_count} replacement(s)).\n{diff}"

    return edit_file
