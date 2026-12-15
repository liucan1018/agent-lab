"""只读浏览和预览工作区文件，校验用户显式引用的内容。"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from ..tools._workspace import (
    DEFAULT_IGNORED_DIRS,
    is_probably_binary,
    iter_workspace_files,
    resolve_workspace_path,
    to_relative_posix,
)
from .checkpoints import file_sha256

MAX_TREE_ENTRIES = 500
MAX_SEARCH_RESULTS = 100
MAX_PREVIEW_LINES = 200
MAX_PREVIEW_BYTES = 512 * 1024  # 单次预览文本上限 512 KB
MAX_CONTEXT_REF_BYTES = 64 * 1024

_SENSITIVE_NAMES = frozenset(
    {
        ".env",
        "id_rsa",
        "id_ed25519",
        "id_dsa",
        "credentials.json",
        "secrets.json",
        ".npmrc",
        ".pypirc",
        ".netrc",
    }
)
_SENSITIVE_SUFFIXES = (".pem", ".key", ".p12", ".pfx", ".jks", ".keystore")


class WorkspaceFileError(Exception):
    """文件浏览或引用失败时，向调用方提供 HTTP 状态码和错误原因。"""

    def __init__(self, message: str, *, status_code: int = 400, code: str = "file_error") -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code


def is_sensitive_file(rel_posix: str) -> bool:
    name = Path(rel_posix).name.lower()
    if name in _SENSITIVE_NAMES or name.startswith(".env."):
        return True
    return any(name.endswith(suffix) for suffix in _SENSITIVE_SUFFIXES)


def _safe_resolve(workspace: Path, raw_path: str) -> tuple[Path, str]:
    root = workspace.resolve()
    try:
        target = resolve_workspace_path(root, raw_path)
    except ValueError as exc:
        raise WorkspaceFileError(
            f"路径 '{raw_path}' 超出当前项目工作区范围，已拒绝访问。",
            status_code=403,
            code="path_escape",
        ) from exc
    if not target.exists():
        raise WorkspaceFileError(f"路径不存在：{raw_path}", status_code=404, code="not_found")
    rel = to_relative_posix(root, target)
    return target, rel


def list_directory(
    workspace: Path,
    raw_path: str = ".",
    *,
    show_hidden: bool = False,
) -> dict[str, Any]:
    """只列出当前目录的直接子项，目录优先，默认跳过依赖、构建和状态目录。"""
    root = workspace.resolve()
    target, rel = _safe_resolve(root, raw_path)
    if not target.is_dir():
        raise WorkspaceFileError(f"目标不是目录：{rel}", status_code=400, code="not_a_directory")

    try:
        children = list(os.scandir(target))
    except OSError as exc:
        raise WorkspaceFileError(f"无法读取目录 '{rel}'：{exc}", status_code=403, code="read_failed") from exc

    dirs: list[dict[str, Any]] = []
    files: list[dict[str, Any]] = []
    truncated = False

    for entry in children:
        name = entry.name
        if not show_hidden and name.startswith("."):
            continue
        entry_path = Path(entry.path)
        if entry_path.is_symlink():
            try:
                resolved = entry_path.resolve(strict=True)
                if not resolved.is_relative_to(root):
                    continue
            except OSError:
                continue
        try:
            is_dir = entry.is_dir(follow_symlinks=True)
        except OSError:
            continue
        if is_dir and name in DEFAULT_IGNORED_DIRS and not show_hidden:
            continue
        child_rel = f"{rel}/{name}" if rel != "." else name
        if is_dir:
            dirs.append(
                {
                    "name": name,
                    "path": child_rel,
                    "kind": "dir",
                    "size": 0,
                    "sensitive": False,
                }
            )
        else:
            try:
                size = entry.stat().st_size
            except OSError:
                size = 0
            files.append(
                {
                    "name": name,
                    "path": child_rel,
                    "kind": "file",
                    "size": size,
                    "sensitive": is_sensitive_file(child_rel),
                }
            )

    dirs.sort(key=lambda item: item["name"].lower())
    files.sort(key=lambda item: item["name"].lower())
    combined = dirs + files
    if len(combined) > MAX_TREE_ENTRIES:
        combined = combined[:MAX_TREE_ENTRIES]
        truncated = True

    return {
        "path": rel,
        "entries": combined,
        "empty": len(combined) == 0,
        "truncated": truncated,
    }


def search_files(
    workspace: Path,
    query: str,
    *,
    raw_path: str = ".",
    limit: int = MAX_SEARCH_RESULTS,
) -> dict[str, Any]:
    """按文件名或相对路径搜索，跳过被忽略的目录。"""
    root = workspace.resolve()
    target, rel = _safe_resolve(root, raw_path)
    if not target.is_dir():
        raise WorkspaceFileError(f"目标不是目录：{rel}", status_code=400, code="not_a_directory")

    needle = query.strip().lower()
    capped = max(1, min(limit, MAX_SEARCH_RESULTS))
    matches: list[dict[str, Any]] = []
    truncated = False

    for file_path in iter_workspace_files(root, target):
        file_rel = to_relative_posix(root, file_path)
        if needle and needle not in file_rel.lower():
            continue
        try:
            size = file_path.stat().st_size
        except OSError:
            size = 0
        matches.append(
            {
                "name": file_path.name,
                "path": file_rel,
                "kind": "file",
                "size": size,
                "sensitive": is_sensitive_file(file_rel),
            }
        )
        if len(matches) >= capped:
            truncated = True
            break

    return {
        "path": rel,
        "query": query,
        "entries": matches,
        "empty": len(matches) == 0,
        "truncated": truncated,
    }


def preview_file(
    workspace: Path,
    raw_path: str,
    *,
    start_line: int = 1,
    end_line: int | None = None,
) -> dict[str, Any]:
    """分段预览文本并返回文件指纹，二进制文件仅提供元数据。"""
    root = workspace.resolve()
    target, rel = _safe_resolve(root, raw_path)
    if target.is_dir():
        raise WorkspaceFileError(f"目标是目录而非文件：{rel}", status_code=400, code="is_directory")

    try:
        st = target.stat()
        size = st.st_size
    except OSError as exc:
        raise WorkspaceFileError(f"无法读取文件信息 '{rel}'：{exc}", status_code=403, code="read_failed") from exc

    sensitive = is_sensitive_file(rel)
    binary = is_probably_binary(target)
    if binary:
        return {
            "path": rel,
            "size": size,
            "sha256": None,
            "is_binary": True,
            "sensitive": sensitive,
            "total_lines": 0,
            "start_line": 0,
            "end_line": 0,
            "truncated": False,
            "reason": "二进制文件仅展示元信息，不支持文本预览",
            "lines": [],
        }

    start = max(1, start_line)
    requested_end = start + MAX_PREVIEW_LINES - 1 if end_line is None else max(start, min(end_line, start + MAX_PREVIEW_LINES - 1))

    lines: list[dict[str, Any]] = []
    total_lines = 0
    bytes_read = 0
    truncated_by_bytes = False

    try:
        with target.open("r", encoding="utf-8-sig", errors="replace") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                total_lines = line_no
                if start <= line_no <= requested_end and not truncated_by_bytes:
                    text = raw_line.rstrip("\r\n")
                    line_bytes = len(text.encode("utf-8"))
                    if bytes_read + line_bytes > MAX_PREVIEW_BYTES and lines:
                        truncated_by_bytes = True
                        continue
                    bytes_read += line_bytes
                    lines.append({"line": line_no, "text": text})
    except OSError as exc:
        raise WorkspaceFileError(f"无法读取文件 '{rel}'：{exc}", status_code=403, code="read_failed") from exc

    actual_end = lines[-1]["line"] if lines else 0
    truncated = truncated_by_bytes or (actual_end < total_lines)
    reason = ""
    if truncated_by_bytes:
        reason = f"单次预览超过 {MAX_PREVIEW_BYTES // 1024} KB 限制，已截断，可分段继续读取"
    elif actual_end < total_lines:
        reason = f"文件共 {total_lines} 行，当前展示第 {start}–{actual_end} 行，可继续分段读取"

    return {
        "path": rel,
        "size": size,
        "sha256": file_sha256(target),
        "is_binary": False,
        "sensitive": sensitive,
        "total_lines": total_lines,
        "start_line": start if lines else 0,
        "end_line": actual_end,
        "truncated": truncated,
        "reason": reason,
        "lines": lines,
    }


def resolve_context_references(
    workspace: Path,
    refs: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]]]:
    """组装显式引用的文件片段，拒绝越界、敏感、不可读或已变更的文件。"""
    if not refs:
        return "", []

    root = workspace.resolve()
    blocks: list[str] = []
    resolved_meta: list[dict[str, Any]] = []

    for ref in refs:
        raw_path = str(ref.get("path") or "").strip()
        if not raw_path:
            continue
        target, rel = _safe_resolve(root, raw_path)
        if target.is_dir():
            raise WorkspaceFileError(f"无法引用目录：{rel}", status_code=400, code="is_directory")
        if is_sensitive_file(rel):
            raise WorkspaceFileError(
                f"文件 '{rel}' 属于敏感文件，不会自动附加到模型上下文。",
                status_code=403,
                code="sensitive_file",
            )
        if is_probably_binary(target):
            raise WorkspaceFileError(
                f"文件 '{rel}' 为二进制文件，无法作为文本引用附加。",
                status_code=400,
                code="binary_file",
            )
        current_sha = file_sha256(target)
        expected_sha = ref.get("sha256")
        if expected_sha and current_sha != expected_sha:
            raise WorkspaceFileError(
                f"引用文件 '{rel}' 在加入上下文后已发生变化，请复核后再发送。",
                status_code=409,
                code="ref_changed",
            )

        start_line = max(1, int(ref.get("start_line") or 1))
        end_line_raw = ref.get("end_line")
        end_line = int(end_line_raw) if end_line_raw is not None else start_line + MAX_PREVIEW_LINES - 1
        end_line = max(start_line, min(end_line, start_line + MAX_PREVIEW_LINES - 1))

        preview = preview_file(root, rel, start_line=start_line, end_line=end_line)
        rendered_lines = [f"{item['line']} | {item['text']}" for item in preview["lines"]]
        excerpt = "\n".join(rendered_lines)
        if len(excerpt.encode("utf-8")) > MAX_CONTEXT_REF_BYTES:
            excerpt = excerpt.encode("utf-8")[:MAX_CONTEXT_REF_BYTES].decode("utf-8", errors="ignore") + "\n... (truncated)"
        blocks.append(
            f"<referenced_file path=\"{rel}\" lines=\"{preview['start_line']}-{preview['end_line']}\">\n{excerpt}\n</referenced_file>"
        )
        resolved_meta.append(
            {
                "path": rel,
                "start_line": preview["start_line"],
                "end_line": preview["end_line"],
                "sha256": current_sha,
                "size": len(excerpt.encode("utf-8")),
            }
        )

    return "\n\n".join(blocks), resolved_meta
