"""工作区路径安全校验与文件遍历辅助工具。"""

from __future__ import annotations

from pathlib import Path

DEFAULT_IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "node_modules",
        ".agent-lab",
        ".my_agent_core",
        "dist",
        "build",
    }
)


def resolve_workspace_path(workspace: Path, raw_path: str = ".") -> Path:
    """将相对或绝对路径安全解析到工作区内，阻止路径穿越逃逸。"""
    root = workspace.resolve()
    candidate = Path(raw_path)
    target = (candidate if candidate.is_absolute() else root / candidate).resolve()
    if not target.is_relative_to(root):
        raise ValueError(
            f"Path '{raw_path}' escapes the workspace root '{root}'"
        )
    return target


def to_relative_posix(workspace: Path, path: Path) -> str:
    """将工作区内路径格式化为相对 POSIX 路径。"""
    rel = path.resolve().relative_to(workspace.resolve())
    text = rel.as_posix()
    return "." if text == "" else text


def is_ignored_path(
    workspace: Path,
    path: Path,
    *,
    ignored_dirs: frozenset[str] = DEFAULT_IGNORED_DIRS,
) -> bool:
    """判断路径是否位于默认忽略的目录中。"""
    try:
        rel_parts = path.resolve().relative_to(workspace.resolve()).parts
    except ValueError:
        return True
    return any(part in ignored_dirs for part in rel_parts)


def is_probably_binary(path: Path, sample_bytes: int = 4096) -> bool:
    """通过采样前若干字节检测 NUL 字节，粗判是否为二进制文件。"""
    try:
        with path.open("rb") as fh:
            chunk = fh.read(sample_bytes)
    except OSError:
        return True
    return b"\x00" in chunk


def read_text_safely(path: Path) -> str:
    """按 UTF-8（兼容 BOM 与非 UTF-8 字符替换）安全读取文本文件。"""
    return path.read_text(encoding="utf-8-sig", errors="replace")
