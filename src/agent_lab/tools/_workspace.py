"""工作区路径安全校验、剪枝遍历与原子文件读写辅助工具。"""

from __future__ import annotations

import os
import tempfile
import time
from collections.abc import Iterator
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


def iter_workspace_files(
    workspace: Path,
    target: Path,
    *,
    ignored_dirs: frozenset[str] = DEFAULT_IGNORED_DIRS,
) -> Iterator[Path]:
    """基于 os.walk 原地目录剪枝遍历工作区文件，避免进入 node_modules/.venv/.git 等大目录。"""
    root = workspace.resolve()
    start = target.resolve()
    if start.is_file():
        if start.is_relative_to(root):
            yield start
        return

    for dirpath, dirnames, filenames in os.walk(start, topdown=True, followlinks=False):
        current_dir = Path(dirpath)
        # 原地剪枝：跳过忽略目录与指向工作区外的符号链接目录
        kept_dirs: list[str] = []
        for dirname in sorted(dirnames):
            if dirname in ignored_dirs:
                continue
            sub = current_dir / dirname
            if sub.is_symlink():
                try:
                    if not sub.resolve().is_relative_to(root):
                        continue
                except OSError:
                    continue
            kept_dirs.append(dirname)
        dirnames[:] = kept_dirs

        for filename in sorted(filenames):
            file_path = current_dir / filename
            if file_path.is_symlink():
                try:
                    if not file_path.resolve().is_relative_to(root):
                        continue
                except OSError:
                    continue
            yield file_path


def is_probably_binary(path: Path, sample_bytes: int = 4096) -> bool:
    """通过采样前若干字节检测 NUL 字节，粗判是否为二进制文件。"""
    try:
        with path.open("rb") as fh:
            chunk = fh.read(sample_bytes)
    except OSError:
        return True
    return b"\x00" in chunk


def read_text_safely(path: Path) -> str:
    """按 UTF-8（兼容 BOM 与非 UTF-8 字符替换）安全读取只读展示文本。"""
    return path.read_text(encoding="utf-8-sig", errors="replace")


def read_text_strict(path: Path) -> tuple[str, str]:
    """严格按 UTF-8 / UTF-8-SIG 读取待编辑文本，保留原始换行符，拒绝非 UTF-8 静默损坏。"""
    raw = path.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        encoding = "utf-8-sig"
        body = raw[3:]
    else:
        encoding = "utf-8"
        body = raw
    try:
        text = body.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(
            f"Refusing to edit non-UTF-8 file '{path.name}' ({exc}); convert it to UTF-8 first to avoid data corruption."
        ) from exc
    return text, encoding


def atomic_write_text(path: Path, content: str, *, encoding: str = "utf-8") -> None:
    """原子写入文本文件（同目录临时文件 + fsync + os.replace，保留原始换行符并兼容 Windows 瞬态锁）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = content.encode(encoding)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            temp_path = Path(fh.name)
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        for delay in (0.02, 0.04, 0.08, None):
            try:
                os.replace(temp_path, path)
                break
            except PermissionError as exc:
                if delay is None or getattr(exc, "winerror", None) not in (5, 32):
                    raise
                time.sleep(delay)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
