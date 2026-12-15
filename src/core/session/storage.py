# pyright: reportUnusedCallResult=false
"""提供内存和 JSONL 两种追加式会话存储。"""

from __future__ import annotations

import asyncio
import contextlib
import os
import time
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable

from filelock import FileLock, Timeout

from .entries import SessionEntry
from .jsonl import (
    SessionJsonlError,
    entry_from_json_line,
    entry_to_json_line,
)


def _session_file_lock(path: Path, *, timeout: float = 10.0) -> FileLock:
    return FileLock(str(path.with_name(f".{path.name}.lock")), timeout=timeout)


@runtime_checkable
class SessionStorage(Protocol):
    """异步会话存储接口，按写入顺序读取条目。"""

    async def append(self, entry: SessionEntry) -> None:
        """追加单个条目到存储末尾。"""
        ...

    async def append_batch(self, entries: Sequence[SessionEntry]) -> None:
        """按给定顺序批量追加条目。"""
        ...

    async def read_all(self) -> list[SessionEntry]:
        """读取存储中所有按追加时序排列的历史条目。"""
        ...


class InMemorySessionStorage:
    """用协程锁保护内存中的会话条目。"""

    def __init__(self, initial_entries: Sequence[SessionEntry] | None = None) -> None:
        self._entries: list[SessionEntry] = list(initial_entries) if initial_entries else []
        self._lock = asyncio.Lock()

    async def append(self, entry: SessionEntry) -> None:
        async with self._lock:
            self._entries.append(entry)

    async def append_batch(self, entries: Sequence[SessionEntry]) -> None:
        async with self._lock:
            self._entries.extend(entries)

    async def read_all(self) -> list[SessionEntry]:
        async with self._lock:
            return list(self._entries)


class JsonlSessionStorage:
    """使用跨进程文件锁串行读写 JSONL，并清理异常退出遗留的临时文件。"""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path).resolve()
        self._file_lock = _session_file_lock(self.path, timeout=0)
        self.lock_path = Path(self._file_lock.lock_file)
        self._async_lock = asyncio.Lock()

    def _remove_incomplete_temp(self) -> list[Path]:
        """清理异常中断遗留的临时碎片文件。"""
        cleaned: list[Path] = []
        parent = self.path.parent
        if not parent.exists():
            return cleaned

        patterns = [
            f".{self.path.name}*.tmp",
            f"{self.path.name}*.tmp",
        ]
        seen: set[Path] = set()
        for pattern in patterns:
            for tmp_file in parent.glob(pattern):
                if tmp_file in seen or not tmp_file.is_file():
                    continue
                seen.add(tmp_file)
                with contextlib.suppress(OSError):
                    tmp_file.unlink(missing_ok=True)
                    cleaned.append(tmp_file)
        return cleaned

    @contextlib.asynccontextmanager
    async def _process_lock(self, timeout: float = 10.0) -> AsyncIterator[None]:
        """基于 `.{name}.lock` 的跨进程文件锁。"""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + timeout
        while True:
            try:
                self._file_lock.acquire()
            except Timeout:
                if time.monotonic() >= deadline:
                    raise SessionJsonlError(
                        f"Timeout ({timeout}s) waiting for lock on {self.lock_path}"
                    ) from None
                await asyncio.sleep(0.01)
            else:
                break
        try:
            yield
        finally:
            self._file_lock.release()

    @contextlib.asynccontextmanager
    async def _lock(self, timeout: float = 10.0) -> AsyncIterator[None]:
        """协程锁与跨进程锁的双重上下文。"""
        async with self._async_lock, self._process_lock(timeout=timeout):
            yield

    async def append(self, entry: SessionEntry) -> None:
        async with self._lock():
            self._remove_incomplete_temp()
            self.path.parent.mkdir(parents=True, exist_ok=True)
            line = entry_to_json_line(entry)
            try:
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
                    f.flush()
                    os.fsync(f.fileno())
            except OSError as exc:
                raise SessionJsonlError(f"Failed to append to {self.path}: {exc}") from exc

    async def append_batch(self, entries: Sequence[SessionEntry]) -> None:
        """持锁期间先序列化整批条目，写完后统一同步到磁盘。"""
        if not entries:
            return
        async with self._lock():
            self._remove_incomplete_temp()
            self.path.parent.mkdir(parents=True, exist_ok=True)
            lines = [entry_to_json_line(e) for e in entries]
            try:
                with open(self.path, "a", encoding="utf-8") as f:
                    for line in lines:
                        f.write(line + "\n")
                    f.flush()
                    os.fsync(f.fileno())
            except OSError as exc:
                raise SessionJsonlError(f"Failed to append batch to {self.path}: {exc}") from exc

    async def read_all(self) -> list[SessionEntry]:
        async with self._lock():
            self._remove_incomplete_temp()
            if not self.path.exists():
                return []

            try:
                with open(self.path, encoding="utf-8") as f:
                    raw_lines = f.readlines()
            except OSError as exc:
                raise SessionJsonlError(f"Failed to read {self.path}: {exc}") from exc

            lines = [ln.strip() for ln in raw_lines if ln.strip()]
            if not lines:
                return []

            entries: list[SessionEntry] = []
            for i, line in enumerate(lines):
                is_last = i == len(lines) - 1
                try:
                    entry = entry_from_json_line(line)
                    entries.append(entry)
                except SessionJsonlError as exc:
                    if _should_tolerate_tail_error(is_last, len(entries)):
                        break
                    raise exc
            return entries


def _should_tolerate_tail_error(is_last: bool, count: int) -> bool:
    """中断写入可能留下不完整的尾行，只有前面已有有效记录时才忽略它。"""
    return is_last and count > 0


__all__ = [
    "SessionStorage",
    "InMemorySessionStorage",
    "JsonlSessionStorage",
]
