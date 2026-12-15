"""以 Markdown 条目保存长期记忆，系统提示使用加载时的快照。"""

from __future__ import annotations

import logging
import os
import tempfile
import time
from pathlib import Path
from typing import Literal

from filelock import FileLock

from core.tools import Tool, tool

logger = logging.getLogger(__name__)

ENTRY_DELIMITER = "\n§\n"
MEMORY_CHAR_LIMIT = 2200
USER_CHAR_LIMIT = 1375


class MemoryStore:
    """管理 MEMORY.md 和 USER.md，写入条目后保留当前提示快照，直到重新加载。"""

    def __init__(
        self,
        mem_dir: Path | str,
        memory_char_limit: int = MEMORY_CHAR_LIMIT,
        user_char_limit: int = USER_CHAR_LIMIT,
    ) -> None:
        self.mem_dir = Path(mem_dir)
        self.limits: dict[str, int] = {
            "memory": memory_char_limit,
            "user": user_char_limit,
        }
        self.files: dict[str, str] = {
            "memory": "MEMORY.md",
            "user": "USER.md",
        }
        self._entries: dict[str, list[str]] = {"memory": [], "user": []}
        self._snapshot: dict[str, str] = {"memory": "", "user": ""}

    def _lock(self) -> FileLock:
        self.mem_dir.mkdir(parents=True, exist_ok=True)
        return FileLock(str(self.mem_dir / ".memory.lock"), timeout=10)

    def _read_target_unlocked(self, target: str) -> list[str]:
        path = self.mem_dir / self.files[target]
        entries: list[str] = []
        if path.exists():
            try:
                content = path.read_text(encoding="utf-8-sig").strip()
                if content:
                    raw_parts = [p.strip() for p in content.split(ENTRY_DELIMITER)]
                    entries = list(dict.fromkeys(p for p in raw_parts if p))
            except UnicodeDecodeError:
                logger.warning("Failed to decode %s as UTF-8; treating as empty", path, exc_info=True)
                entries = []
        return entries

    def load_from_disk(self) -> None:
        """读取两份记忆文件并更新系统提示快照。"""
        with self._lock():
            for target in self.files:
                entries = self._read_target_unlocked(target)
                self._entries[target] = entries
                self._snapshot[target] = ENTRY_DELIMITER.join(entries) if entries else ""

    def _sync_target_unlocked(self, target: str) -> None:
        """持锁后重读磁盘，避免覆盖其他进程刚写入的条目。当前快照保持不变。"""
        path = self.mem_dir / self.files[target]
        if path.exists():
            self._entries[target] = self._read_target_unlocked(target)

    def _atomic_save_unlocked(self, target: str) -> None:
        """调用方持锁时原子写入指定文件，遇到 Windows 临时占用时重试。"""
        path = self.mem_dir / self.files[target]
        text = ENTRY_DELIMITER.join(self._entries[target])
        tmp_fd, tmp_path = tempfile.mkstemp(
            prefix=f".{self.files[target]}.", dir=str(self.mem_dir)
        )
        try:
            try:
                handle = os.fdopen(tmp_fd, "w", encoding="utf-8")
            except Exception:
                os.close(tmp_fd)
                raise
            with handle as f:
                f.write(text)
                f.flush()
                os.fsync(f.fileno())
            for delay in (0.02, 0.04, 0.08, None):
                try:
                    os.replace(tmp_path, str(path))
                    break
                except PermissionError as exc:
                    if delay is None or getattr(exc, "winerror", None) not in (5, 32):
                        raise
                    time.sleep(delay)
        except Exception:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise

    def _atomic_save(self, target: str) -> None:
        """持锁保存指定的记忆文件。"""
        with self._lock():
            self._atomic_save_unlocked(target)

    def add(self, target: str, content: str) -> str:
        """持锁追加记忆并写回文件。"""
        if target not in self.files:
            return f"Invalid target '{target}'. Must be 'memory' or 'user'."
        text = content.strip()
        if not text:
            return "Content cannot be empty."

        with self._lock():
            self._sync_target_unlocked(target)
            entries = self._entries[target]
            if text in entries:
                return f"Entry already exists in {target}."

            candidate = entries + [text]
            full_text = ENTRY_DELIMITER.join(candidate)
            limit = self.limits[target]
            if len(full_text) > limit:
                current_dump = "\n---\n".join(entries) if entries else "(empty)"
                return (
                    f"Cannot add: total length ({len(full_text)}) exceeds limit ({limit}) for {target}.\n"
                    f"Please consolidate or remove older entries first.\n"
                    f"Current entries:\n{current_dump}"
                )

            self._entries[target] = candidate
            self._atomic_save_unlocked(target)
            return f"Added to {target} ({len(full_text)}/{limit} chars used)."

    def replace(self, target: str, old_text: str, new_content: str) -> str:
        """仅当 old_text 能唯一定位一条记忆时才替换。"""
        if target not in self.files:
            return f"Invalid target '{target}'. Must be 'memory' or 'user'."
        old_needle = old_text.strip()
        if not old_needle:
            return "old_text cannot be empty."
        new_text = new_content.strip()
        if not new_text:
            return "new_content cannot be empty."

        with self._lock():
            self._sync_target_unlocked(target)
            entries = self._entries[target]
            matches = [i for i, entry in enumerate(entries) if old_needle in entry]

            if not matches:
                return f"Text '{old_needle}' not found in {target}."
            if len(matches) > 1:
                matching_texts = "\n---\n".join(entries[i] for i in matches)
                return (
                    f"Ambiguous match: found {len(matches)} entries matching '{old_needle}' in {target}.\n"
                    f"Please provide a more specific old_text.\nMatching entries:\n{matching_texts}"
                )

            idx = matches[0]
            candidate = list(entries)
            candidate[idx] = new_text

            full_text = ENTRY_DELIMITER.join(candidate)
            limit = self.limits[target]
            if len(full_text) > limit:
                return (
                    f"Cannot replace: total length ({len(full_text)}) exceeds limit ({limit}) for {target}.\n"
                    f"Please consolidate or shorten entries."
                )

            self._entries[target] = candidate
            self._atomic_save_unlocked(target)
            return f"Replaced in {target} ({len(full_text)}/{limit} chars used)."

    def remove(self, target: str, old_text: str) -> str:
        """仅当 old_text 能唯一定位一条记忆时才删除。"""
        if target not in self.files:
            return f"Invalid target '{target}'. Must be 'memory' or 'user'."
        old_needle = old_text.strip()
        if not old_needle:
            return "old_text cannot be empty."

        with self._lock():
            self._sync_target_unlocked(target)
            entries = self._entries[target]
            matches = [i for i, entry in enumerate(entries) if old_needle in entry]

            if not matches:
                return f"Text '{old_needle}' not found in {target}."
            if len(matches) > 1:
                matching_texts = "\n---\n".join(entries[i] for i in matches)
                return (
                    f"Ambiguous match: found {len(matches)} entries matching '{old_needle}' in {target}.\n"
                    f"Please provide a more specific old_text.\nMatching entries:\n{matching_texts}"
                )

            idx = matches[0]
            candidate = [e for i, e in enumerate(entries) if i != idx]
            self._entries[target] = candidate
            self._atomic_save_unlocked(target)
            limit = self.limits[target]
            curr_len = len(ENTRY_DELIMITER.join(candidate)) if candidate else 0
            return f"Removed from {target} ({curr_len}/{limit} chars used)."

    def format_for_system_prompt(self, target: str) -> str | None:
        """返回当前快照，没有内容时返回 None。"""
        snapshot = self._snapshot.get(target, "")
        return snapshot if snapshot else None

    def format_all_for_system_prompt(self) -> str | None:
        """将快照格式化为系统提示中的 XML 片段。"""
        blocks = []
        mem = self.format_for_system_prompt("memory")
        if mem:
            blocks.append(f"## MEMORY.md (Agent Notes)\n{mem}")
        usr = self.format_for_system_prompt("user")
        if usr:
            blocks.append(f"## USER.md (User Profile)\n{usr}")

        if not blocks:
            return None
        joined = "\n\n".join(blocks)
        return (
            "<MEMORY_CONTEXT>\n"
            "The following is your long-term memory across sessions. "
            "Use the `memory` tool to update it when learning new facts or preferences.\n\n"
            f"{joined}\n"
            "</MEMORY_CONTEXT>"
        )


def make_memory_tool(store: MemoryStore) -> Tool:
    """创建可新增、替换和删除长期记忆的工具。"""

    @tool(
        name="memory",
        description=(
            "Manage long-term memory across sessions. "
            "Target 'memory' for agent knowledge/notes, 'user' for user preferences/profile. "
            "Keep entries concise, high-signal, and consolidate when approaching limits."
        ),
    )
    def memory(
        target: Literal["memory", "user"],
        action: Literal["add", "replace", "remove"],
        content: str | None = None,
        old_text: str | None = None,
        new_content: str | None = None,
    ) -> str:
        """执行记忆的增删改操作。"""
        if action == "add":
            if not content:
                raise ValueError("`content` is required when action is 'add'.")
            return store.add(target, content)
        if action == "replace":
            if not old_text:
                raise ValueError("`old_text` is required when action is 'replace'.")
            effective_new = new_content or content
            if not effective_new:
                raise ValueError("`new_content` is required when action is 'replace'.")
            return store.replace(target, old_text, effective_new)
        if action == "remove":
            if not old_text:
                raise ValueError("`old_text` is required when action is 'remove'.")
            return store.remove(target, old_text)
        raise ValueError(
            f"Unknown action '{action}'. Must be 'add', 'replace', or 'remove'."
        )

    return memory
