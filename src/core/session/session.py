# pyright: reportUnusedCallResult=false, reportAttributeAccessIssue=false
"""用 JSONL 保存会话树。回退只切换当前节点，后续消息从该节点分支。"""

from __future__ import annotations

import hashlib
import os
import tempfile
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import datetime
from itertools import chain
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

from core.paths import workspace_from_session_path
from llm import Message, MessageContent

from .entries import (
    CompactionEntry,
    LeafEntry,
    MessageEntry,
    SessionEntry,
    SessionHeaderEntry,
    SessionInfoEntry,
)
from .jsonl import entry_from_json_line, entry_to_json_line
from .state import SessionState
from .storage import JsonlSessionStorage, _session_file_lock
from .tree import path_to_entry


class SessionConflictError(RuntimeError):
    """会话文件自上次读取后已被修改，需重新加载后再写入。"""


_UNSET: Any = object()


class SessionTree:
    """按 ID 索引会话条目，分别记录根节点和当前节点。"""

    def __init__(self) -> None:
        self.entries: dict[str, SessionEntry] = {}
        self.current_id: str | None = None
        self.root_id: str | None = None

    def add_entry(
        self,
        role: str,
        content: MessageContent,
        parent_id: str | None = None,
        **metadata: Any,
    ) -> MessageEntry:
        """默认追加到当前节点下，首个条目成为根节点。"""
        if parent_id is None:
            parent_id = self.current_id
        entry = MessageEntry(
            id=uuid4().hex[:8],
            parent_id=parent_id,
            message=Message(
                role=cast(Any, role),
                content=content,
                metadata=metadata or None,
            ),
        )
        self.entries[entry.id] = entry
        self.current_id = entry.id
        if self.root_id is None:
            self.root_id = entry.id
        return entry

    def get_current_path(self) -> list[SessionEntry]:
        """返回根到当前节点的路径，空树返回空列表。"""
        if self.current_id is None:
            return []
        return self.get_path_to_entry(self.current_id)

    def get_path_to_entry(self, entry_id: str) -> list[SessionEntry]:
        """返回根到指定节点的路径，节点不存在时抛出 ValueError。"""
        if entry_id not in self.entries:
            raise ValueError(f"Entry {entry_id} not found")
        try:
            return path_to_entry(self.entries, entry_id)
        except Exception as exc:
            raise ValueError(str(exc)) from exc

    def rewind(self, entry_id: str) -> None:
        """移动当前指针，保留原分支。"""
        if entry_id not in self.entries:
            raise ValueError(f"Entry {entry_id} not found")
        self.current_id = entry_id

    @classmethod
    def from_jsonl_iter(cls, lines: Iterable[str]) -> SessionTree:
        """按行重建会话树。分支切换记录改变当前指针，压缩记录保留指针原位。"""
        tree = cls()
        for idx, line in enumerate(
            lines, start=2
        ):  # start=2 因为 line 1 是 session_info
            line = line.strip()
            if not line:
                continue
            try:
                entry = entry_from_json_line(line)
            except Exception as exc:
                raise ValueError(f"Corrupted entry at line {idx}: {exc}") from exc
            if isinstance(entry, LeafEntry):
                if entry.leaf_id in tree.entries:
                    tree.current_id = entry.leaf_id
                continue
            tree.entries[entry.id] = entry
            if isinstance(entry, CompactionEntry):
                continue
            tree.current_id = entry.id
            if tree.root_id is None:
                tree.root_id = entry.id
        return tree


class Session:
    """会话文件首行保存元数据，后续各行保存树节点和分支切换记录。"""

    def __init__(
        self,
        *,
        path: Path,
        cwd: str | None = None,
        metadata: dict | None = None,
        workspace: Path | str | None = None,
    ):
        """创建会话对象，推迟到首次保存时建文件。"""
        self.path = Path(path).resolve()
        self.id = f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid4().hex[:8]}"
        self.created_at = datetime.now().isoformat()
        workspace_path = workspace if workspace is not None else cwd
        self.workspace = (
            Path(workspace_path).resolve() if workspace_path else workspace_from_session_path(self.path)
        )
        self.cwd = str(cwd) if cwd else str(self.workspace)
        self.tree = SessionTree()
        self.compaction_floor: str | None = None
        self.metadata = (
            metadata or {}
        )  # 子代理类型和父会话 ID 等信息随文件头保存。
        self._revision: bytes | None = None
        self._file_lock = _session_file_lock(self.path)
        self._storage: JsonlSessionStorage | None = None

    @classmethod
    def load(cls, path: Path, *, workspace: Path | str | None = None) -> Session:
        """从文件重建会话树。允许忽略未写完的尾行，文件头或中间条目损坏时抛出异常。"""
        path = Path(path).resolve()
        try:
            data = path.read_bytes()
            lines = [line.decode("utf-8") for line in data.splitlines()]
        except (OSError, UnicodeError) as exc:
            raise ValueError(f"Failed to read session file {path}: {exc}") from exc
        if not lines:
            raise ValueError(f"Session file {path} is empty")

        try:
            first_entry = entry_from_json_line(lines[0])
        except Exception as exc:
            raise ValueError(
                f"Session file {path}: invalid header/info: {exc}"
            ) from exc

        if not isinstance(first_entry, (SessionInfoEntry, SessionHeaderEntry)):
            raise ValueError(
                f"Session file {path}: line 1 must be a valid SessionHeaderEntry or SessionInfoEntry"
            )

        tree_lines = [line for line in lines[1:] if line.strip()]
        if tree_lines:
            try:
                entry_from_json_line(tree_lines[-1])
            except Exception:
                tree_lines = tree_lines[:-1]

        meta = dict(getattr(first_entry, "metadata", {}) or {})
        snapshot_entries = meta.get("snapshot_entries")
        if not isinstance(snapshot_entries, int) or snapshot_entries < 0:
            snapshot_entries = None

        tree = SessionTree()
        saw_leaf_entry = False
        replayed_compaction_floor: str | None = None
        for offset, line in enumerate(tree_lines):
            idx = offset + 2
            if offset == snapshot_entries:
                cur = meta.get("current_id")
                if isinstance(cur, str) and cur in tree.entries:
                    tree.current_id = cur
            try:
                entry = entry_from_json_line(line)
            except Exception as exc:
                raise ValueError(f"Corrupted entry at line {idx}: {exc}") from exc
            if isinstance(entry, LeafEntry):
                saw_leaf_entry = True
                if entry.leaf_id in tree.entries:
                    tree.current_id = entry.leaf_id
                continue
            tree.entries[entry.id] = entry
            if isinstance(entry, CompactionEntry):
                if entry.parent_id is not None:
                    replayed_compaction_floor = entry.parent_id
                continue
            tree.current_id = entry.id
            if tree.root_id is None:
                tree.root_id = entry.id

        if getattr(first_entry, "name", None):
            meta["name"] = first_entry.name
        if getattr(first_entry, "title", None):
            meta["title"] = first_entry.title
        if getattr(first_entry, "parent_session", None):
            meta["parent_session"] = first_entry.parent_session
            meta["parent_session_path"] = first_entry.parent_session
        for e in tree.entries.values():
            if isinstance(e, SessionInfoEntry):
                sub_name = getattr(e, "name", None) or getattr(e, "title", None)
                if sub_name:
                    meta["name"] = sub_name
                    meta["title"] = sub_name

        appended_after_snapshot = (
            snapshot_entries is not None and len(tree_lines) > snapshot_entries
        ) or saw_leaf_entry

        # 仅在快照后没有追加记录时采用文件头的指针。旧格式则以有无分支切换记录判断。
        if (snapshot_entries is not None and len(tree_lines) <= snapshot_entries) or (
            snapshot_entries is None and not saw_leaf_entry
        ):
            cur = meta.get("current_id")
            if isinstance(cur, str) and cur in tree.entries:
                tree.current_id = cur
        root = meta.get("root_id")
        if isinstance(root, str) and root in tree.entries:
            tree.root_id = root

        # 文件头的 cwd 记录原运行目录。会话迁移后，本地状态应跟随指定工作区或文件当前位置。
        session = cls(
            path=path,
            cwd=first_entry.cwd,
            workspace=workspace if workspace is not None else workspace_from_session_path(path),
        )
        session.id = first_entry.id
        session.created_at = (
            datetime.fromtimestamp(first_entry.created_at).isoformat()
            if first_entry.created_at
            else datetime.now().isoformat()
        )
        session.tree = tree
        if appended_after_snapshot and replayed_compaction_floor is not None:
            session.compaction_floor = replayed_compaction_floor
        else:
            session.compaction_floor = meta.get("compaction_floor") or replayed_compaction_floor
        session.metadata = {
            k: v
            for k, v in meta.items()
            if k not in ("current_id", "root_id", "compaction_floor", "snapshot_entries")
        }
        session._revision = hashlib.sha256(data).digest()
        return session

    def add_message(
        self,
        role: str,
        content: MessageContent,
        parent_id: str | None = None,
        **metadata: Any,
    ) -> MessageEntry:
        """将消息追加到当前分支，首次保存时一并写入会话头。"""
        with self._edit() as appended:
            entry = self.tree.add_entry(role, content, parent_id, **metadata)
            entry.message = self._hydrate_message_images(entry.message)
            appended.append(entry)
        return entry

    def _hydrate_message_images(self, message: Message) -> Message:
        """根据图片引用从会话资源目录读回 Base64 数据。"""
        if not isinstance(message.content, list):
            return message
        has_hydrated = False
        hydrated_blocks = []
        for part in message.content:
            if part["type"] == "image" and (asset_path := part.get("asset_path")):
                hydrated = part.copy()
                del hydrated["asset_path"]
                if not hydrated.get("data"):
                    from .assets import load_image_asset

                    hydrated["data"] = load_image_asset(self.path.parent, asset_path)
                part = hydrated
                has_hydrated = True
            hydrated_blocks.append(part)
        if has_hydrated:
            return message.model_copy(update={"content": hydrated_blocks})
        return message

    def get_current_path_messages(self, hydrate_images: bool = True) -> list[Message]:
        """只返回当前分支的对话消息，默认从磁盘加载图片内容。"""
        return self._messages_from(self.tree.get_current_path(), hydrate_images=hydrate_images)

    def get_current_path_message_entries(self, hydrate_images: bool = False) -> list[MessageEntry]:
        """保留消息的节点 ID、父节点和时间戳，默认不加载图片。"""
        entries = [entry for entry in self.tree.get_current_path() if isinstance(entry, MessageEntry)]
        if not hydrate_images:
            return entries
        result: list[MessageEntry] = []
        for entry in entries:
            hydrated = self._hydrate_message_images(entry.message)
            result.append(entry.model_copy(update={"message": hydrated}) if hydrated is not entry.message else entry)
        return result

    def list_branch_leaves(self) -> list[dict[str, Any]]:
        """列出各分支的叶节点，便于找回回退前的分支。"""
        msg_entries = {eid: e for eid, e in self.tree.entries.items() if isinstance(e, MessageEntry)}
        if not msg_entries:
            return []
        parent_ids = {e.parent_id for e in msg_entries.values() if e.parent_id in msg_entries}
        leaf_ids = [eid for eid in msg_entries if eid not in parent_ids]
        if self.tree.current_id in msg_entries and self.tree.current_id not in leaf_ids:
            leaf_ids.append(self.tree.current_id)

        branches: list[dict[str, Any]] = []
        for lid in leaf_ids:
            path = [e for e in self.tree.get_path_to_entry(lid) if isinstance(e, MessageEntry)]
            last = path[-1]
            preview = last.message.text_content.strip().replace("\n", " ")[:80]
            branches.append(
                {
                    "leaf_id": lid,
                    "is_current": lid == self.tree.current_id,
                    "message_count": len(path),
                    "last_role": last.message.role,
                    "preview": preview,
                    "timestamp": getattr(last, "timestamp", None),
                }
            )
        branches.sort(key=lambda b: (not b["is_current"], -(b["timestamp"] or 0.0)))
        return branches

    def _messages_from(
        self, entries: Iterable[SessionEntry], *, hydrate_images: bool = True
    ) -> list[Message]:
        raw_msgs = [entry.message for entry in entries if isinstance(entry, MessageEntry)]
        if not hydrate_images:
            return raw_msgs
        return [self._hydrate_message_images(m) for m in raw_msgs]

    def add_summary_cache(
        self,
        summary: str,
        *,
        covered_count: int,
        retained_tail: list[dict],
        tokens_before: int,
        tokens_after: int | None = None,
        summarized_count: int | None = None,
        summary_usage: dict | None = None,
        summary_model: str | None = None,
        duration_ms: int | None = None,
    ) -> None:
        """保存摘要并更新回退下限，保持当前对话节点不变。"""
        metadata: dict[str, Any] = {
            "retained_tail": retained_tail,
            "covered_count": covered_count,
            "tokens_before": tokens_before,
        }
        if tokens_after is not None:
            metadata["tokens_after"] = tokens_after
        if summarized_count is not None:
            metadata["summarized_count"] = summarized_count
        if summary_usage is not None:
            metadata["summary_usage"] = summary_usage
        if summary_model is not None:
            metadata["summary_model"] = summary_model
        if duration_ms is not None:
            metadata["duration_ms"] = duration_ms
        entry = CompactionEntry(
            summary=summary,
            replaces_entry_ids=[],
            metadata=metadata,
        )
        with self._edit() as appended:
            entry.parent_id = self.tree.current_id
            self.tree.entries[entry.id] = entry
            self.compaction_floor = self.tree.current_id
            appended.append(entry)

    def get_full_history_messages(self) -> list[Message]:
        """返回当前分支未经压缩的完整对话。"""
        return self.get_current_path_messages()

    def get_latest_compaction_info(self) -> dict[str, Any] | None:
        """返回当前分支最近一次压缩的统计信息，未压缩时返回 None。"""
        by_parent = {
            entry.parent_id: entry
            for entry in self.tree.entries.values()
            if isinstance(entry, CompactionEntry)
        }
        latest = next(
            (by_parent[e.id] for e in reversed(self.tree.get_current_path()) if e.id in by_parent),
            by_parent.get(None),
        )
        if latest is None:
            return None
        md = latest.metadata or {}
        try:
            covered_count = int(md.get("covered_count", 0))
        except (ValueError, TypeError):
            covered_count = 0
        return {
            "entry_id": latest.id,
            "parent_id": latest.parent_id,
            "tokens_before": md.get("tokens_before"),
            "tokens_after": md.get("tokens_after"),
            "summarized_count": md.get("summarized_count"),
            "covered_count": covered_count,
            "summary_usage": md.get("summary_usage"),
            "summary_model": md.get("summary_model"),
            "duration_ms": md.get("duration_ms"),
            "timestamp": getattr(latest, "timestamp", None),
        }

    def get_latest_compaction_cache(self) -> dict | None:
        """读取当前分支最近一次压缩的摘要、覆盖范围和保留尾部。"""
        # 同一节点可能多次手动压缩。按追加顺序保留最后一条，再从当前叶子向根查找。
        by_parent = {
            entry.parent_id: entry
            for entry in self.tree.entries.values()
            if isinstance(entry, CompactionEntry)
        }
        latest = next(
            (by_parent[e.id] for e in reversed(self.tree.get_current_path()) if e.id in by_parent),
            by_parent.get(None),
        )
        if latest is None:
            return None
        md = latest.metadata
        try:
            covered_count = int(md.get("covered_count", 0))
        except (ValueError, TypeError):
            covered_count = 0
        return {
            "summary": latest.summary,
            "covered_count": covered_count,
            "retained_tail": [
                self._hydrate_message_images(Message.model_validate(message)).model_dump()
                for message in md.get("retained_tail", [])
            ],
        }

    def rewind(self, entry_id: str) -> None:
        """追加分支切换记录，目标必须位于压缩下限或其后代节点。"""
        with self._edit() as appended:
            if self.compaction_floor is not None and not self._after_floor(entry_id):
                raise ValueError(
                    f"Cannot rewind past compaction floor {self.compaction_floor}: "
                    f"entry {entry_id} is prior to compacted history"
                )
            self.tree.rewind(entry_id)
            appended.append(LeafEntry(parent_id=entry_id, leaf_id=entry_id))

    def _after_floor(self, entry_id: str) -> bool:
        """检查目标节点是否为压缩下限节点或其后代。"""
        if entry_id == self.compaction_floor:
            return True
        cur = self.tree.entries.get(entry_id)
        while cur is not None and cur.parent_id is not None:
            if cur.parent_id == self.compaction_floor:
                return True
            cur = self.tree.entries.get(cur.parent_id)
        return False

    def save(self) -> None:
        """原子保存会话，磁盘版本冲突时要求重新加载。"""
        with self._edit():
            pass

    @property
    def name(self) -> str | None:
        val = self.metadata.get("name") or self.metadata.get("title")
        return val if isinstance(val, str) and val.strip() else None

    @property
    def pinned(self) -> bool:
        return bool(self.metadata.get("pinned", False))

    @property
    def archived(self) -> bool:
        return bool(self.metadata.get("archived", False))

    @property
    def manual_title(self) -> bool:
        return bool(self.metadata.get("manual_title", False))

    def set_name(self, name: str | None, *, manual: bool = True) -> str | None:
        """设置或清除会话名称（原子更新首行快照）。manual=False 时绝不覆盖手动标题。"""
        cleaned = name.strip() if isinstance(name, str) else ""
        normalized = cleaned or None
        if not manual and (self.manual_title or self.name):
            return self.name
        with self._edit():
            if normalized is None:
                self.metadata.pop("name", None)
                self.metadata.pop("title", None)
                if manual:
                    self.metadata["manual_title"] = False
            else:
                self.metadata["name"] = normalized
                self.metadata["title"] = normalized
                self.metadata["manual_title"] = bool(manual)
        return normalized

    def update_organization(
        self,
        *,
        name: Any = _UNSET,
        pinned: bool | None = None,
        archived: bool | None = None,
        manual: bool = True,
    ) -> dict[str, Any]:
        """原子更新会话标题、置顶与归档状态。"""
        with self._edit():
            if name is not _UNSET:
                cleaned = name.strip() if isinstance(name, str) else ""
                normalized = cleaned or None
                if manual or not (self.manual_title or self.name):
                    if normalized is None:
                        self.metadata.pop("name", None)
                        self.metadata.pop("title", None)
                        if manual:
                            self.metadata["manual_title"] = False
                    else:
                        self.metadata["name"] = normalized
                        self.metadata["title"] = normalized
                        self.metadata["manual_title"] = bool(manual)
            if pinned is not None:
                self.metadata["pinned"] = bool(pinned)
            if archived is not None:
                self.metadata["archived"] = bool(archived)
        return {
            "name": self.name,
            "pinned": self.pinned,
            "archived": self.archived,
            "manual_title": self.manual_title,
        }

    @contextmanager
    def _edit(self) -> Iterator[list[SessionEntry]]:
        """持锁核对磁盘版本并提交修改。发生异常时恢复内存中的树、分支指针和元数据。"""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._file_lock:
            hasher = hashlib.sha256()
            ends_with_newline = True
            file_exists = False
            try:
                with self.path.open("rb") as current:
                    file_exists = True
                    last_byte = b""
                    while chunk := current.read(65536):
                        hasher.update(chunk)
                        last_byte = chunk[-1:]
                    if last_byte:
                        ends_with_newline = last_byte == b"\n"
                revision: bytes | None = hasher.digest()
            except FileNotFoundError:
                revision = None
            # 文件锁只能串行化写入，还需防止较早加载的实例覆盖其他实例的提交。
            if revision != self._revision:
                raise SessionConflictError(
                    f"Session changed on disk. Reopen it before saving: {self.path}"
                )

            tree = self.tree
            entries = tree.entries.copy()
            current_id, root_id = tree.current_id, tree.root_id
            compaction_floor, cwd = self.compaction_floor, self.cwd
            metadata = self.metadata.copy()
            appended: list[SessionEntry] = []
            try:
                yield appended
                if file_exists and self._revision is not None and appended:
                    self._append_entries(
                        appended, hasher=hasher, needs_leading_newline=not ends_with_newline
                    )
                else:
                    self._write_snapshot()
            except BaseException:
                self.tree = tree
                tree.entries.clear()
                tree.entries.update(entries)
                tree.current_id, tree.root_id = current_id, root_id
                self.compaction_floor, self.cwd = compaction_floor, cwd
                self.metadata.clear()
                self.metadata.update(metadata)
                raise

    def _append_entries(
        self,
        entries: list[SessionEntry],
        *,
        hasher: Any,
        needs_leading_newline: bool = False,
    ) -> None:
        """先序列化整批条目再追加，写入并同步到磁盘后才更新版本指纹。"""
        chunks: list[bytes] = []
        if needs_leading_newline:
            chunks.append(b"\n")
        for entry in entries:
            record = entry_to_json_line(entry, assets_dir=self.path.parent)
            chunks.append((record + "\n").encode("utf-8"))
        payload = b"".join(chunks)
        with self.path.open("ab") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        hasher.update(payload)
        self._revision = hasher.digest()

    def _write_snapshot(self) -> None:
        meta = dict(self.metadata)
        meta["current_id"] = self.tree.current_id
        meta["root_id"] = self.tree.root_id
        meta["compaction_floor"] = self.compaction_floor
        meta["snapshot_entries"] = len(self.tree.entries)

        created_at_val: float | None = None
        try:
            if isinstance(self.created_at, str):
                created_at_val = datetime.fromisoformat(self.created_at).timestamp()
            elif isinstance(self.created_at, (int, float)):
                created_at_val = float(self.created_at)
        except Exception:
            created_at_val = None

        name_val = meta.get("name") or meta.get("title")
        info_entry = SessionInfoEntry(
            id=self.id,
            cwd=self.cwd,
            name=name_val,
            created_at=created_at_val,
            metadata=meta,
        )

        digest = hashlib.sha256()
        temp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=self.path.parent,
                prefix=f".{self.path.name}.",
                suffix=".tmp",
                delete=False,
            ) as f:
                temp_path = Path(f.name)
                for entry in chain((info_entry,), self.tree.entries.values()):
                    record = entry_to_json_line(entry, assets_dir=self.path.parent)
                    line = (record + "\n").encode("utf-8")
                    f.write(line)
                    digest.update(line)
                f.flush()
                os.fsync(f.fileno())
            # Windows 上未共享删除权限的读句柄会暂时阻止文件替换。
            for delay in (0.02, 0.04, 0.08, None):
                try:
                    os.replace(temp_path, self.path)
                    break
                except PermissionError as exc:
                    if delay is None or getattr(exc, "winerror", None) not in (5, 32):
                        raise
                    time.sleep(delay)
            self._revision = digest.digest()
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)

    def append_entry(self, entry: SessionEntry) -> None:
        """追加会话条目，文件头变化时重写快照。"""
        with self._edit() as appended:
            is_info = isinstance(entry, SessionInfoEntry)
            if is_info:
                name_val = entry.name or entry.title
                if name_val:
                    self.metadata["name"] = name_val
                    self.metadata["title"] = name_val
                if entry.cwd:
                    self.cwd = entry.cwd
            if entry.parent_id is None and self.tree.current_id is not None:
                entry.parent_id = self.tree.current_id
            self.tree.entries[entry.id] = entry
            if self.tree.root_id is None:
                self.tree.root_id = entry.id
            self.tree.current_id = entry.id
            if not is_info:
                appended.append(entry)

    def reset(self) -> None:
        """清空所有分支并重写会话文件。"""
        with self._edit():
            self.tree = SessionTree()
            self.compaction_floor = None

    def fork(self, entry_id: str, new_path: Path | None = None) -> Session:
        """复制从根到指定节点的路径，为新会话分配独立的 ID 和文件。"""
        if entry_id not in self.tree.entries:
            raise ValueError(f"Entry {entry_id} not found")
        if new_path is None:
            sid = f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid4().hex[:8]}"
            new_path = self.path.parent / f"{sid}.jsonl"
        messages = self._messages_from(self.tree.get_path_to_entry(entry_id))
        new_session = Session(
            path=new_path, cwd=self.cwd, metadata=dict(self.metadata), workspace=self.workspace
        )
        with new_session._edit():
            for message in messages:
                entry = new_session.tree.add_entry(
                    message.role, message.content, **(message.metadata or {})
                )
                entry.message = new_session._hydrate_message_images(entry.message)
        return new_session

    @property
    def storage(self) -> JsonlSessionStorage:
        """底层只追加存储对象。"""
        if self._storage is None:
            self._storage = JsonlSessionStorage(self.path)
        return self._storage

    def get_state(self) -> SessionState:
        """重建根到当前节点的会话状态。"""
        return SessionState(
            messages=tuple(self.get_current_path_messages()),
            active_leaf_id=self.tree.current_id,
        )
