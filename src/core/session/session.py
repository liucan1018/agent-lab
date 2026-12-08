# pyright: reportUnusedCallResult=false, reportAttributeAccessIssue=false
"""Session 管理：树结构会话 + JSONL 文件持久化（纯正 Tau 只追加多态体系，配 my-agent-llm Message）。

一个会话 = 一棵树（entry 带 id/parent_id）+ current_id 指针。rewind = 移动指针、
旧分支保留。文件格式为纯粹的 SessionEntry 流：第 1 行是 SessionInfoEntry，后续每行为 MessageEntry/CompactionEntry 等。
"""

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
    """The session has changed on disk since this instance read it."""


class SessionTree:
    """树：entries（id→entry）+ current_id 指针 + root_id。"""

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
        """追加到 current 下（或指定 parent）。首个 entry 成为根。"""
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
        """根 → current 的路径（Agent 上下文用）。空树返回 []。"""
        if self.current_id is None:
            return []
        return self.get_path_to_entry(self.current_id)

    def get_path_to_entry(self, entry_id: str) -> list[SessionEntry]:
        """根 → entry_id 的路径（fork 用）。不存在抛 ValueError。"""
        if entry_id not in self.entries:
            raise ValueError(f"Entry {entry_id} not found")
        try:
            return path_to_entry(self.entries, entry_id)
        except Exception as exc:
            raise ValueError(str(exc)) from exc

    def rewind(self, entry_id: str) -> None:
        """移动 current 指针到已有节点；新 entry 将在其下追加（长新枝）。不存在抛 ValueError。"""
        if entry_id not in self.entries:
            raise ValueError(f"Entry {entry_id} not found")
        self.current_id = entry_id

    @classmethod
    def from_jsonl_iter(cls, lines: Iterable[str]) -> SessionTree:
        """从迭代器恢复树（支持 LeafEntry 指针跳转与 CompactionEntry 不移动 current_id）。
        中途某行损坏抛 ValueError（带行号），尾行由 load 处理。"""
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
    """一个会话 = 树 + 路径 + JSONL 文件（纯正 Tau 多态 SessionEntry 流）。

    文件第 1 行是 SessionInfoEntry，后续每行是一个多态 SessionEntry。
    """

    def __init__(
        self,
        *,
        path: Path,
        cwd: str | None = None,
        metadata: dict | None = None,
        workspace: Path | str | None = None,
    ):
        """新建会话（纯对话，不含 system）。不立即写文件。"""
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
        )  # 额外元数据（子代理：agent_type/parent_session_id），进 SessionInfoEntry
        self._revision: bytes | None = None
        self._file_lock = _session_file_lock(self.path)
        self._storage: JsonlSessionStorage | None = None

    @classmethod
    def load(cls, path: Path, *, workspace: Path | str | None = None) -> Session:
        """从 JSONL 文件恢复整棵树。首行非 SessionInfoEntry → ValueError；
        非尾行损坏 → ValueError（带行号）；尾行撕裂 → 丢弃该行（宽容兜底）。"""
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
        has_snapshot_count = isinstance(snapshot_entries, int) and snapshot_entries >= 0

        tree = SessionTree()
        saw_leaf_entry = False
        replayed_compaction_floor: str | None = None
        for offset, line in enumerate(tree_lines):
            idx = offset + 2
            if has_snapshot_count and offset == snapshot_entries:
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
            has_snapshot_count and len(tree_lines) > snapshot_entries
        ) or saw_leaf_entry

        # 快照尾部恰好等于 snapshot_entries 或旧版无 snapshot_entries 的全量快照文件：
        # 以首行 metadata["current_id"] 恢复当前分支指针。
        if (has_snapshot_count and len(tree_lines) <= snapshot_entries) or (
            not has_snapshot_count and not saw_leaf_entry
        ):
            cur = meta.get("current_id")
            if isinstance(cur, str) and cur in tree.entries:
                tree.current_id = cur
        root = meta.get("root_id")
        if isinstance(root, str) and root in tree.entries:
            tree.root_id = root

        # The persisted cwd describes the original run. Bind local state to a
        # workspace chosen by the caller or to the session's current location.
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
        """加到树并 O(1) 追加落盘（首次建文件时原子写入头节点）。"""
        with self._edit() as appended:
            entry = self.tree.add_entry(role, content, parent_id, **metadata)
            entry.message = self._hydrate_message_images(entry.message)
            appended.append(entry)
        return entry

    def _hydrate_message_images(self, message: Message) -> Message:
        """从磁盘资产目录透明水合图片的 Base64 数据并还原为规范格式。"""
        if not isinstance(message.content, list):
            return message
        has_hydrated = False
        hydrated_blocks = []
        for part in message.content:
            if part["type"] == "image" and part.get("asset_path"):
                hydrated = dict(part)
                asset_path = hydrated.pop("asset_path")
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
        """当前路径上的纯对话消息列表（自动排除非 MessageEntry 节点）。

        hydrate_images=True 时自动从会话资产目录水合图片 Base64 数据，确保送给 LLM Provider 时具备完整视觉内容。
        """
        return self._messages_from(self.tree.get_current_path(), hydrate_images=hydrate_images)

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
        summary_usage: dict | None = None,
        summary_model: str | None = None,
    ) -> None:
        """写一条 CompactionEntry（不动 current_id）+ 更新 compaction_floor。"""
        metadata: dict[str, Any] = {
            "retained_tail": retained_tail,
            "covered_count": covered_count,
            "tokens_before": tokens_before,
        }
        if summary_usage is not None:
            metadata["summary_usage"] = summary_usage
        if summary_model is not None:
            metadata["summary_model"] = summary_model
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
        """完整对话历史（等同于 get_current_path_messages，排除非 MessageEntry 节点）。"""
        return self.get_current_path_messages()

    def get_latest_compaction_cache(self) -> dict | None:
        """当前分支上最新一条 CompactionEntry → {summary, covered_count, retained_tail}；无则 None。"""
        current_path_ids = {e.id for e in self.tree.get_current_path()}
        cache_entries = [
            e
            for e in self.tree.entries.values()
            if (isinstance(e, CompactionEntry) or getattr(e, "type", None) == "compaction")
            and (e.parent_id is None or e.parent_id in current_path_ids)
        ]
        if not cache_entries:
            return None
        latest = max(
            cache_entries, key=lambda e: len(self.tree.get_path_to_entry(e.id))
        )
        md = getattr(latest, "metadata", {}) or {}
        try:
            covered_count = int(md.get("covered_count", 0))
        except (ValueError, TypeError):
            covered_count = 0
        summary_text = (
            latest.summary
            if isinstance(latest, CompactionEntry)
            else getattr(latest, "summary", "")
        )
        return {
            "summary": summary_text,
            "covered_count": covered_count,
            "retained_tail": [
                self._hydrate_message_images(Message.model_validate(message)).model_dump()
                for message in md.get("retained_tail", [])
            ],
        }

    def rewind(self, entry_id: str) -> None:
        """移动 current 指针（旧分支保留）并追加 LeafEntry 落盘。压缩后只能回 floor（含）之后，否则 ValueError。"""
        with self._edit() as appended:
            if self.compaction_floor is not None and not self._after_floor(entry_id):
                raise ValueError(
                    f"Cannot rewind past compaction floor {self.compaction_floor}: "
                    f"entry {entry_id} is prior to compacted history"
                )
            self.tree.rewind(entry_id)
            appended.append(LeafEntry(parent_id=entry_id, leaf_id=entry_id))

    def _after_floor(self, entry_id: str) -> bool:
        """entry_id 是否在 compaction_floor（含）之后长出的节点：等于 floor，或沿 parent 链能走到 floor。"""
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

    def set_name(self, name: str | None) -> str | None:
        """设置或清除会话自定义名称（原子更新首行快照）。"""
        cleaned = name.strip() if isinstance(name, str) else ""
        normalized = cleaned or None
        with self._edit():
            if normalized is None:
                self.metadata.pop("name", None)
                self.metadata.pop("title", None)
            else:
                self.metadata["name"] = normalized
                self.metadata["title"] = normalized
        return normalized

    @contextmanager
    def _edit(self) -> Iterator[list[SessionEntry]]:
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
        """O(1) 增量追加新条目至 JSONL 末尾（先内存序列化防半写，再 append + fsync）。"""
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
            title=name_val,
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
            # A Windows reader can briefly prevent replacement by opening without delete sharing.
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
        """追加一条任意多态 SessionEntry（普通条目 O(1) 追加，头信息变更重写快照）。"""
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
        """清空树 + 原子重写（纯对话，不含 system）。唯一破坏性操作。"""
        with self._edit():
            self.tree = SessionTree()
            self.compaction_floor = None

    def fork(self, entry_id: str, new_path: Path | None = None) -> Session:
        """从某 entry 分叉为新会话：复制根到 entry 的路径为新会话（新 id/路径，独立演化）。"""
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
        """获取从根到当前 current_id 的 SessionState 状态快照。"""
        return SessionState(
            messages=tuple(self.get_current_path_messages()),
            active_leaf_id=self.tree.current_id,
        )
