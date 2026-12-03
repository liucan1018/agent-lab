# pyright: reportUnusedCallResult=false, reportAttributeAccessIssue=false
"""会话仓库：root 目录下 create / list / open / delete（pig-mono SessionManager 的裁剪版）。"""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel

from core.paths import LEGACY_STATE_DIR, WORKSPACE_STATE_DIR

from .session import Session, SessionConflictError
from .storage import _session_file_lock


class SessionMeta(BaseModel):
    """会话元信息（list() 用）。"""

    id: str
    path: Path
    created_at: str
    entries: int


class SessionStore:
    """会话仓库：一个会话一个 <workspace/root>/<id>.jsonl 文件（pig-mono 式 workspace 隔离）。"""

    def __init__(
        self,
        root: str | Path | None = None,
        workspace: str | Path | None = None,
    ):
        """新会话默认写入工作区的 .agent-lab/sessions，并可打开旧目录的会话。"""
        self.workspace = Path(workspace).resolve() if workspace is not None else Path.cwd()
        root_path = Path(root) if root is not None else Path(WORKSPACE_STATE_DIR) / "sessions"
        self.root = (self.workspace / root_path).resolve()
        self._read_roots = [self.root]
        if root is None:
            legacy = (self.workspace / LEGACY_STATE_DIR / "sessions").resolve()
            if legacy != self.root:
                self._read_roots.append(legacy)

    def _session_files(self) -> Iterator[Path]:
        for root in self._read_roots:
            for path in root.glob("*.jsonl"):
                if not path.is_symlink() and path.is_file():
                    yield path

    def create(self) -> Session:
        """新会话：写 <root>/<id>.jsonl（不含 system）。Session.cwd = workspace。"""
        self.root.mkdir(parents=True, exist_ok=True)
        while True:
            sid = f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid4().hex[:8]}"
            path = self.root / f"{sid}.jsonl"
            if not path.exists():
                session = Session(path=path, workspace=self.workspace)
                session.id = sid
                try:
                    session.save()
                except SessionConflictError:
                    continue
                return session

    def list(self) -> list[SessionMeta]:
        """全部会话，按 created_at 倒序（新→旧）。损坏/缺字段文件跳过。"""
        metas: list[SessionMeta] = []
        for f in self._session_files():
            try:
                with open(f, encoding="utf-8") as fh:
                    first_line = fh.readline()
                    if not first_line:
                        continue
                    header = json.loads(first_line)
                    entries = sum(1 for _ in fh)
                if not isinstance(header, dict):
                    continue
                sid = header.get("id")
                created_at = header.get("createdAt") or header.get("created_at")
                if not isinstance(sid, str) or not sid or created_at is None:
                    continue
                metas.append(
                    SessionMeta(
                        id=sid,
                        path=f,
                        created_at=str(created_at),
                        entries=entries,
                    )
                )
            except (ValueError, OSError):
                continue
        def _sort_key(meta: SessionMeta) -> tuple[int, float, str]:
            try:
                return (1, float(meta.created_at), meta.created_at)
            except ValueError:
                return (0, 0.0, meta.created_at)

        metas.sort(key=_sort_key, reverse=True)
        return metas

    def _resolve(self, id_or_prefix: str) -> Path:
        """全 id 或唯一前缀 → 文件路径；未找到/歧义 → ValueError。"""
        if not id_or_prefix.strip():
            raise ValueError("A session ID or nonempty prefix is required")

        matches: list[Path] = []
        for f in self._session_files():
            try:
                with open(f, encoding="utf-8") as fh:
                    header = json.loads(fh.readline())
                sid = header.get("id") if isinstance(header, dict) else None
                if isinstance(sid, str) and sid.startswith(id_or_prefix):
                    matches.append(f)
            except (ValueError, OSError):
                continue
        if not matches:
            raise ValueError(f"Session not found: {id_or_prefix}")
        if len(matches) > 1:
            raise ValueError(f"Ambiguous session prefix {id_or_prefix!r}: candidates {[m.stem for m in matches]}")
        return matches[0]

    def open(self, id_or_prefix: str) -> Session:
        """按 id 或唯一前缀打开会话（恢复整棵树）。"""
        return Session.load(self._resolve(id_or_prefix), workspace=self.workspace)

    def delete(self, id_or_prefix: str) -> None:
        """删除会话文件。未找到 → ValueError。"""
        path = self._resolve(id_or_prefix)
        with _session_file_lock(path):
            path.unlink()

    def fork(self, id_or_prefix: str, entry_id: str) -> Session:
        """从某会话 entry 分叉：复制根→entry 路径为新会话（新 id/路径，独立演化）。"""
        src = self.open(id_or_prefix)
        new_path = self.root / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid4().hex[:8]}.jsonl"
        return src.fork(entry_id, new_path=new_path)


__all__ = [
    "SessionMeta",
    "SessionStore",
]
