"""按任务保存文件原件和最终版本，计算净差异并支持撤销。"""

from __future__ import annotations

import contextlib
import contextvars
import difflib
import hashlib
import json
import os
import shutil
import tempfile
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from llm.auth._storage import atomic_write_text

from ..tools._workspace import resolve_workspace_path, to_relative_posix

DEFAULT_RETENTION_DAYS = 7
DEFAULT_MAX_BYTES = 1024 * 1024 * 1024  # 每个项目的检查点默认共用 1 GiB 配额。
MAX_CONFLICT_PREVIEW_BYTES = 64 * 1024

TaskStatus = Literal["running", "completed", "aborted", "error", "interrupted"]
FileChangeStatus = Literal["created", "modified", "unchanged", "reverted", "kept"]
VerificationStatus = Literal["passed", "failed", "rejected", "aborted", "not_run"]


class CheckpointStorageError(RuntimeError):
    """检查点无法可靠持久化时抛出，调用方必须中止目标文件写入。"""


class CheckpointQuotaExceededError(CheckpointStorageError):
    """项目检查点存储超过上限时抛出，提示用户清理而非静默覆盖。"""


class FileModifiedExternallyError(RuntimeError):
    """文件在读取、审批或两次写入之间被外部修改时抛出。"""


@dataclass
class FileChangeRecord:
    path: str
    existed_before: bool
    before_sha256: str | None = None
    before_blob: str | None = None
    before_size: int = 0
    after_sha256: str | None = None
    after_blob: str | None = None
    after_size: int = 0
    write_count: int = 0
    additions: int = 0
    deletions: int = 0
    status: FileChangeStatus = "modified"
    reverted_at: float | None = None
    kept_at: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "existed_before": self.existed_before,
            "before_sha256": self.before_sha256,
            "before_blob": self.before_blob,
            "before_size": self.before_size,
            "after_sha256": self.after_sha256,
            "after_blob": self.after_blob,
            "after_size": self.after_size,
            "write_count": self.write_count,
            "additions": self.additions,
            "deletions": self.deletions,
            "status": self.status,
            "reverted_at": self.reverted_at,
            "kept_at": self.kept_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FileChangeRecord:
        return cls(
            path=str(data["path"]),
            existed_before=bool(data.get("existed_before", False)),
            before_sha256=data.get("before_sha256"),
            before_blob=data.get("before_blob"),
            before_size=int(data.get("before_size", 0)),
            after_sha256=data.get("after_sha256"),
            after_blob=data.get("after_blob"),
            after_size=int(data.get("after_size", 0)),
            write_count=int(data.get("write_count", 0)),
            additions=int(data.get("additions", 0)),
            deletions=int(data.get("deletions", 0)),
            status=data.get("status", "modified"),
            reverted_at=data.get("reverted_at"),
            kept_at=data.get("kept_at"),
        )


@dataclass
class VerificationRecord:
    id: str
    command: str
    status: VerificationStatus
    tool_call_id: str | None = None
    duration_ms: int | None = None
    exit_code: int | None = None
    output: str = ""
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "command": self.command,
            "status": self.status,
            "tool_call_id": self.tool_call_id,
            "duration_ms": self.duration_ms,
            "exit_code": self.exit_code,
            "output": self.output,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VerificationRecord:
        return cls(
            id=str(data.get("id") or uuid4().hex[:10]),
            command=str(data.get("command", "")),
            status=data.get("status", "not_run"),
            tool_call_id=data.get("tool_call_id"),
            duration_ms=data.get("duration_ms"),
            exit_code=data.get("exit_code"),
            output=str(data.get("output", "")),
            timestamp=float(data.get("timestamp", 0.0)),
        )


@dataclass
class TaskCheckpoint:
    task_id: str
    project_id: str
    session_id: str
    mode: str = "agent"
    approval_policy: str = "ask"
    plan_id: str | None = None
    plan_version: int | None = None
    client_request_id: str | None = None
    status: TaskStatus = "running"
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    files: dict[str, FileChangeRecord] = field(default_factory=dict)
    verifications: list[VerificationRecord] = field(default_factory=list)
    untracked_notes: list[str] = field(default_factory=list)
    usage: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "project_id": self.project_id,
            "session_id": self.session_id,
            "mode": self.mode,
            "approval_policy": self.approval_policy,
            "plan_id": self.plan_id,
            "plan_version": self.plan_version,
            "client_request_id": self.client_request_id,
            "status": self.status,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "files": {k: v.to_dict() for k, v in self.files.items()},
            "verifications": [v.to_dict() for v in self.verifications],
            "untracked_notes": list(self.untracked_notes),
            "usage": self.usage,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TaskCheckpoint:
        raw_files = data.get("files") or {}
        files = {str(k): FileChangeRecord.from_dict(v) for k, v in raw_files.items() if isinstance(v, dict)}
        verifications = [VerificationRecord.from_dict(v) for v in (data.get("verifications") or []) if isinstance(v, dict)]
        return cls(
            task_id=str(data["task_id"]),
            project_id=str(data.get("project_id", "")),
            session_id=str(data.get("session_id", "")),
            mode=str(data.get("mode", "agent")),
            approval_policy=str(data.get("approval_policy", "ask")),
            plan_id=data.get("plan_id"),
            plan_version=data.get("plan_version"),
            client_request_id=data.get("client_request_id"),
            status=data.get("status", "completed"),
            created_at=float(data.get("created_at", 0.0)),
            updated_at=float(data.get("updated_at", 0.0)),
            files=files,
            verifications=verifications,
            untracked_notes=[str(n) for n in (data.get("untracked_notes") or [])],
            usage=data.get("usage") if isinstance(data.get("usage"), dict) else None,
        )


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: Path) -> str | None:
    """计算磁盘文件的 SHA-256，文件不存在时返回 None。"""
    if not path.exists() or path.is_dir():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """原子写入原始字节（保留原始换行符、编码与 BOM，兼容 Windows 瞬态权限锁）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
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


def _decode_for_diff(data: bytes) -> str:
    if data.startswith(b"\xef\xbb\xbf"):
        data = data[3:]
    return data.decode("utf-8", errors="replace")


def _decode_preview(data: bytes | None) -> tuple[str | None, bool]:
    if data is None:
        return None, False
    truncated = len(data) > MAX_CONFLICT_PREVIEW_BYTES
    sample = data[:MAX_CONFLICT_PREVIEW_BYTES]
    return _decode_for_diff(sample), truncated


def _compute_diff_lines(before_bytes: bytes | None, after_bytes: bytes | None, rel_path: str) -> tuple[list[str], int, int]:
    before_text = _decode_for_diff(before_bytes) if before_bytes is not None else ""
    after_text = _decode_for_diff(after_bytes) if after_bytes is not None else ""
    before_lines = before_text.splitlines()
    after_lines = after_text.splitlines()
    diff_lines = list(
        difflib.unified_diff(
            before_lines,
            after_lines,
            fromfile=f"a/{rel_path}" if before_bytes is not None else "/dev/null",
            tofile=f"b/{rel_path}" if after_bytes is not None else "/dev/null",
            lineterm="",
            n=3,
        )
    )
    additions = 0
    deletions = 0
    for line in diff_lines:
        if line.startswith("+++") or line.startswith("---") or line.startswith("@@"):
            continue
        if line.startswith("+"):
            additions += 1
        elif line.startswith("-"):
            deletions += 1
    return diff_lines, additions, deletions


# 受管工具和委派的子代理共享当前任务的检查点与审批基线。
@dataclass
class ActiveTaskContext:
    manager: CheckpointManager
    task_id: str
    mode: str
    expected_file_fingerprints: dict[str, str | None] = field(default_factory=dict)


ACTIVE_TASK_CONTEXT: contextvars.ContextVar[ActiveTaskContext | None] = contextvars.ContextVar(
    "agent_lab_active_task_context",
    default=None,
)


class CheckpointManager:
    """按项目隔离的任务检查点、聚合差异与安全撤销管理器。"""

    def __init__(
        self,
        workspace: Path,
        project_id: str = "",
        *,
        retention_days: int = DEFAULT_RETENTION_DAYS,
        max_bytes: int = DEFAULT_MAX_BYTES,
    ) -> None:
        self.workspace = Path(workspace).resolve()
        self.project_id = project_id
        self.root = self.workspace / ".agent-lab" / "checkpoints"
        self.retention_days = retention_days
        self.max_bytes = max_bytes
        self._tasks: dict[str, TaskCheckpoint] = {}
        self._active_task_ids: set[str] = set()
        self._load_existing()

    def _task_dir(self, task_id: str) -> Path:
        return self.root / task_id

    def _manifest_path(self, task_id: str) -> Path:
        return self._task_dir(task_id) / "manifest.json"

    def _load_existing(self) -> None:
        """启动时将异常退出的运行中任务标记为中断，并核对磁盘记录。"""
        if not self.root.is_dir():
            return
        for child in sorted(self.root.iterdir()):
            if not child.is_dir():
                continue
            manifest = child / "manifest.json"
            if not manifest.is_file():
                continue
            try:
                raw = json.loads(manifest.read_text(encoding="utf-8"))
                task = TaskCheckpoint.from_dict(raw)
            except (OSError, ValueError, KeyError):
                continue
            if task.status == "running" and task.task_id not in self._active_task_ids:
                task.status = "interrupted"
                task.updated_at = time.time()
                try:
                    self._save_manifest(task)
                except CheckpointStorageError:
                    pass
            self._tasks[task.task_id] = task

    def _save_manifest(self, task: TaskCheckpoint, *, check_quota: bool = False) -> None:
        task.updated_at = time.time()
        try:
            path = self._manifest_path(task.task_id)
            content = json.dumps(task.to_dict(), ensure_ascii=False, indent=2)
            if check_quota and self.max_bytes > 0:
                previous_size = path.stat().st_size if path.exists() else 0
                if self.storage_bytes() - previous_size + len(content.encode("utf-8")) > self.max_bytes:
                    raise CheckpointQuotaExceededError("检查点清单超出项目存储上限，已中止写入")
            atomic_write_text(path, content)
        except OSError as exc:
            raise CheckpointStorageError(f"无法保存检查点清单（{exc}），已中止写入以保护原文件") from exc

    def _write_blob(self, task_id: str, subdir: str, data: bytes, created: list[Path]) -> str:
        digest = sha256_bytes(data)
        rel_blob = f"{subdir}/{digest}.bin"
        blob_path = self._task_dir(task_id) / rel_blob
        if not blob_path.exists():
            if self.max_bytes > 0 and self.storage_bytes() + len(data) > self.max_bytes:
                raise CheckpointQuotaExceededError(
                    f"项目检查点存储已超过上限（{self.max_bytes} 字节），请先清理过期检查点后再写入"
                )
            try:
                atomic_write_bytes(blob_path, data)
                created.append(blob_path)
            except OSError as exc:
                raise CheckpointStorageError(f"无法可靠保存原件备份（{exc}），已禁止修改目标文件") from exc
        return rel_blob

    def _read_blob(self, task_id: str, rel_blob: str | None) -> bytes | None:
        if not rel_blob:
            return None
        path = self._task_dir(task_id) / rel_blob
        if not path.is_file():
            return None
        try:
            return path.read_bytes()
        except OSError:
            return None

    def create_task(
        self,
        *,
        session_id: str,
        mode: str = "agent",
        approval_policy: str = "ask",
        plan_id: str | None = None,
        plan_version: int | None = None,
        client_request_id: str | None = None,
        task_id: str | None = None,
    ) -> TaskCheckpoint:
        tid = task_id or f"task-{uuid4().hex[:12]}"
        task = TaskCheckpoint(
            task_id=tid,
            project_id=self.project_id,
            session_id=session_id,
            mode=mode,
            approval_policy=approval_policy,
            plan_id=plan_id,
            plan_version=plan_version,
            client_request_id=client_request_id,
            status="running",
        )
        self._tasks[tid] = task
        self._active_task_ids.add(tid)
        return task

    def finish_task(
        self,
        task_id: str,
        status: TaskStatus,
        *,
        usage: dict[str, Any] | None = None,
    ) -> TaskCheckpoint | None:
        self._active_task_ids.discard(task_id)
        task = self._tasks.get(task_id)
        if task is None:
            return None
        task.status = status
        if usage is not None:
            task.usage = usage
        # 没有变更或验证记录的纯问答任务无需创建检查点目录。
        if task.files or task.verifications or task.untracked_notes or self._manifest_path(task_id).exists():
            try:
                self._save_manifest(task)
            except CheckpointStorageError:
                pass
        return task

    def get_task(self, task_id: str) -> TaskCheckpoint | None:
        return self._tasks.get(task_id)

    def find_by_client_request(self, session_id: str | None, client_request_id: str) -> TaskCheckpoint | None:
        for task in reversed(list(self._tasks.values())):
            if task.client_request_id == client_request_id and (
                session_id is None or task.session_id == session_id
            ):
                return task
        return None

    def list_tasks(self, session_id: str | None = None, *, include_all: bool = False) -> list[TaskCheckpoint]:
        items = [
            t
            for t in self._tasks.values()
            if (session_id is None or t.session_id == session_id)
            and (include_all or t.files or t.verifications or t.untracked_notes or t.status == "running")
        ]
        items.sort(key=lambda t: t.created_at, reverse=True)
        return items

    def prepare_managed_write(
        self,
        task_id: str,
        raw_path: str,
        *,
        expected_sha256: str | None = None,
        has_expected_sha256: bool = False,
        created: list[Path] | None = None,
    ) -> tuple[Path, FileChangeRecord]:
        """写入前检查外部改动。首次修改时保存原件，后续修改沿用同一份原件。"""
        task = self._tasks.get(task_id)
        if task is None:
            raise CheckpointStorageError(f"Unknown task checkpoint: {task_id}")

        target = resolve_workspace_path(self.workspace, raw_path)
        rel = to_relative_posix(self.workspace, target)
        current_existed = target.exists() and target.is_file()
        current_bytes = target.read_bytes() if current_existed else None
        current_sha = sha256_bytes(current_bytes) if current_bytes is not None else None

        # 预期指纹为 None 也可能表示审批时文件不存在，需单独标记是否提供了基线。
        if has_expected_sha256 and current_sha != expected_sha256:
            raise FileModifiedExternallyError(
                f"文件 '{rel}' 在审批等待期间已被外部修改，旧审批已失效，请重新读取后再操作。"
            )

        existing = task.files.get(rel)
        if existing is not None:
            if existing.after_sha256 is not None and current_sha != existing.after_sha256:
                raise FileModifiedExternallyError(
                    f"文件 '{rel}' 在任务两次写入之间被外部修改，已暂停写入以保护本地改动。"
                )
            # 在副本上计算净差异，避免提交失败时改动已有记录。
            return target, replace(existing)

        before_blob: str | None = None
        if current_bytes is not None:
            before_blob = self._write_blob(task_id, "originals", current_bytes, created if created is not None else [])

        record = FileChangeRecord(
            path=rel,
            existed_before=current_existed,
            before_sha256=current_sha,
            before_blob=before_blob,
            before_size=len(current_bytes) if current_bytes is not None else 0,
            write_count=0,
            status="created" if not current_existed else "modified",
        )
        return target, record

    def write_managed_bytes(
        self, task_id: str, rel: str, data: bytes, *, expected_sha256: str | None, has_expected_sha256: bool
    ) -> None:
        """先落盘完整检查点，再原子替换目标。失败时只清理本次新增的快照。"""
        created: list[Path] = []
        saved = False
        try:
            target, record = self.prepare_managed_write(
                task_id, rel, expected_sha256=expected_sha256, has_expected_sha256=has_expected_sha256,
                created=created,
            )
            task = self._tasks[task_id]
            previous = task.files.get(record.path)
            current_sha = previous.after_sha256 if previous else record.before_sha256
            self._stage_final_snapshot(task_id, record, data, created)
            task.files[record.path] = record
            try:
                self._save_manifest(task, check_quota=True)
                saved = True
                if file_sha256(target) != current_sha:
                    raise FileModifiedExternallyError(f"文件 '{rel}' 在生成检查点期间发生变化，已中止写入。")
                atomic_write_bytes(target, data)
            except Exception:
                if previous is None:
                    task.files.pop(record.path)
                else:
                    task.files[record.path] = previous
                if saved:
                    self._save_manifest(task)
                    saved = False
                raise
        except Exception:
            # 回滚清单也失败时，磁盘清单仍引用新快照，保留它们供恢复。
            if saved:
                raise
            for path in created:
                with contextlib.suppress(OSError):
                    path.unlink(missing_ok=True)
            raise

    def _stage_final_snapshot(
        self, task_id: str, record: FileChangeRecord, after_bytes: bytes, created: list[Path]
    ) -> None:
        rel = record.path
        after_sha = sha256_bytes(after_bytes)
        after_blob = self._write_blob(task_id, "finals", after_bytes, created)

        before_bytes = self._read_blob(task_id, record.before_blob) if record.existed_before else None
        _, additions, deletions = _compute_diff_lines(before_bytes, after_bytes, rel)

        record.after_sha256 = after_sha
        record.after_blob = after_blob
        record.after_size = len(after_bytes)
        record.write_count += 1
        record.additions = additions
        record.deletions = deletions
        record.reverted_at = None
        record.kept_at = None

        if record.existed_before and record.before_sha256 == after_sha:
            record.status = "unchanged"
            record.additions = 0
            record.deletions = 0
        elif not record.existed_before:
            record.status = "created"
        else:
            record.status = "modified"

    def record_verification(
        self,
        task_id: str,
        *,
        command: str,
        status: VerificationStatus,
        tool_call_id: str | None = None,
        duration_ms: int | None = None,
        exit_code: int | None = None,
        output: str = "",
    ) -> VerificationRecord | None:
        task = self._tasks.get(task_id)
        if task is None:
            return None
        rec = VerificationRecord(
            id=uuid4().hex[:10],
            command=command,
            status=status,
            tool_call_id=tool_call_id,
            duration_ms=duration_ms,
            exit_code=exit_code,
            output=output[:32000],
        )
        task.verifications.append(rec)
        if status in ("passed", "failed", "aborted"):
            note = f"Shell 命令 `{command}` 产生的外部变更无法通过检查点自动撤销。"
            if note not in task.untracked_notes:
                task.untracked_notes.append(note)
        try:
            self._save_manifest(task)
        except CheckpointStorageError:
            pass
        return rec

    def serialize_task(self, task: TaskCheckpoint) -> dict[str, Any]:
        files_out: list[dict[str, Any]] = []
        written_files = 0
        total_additions = 0
        total_deletions = 0
        for rec in sorted(task.files.values(), key=lambda r: r.path):
            target = self.workspace / rec.path
            current_sha = file_sha256(target)
            has_conflict = (
                rec.status not in ("unchanged", "reverted")
                and rec.after_sha256 is not None
                and current_sha != rec.after_sha256
                and current_sha != rec.before_sha256
            )
            if rec.status in ("created", "modified", "kept"):
                written_files += 1
                total_additions += rec.additions
                total_deletions += rec.deletions
            files_out.append(
                {
                    **rec.to_dict(),
                    "has_conflict": has_conflict,
                    "current_exists": target.exists(),
                }
            )

        return {
            "task_id": task.task_id,
            "project_id": task.project_id,
            "session_id": task.session_id,
            "mode": task.mode,
            "approval_policy": task.approval_policy,
            "plan_id": task.plan_id,
            "plan_version": task.plan_version,
            "status": task.status,
            "created_at": task.created_at,
            "updated_at": task.updated_at,
            "summary": {
                "written_files": written_files,
                "total_files": len(files_out),
                "additions": total_additions,
                "deletions": total_deletions,
            },
            "files": files_out,
            "verifications": [v.to_dict() for v in task.verifications],
            "untracked_notes": list(task.untracked_notes),
            "usage": task.usage,
        }

    def get_file_diff(self, task_id: str, rel_path: str, *, offset: int = 0, limit: int = 400) -> dict[str, Any]:
        task = self._tasks.get(task_id)
        if task is None or rel_path not in task.files:
            raise KeyError(f"File change not found: {rel_path}")
        rec = task.files[rel_path]
        before_bytes = self._read_blob(task_id, rec.before_blob) if rec.existed_before else None
        after_bytes = self._read_blob(task_id, rec.after_blob)
        diff_lines, additions, deletions = _compute_diff_lines(before_bytes, after_bytes, rel_path)
        start = max(0, offset)
        capped_limit = max(1, min(limit, 2000))
        page = diff_lines[start : start + capped_limit]
        return {
            "task_id": task_id,
            "path": rel_path,
            "status": rec.status,
            "existed_before": rec.existed_before,
            "additions": additions,
            "deletions": deletions,
            "offset": start,
            "limit": capped_limit,
            "total_lines": len(diff_lines),
            "has_more": start + len(page) < len(diff_lines),
            "lines": page,
        }

    def keep_changes(self, task_id: str, paths: list[str] | None = None) -> dict[str, Any]:
        """仅记录审查结论，不暂存、提交或推送代码。"""
        task = self._tasks.get(task_id)
        if task is None:
            raise KeyError(f"Task not found: {task_id}")
        targets = list(task.files.keys()) if not paths else [p for p in paths if p in task.files]
        now = time.time()
        for rel in targets:
            rec = task.files[rel]
            if rec.status in ("created", "modified"):
                rec.status = "kept"
                rec.kept_at = now
        self._save_manifest(task)
        return self.serialize_task(task)

    def _inspect_revert_item(self, task: TaskCheckpoint, rec: FileChangeRecord) -> dict[str, Any]:
        target = resolve_workspace_path(self.workspace, rec.path)
        current_exists = target.exists() and target.is_file()
        current_bytes = target.read_bytes() if current_exists else None
        current_sha = sha256_bytes(current_bytes) if current_bytes is not None else None

        before_bytes = self._read_blob(task.task_id, rec.before_blob) if rec.existed_before else None
        after_bytes = self._read_blob(task.task_id, rec.after_blob)

        if rec.status in ("unchanged", "reverted"):
            return {
                "path": rec.path,
                "state": "already_reverted",
                "action": "none",
                "reason": "文件已处于任务前状态或已撤销，无需重复操作",
                "current_sha256": current_sha,
            }

        if (not rec.existed_before and not current_exists) or (
            rec.existed_before and current_sha is not None and current_sha == rec.before_sha256
        ):
            return {
                "path": rec.path,
                "state": "already_reverted",
                "action": "none",
                "reason": "磁盘内容已与任务开始前一致，无需重复写入",
                "current_sha256": current_sha,
            }

        if rec.existed_before and before_bytes is None:
            return {
                "path": rec.path,
                "state": "unavailable",
                "action": "none",
                "reason": "检查点原始备份缺失或已过期，已禁用自动撤销",
                "current_sha256": current_sha,
            }

        # 只有当前指纹与任务最后写入的版本一致，才能直接撤销。
        if rec.after_sha256 is not None and current_sha == rec.after_sha256:
            action = "restore_original" if rec.existed_before else "delete_new_file"
            reason = (
                "将恢复为本次任务首次写入前的原始字节（保留任务前已有改动与换行符）"
                if rec.existed_before
                else "将仅移除本任务新建的文件，不会删除其父目录"
            )
            return {
                "path": rec.path,
                "state": "can_revert",
                "action": action,
                "reason": reason,
                "current_sha256": current_sha,
            }

        before_text, before_trunc = _decode_preview(before_bytes)
        after_text, after_trunc = _decode_preview(after_bytes)
        current_text, current_trunc = _decode_preview(current_bytes)
        return {
            "path": rec.path,
            "state": "conflict",
            "action": "none",
            "reason": "文件在任务结束后已被修改或移除，已保留当前磁盘内容供人工处理",
            "current_sha256": current_sha,
            "current_exists": current_exists,
            "versions": {
                "before": {"text": before_text, "truncated": before_trunc, "exists": rec.existed_before},
                "after": {"text": after_text, "truncated": after_trunc, "exists": after_bytes is not None},
                "current": {"text": current_text, "truncated": current_trunc, "exists": current_exists},
            },
        }

    def preflight_revert(self, task_id: str, paths: list[str] | None = None) -> dict[str, Any]:
        """逐个检查目标文件，区分可恢复、已恢复、存在冲突和缺少备份的情况。"""
        task = self._tasks.get(task_id)
        if task is None:
            raise KeyError(f"Task not found: {task_id}")
        selected = sorted(task.files.keys()) if not paths else [p for p in paths if p in task.files]
        items = [self._inspect_revert_item(task, task.files[rel]) for rel in selected]
        has_conflicts = any(item["state"] == "conflict" for item in items)
        has_new_deletes = any(item["action"] == "delete_new_file" for item in items)
        fingerprints = {item["path"]: item.get("current_sha256") for item in items}
        return {
            "task_id": task_id,
            "has_conflicts": has_conflicts,
            "has_new_deletes": has_new_deletes,
            "can_revert_count": sum(1 for i in items if i["state"] == "can_revert"),
            "conflict_count": sum(1 for i in items if i["state"] == "conflict"),
            "already_reverted_count": sum(1 for i in items if i["state"] == "already_reverted"),
            "unavailable_count": sum(1 for i in items if i["state"] == "unavailable"),
            "fingerprints": fingerprints,
            "items": items,
        }

    def execute_revert(
        self,
        task_id: str,
        paths: list[str] | None = None,
        *,
        allow_partial: bool = False,
        confirm_delete_new: bool = True,
        expected_fingerprints: dict[str, str | None] | None = None,
    ) -> dict[str, Any]:
        """按预检结果逐个撤销，写前复核指纹，遇到失败时停止并报告已处理的文件。"""
        task = self._tasks.get(task_id)
        if task is None:
            raise KeyError(f"Task not found: {task_id}")
        preflight = self.preflight_revert(task_id, paths)
        if preflight["has_conflicts"] and not allow_partial:
            return {
                "task_id": task_id,
                "blocked": True,
                "reason": "检测到冲突文件，默认未改动任何文件；可取消冲突项后仅撤销安全子集",
                "stopped_on_error": False,
                "results": preflight["items"],
                "task": self.serialize_task(task),
            }

        if preflight["has_new_deletes"] and not confirm_delete_new:
            return {
                "task_id": task_id,
                "blocked": True,
                "reason": "包含需要移除的新建文件，请明确确认后再执行撤销",
                "stopped_on_error": False,
                "results": preflight["items"],
                "task": self.serialize_task(task),
            }

        results: list[dict[str, Any]] = []
        stopped_on_error = False

        for item in preflight["items"]:
            rel = item["path"]
            rec = task.files[rel]
            state = item["state"]

            if stopped_on_error:
                results.append(
                    {
                        "path": rel,
                        "status": "not_attempted",
                        "reason": "前序文件恢复失败，已停止后续写入",
                    }
                )
                continue

            if state != "can_revert":
                if state == "already_reverted" and rec.status not in ("unchanged", "reverted"):
                    rec.status = "reverted"
                    rec.reverted_at = time.time()
                    try:
                        self._save_manifest(task)
                    except CheckpointStorageError:
                        pass
                results.append(
                    {
                        "path": rel,
                        "status": state,
                        "reason": item["reason"],
                    }
                )
                continue

            # 预检和实际写入之间可能发生外部修改，必须再次核对磁盘指纹。
            target = resolve_workspace_path(self.workspace, rel)
            live_sha = file_sha256(target)
            expected_fp = expected_fingerprints.get(rel) if expected_fingerprints and rel in expected_fingerprints else rec.after_sha256
            if live_sha != rec.after_sha256 or (expected_fingerprints and rel in expected_fingerprints and live_sha != expected_fp):
                results.append(
                    {
                        "path": rel,
                        "status": "conflict",
                        "reason": "写入前二次校验发现文件已变化，已跳过以保护当前内容",
                    }
                )
                continue

            try:
                if item["action"] == "delete_new_file":
                    # 只删除任务新建的文件，保留父目录及其中的其他内容。
                    target.unlink()
                else:
                    before_bytes = self._read_blob(task_id, rec.before_blob)
                    if before_bytes is None:
                        results.append(
                            {
                                "path": rel,
                                "status": "unavailable",
                                "reason": "原件备份缺失，无法恢复",
                            }
                        )
                        continue
                    atomic_write_bytes(target, before_bytes)
            except OSError as exc:
                stopped_on_error = True
                results.append(
                    {
                        "path": rel,
                        "status": "failed",
                        "reason": f"恢复写入失败（{exc}），已停止后续操作",
                    }
                )
                continue

            rec.status = "reverted"
            rec.reverted_at = time.time()
            try:
                self._save_manifest(task)
            except CheckpointStorageError:
                pass
            results.append(
                {
                    "path": rel,
                    "status": "reverted",
                    "action": item["action"],
                    "reason": "已移除新建文件" if item["action"] == "delete_new_file" else "已恢复原始字节内容",
                }
            )

        return {
            "task_id": task_id,
            "blocked": False,
            "stopped_on_error": stopped_on_error,
            "results": results,
            "task": self.serialize_task(task),
        }

    def _task_has_unresolved_conflicts(self, task: TaskCheckpoint) -> bool:
        for rec in task.files.values():
            if rec.status in ("unchanged", "reverted", "kept"):
                continue
            target = self.workspace / rec.path
            current_sha = file_sha256(target)
            if rec.after_sha256 is not None and current_sha != rec.after_sha256 and current_sha != rec.before_sha256:
                return True
        return False

    def storage_bytes(self) -> int:
        if not self.root.is_dir():
            return 0
        total = 0
        for dirpath, _, filenames in os.walk(self.root):
            for name in filenames:
                try:
                    total += (Path(dirpath) / name).stat().st_size
                except OSError:
                    pass
        return total

    def storage_info(self) -> dict[str, Any]:
        used = self.storage_bytes()
        now = time.time()
        cutoff = now - self.retention_days * 86400
        expired_ids = [
            t.task_id
            for t in self._tasks.values()
            if t.updated_at < cutoff and t.status != "running" and not self._task_has_unresolved_conflicts(t)
        ]
        return {
            "root": str(self.root),
            "used_bytes": used,
            "max_bytes": self.max_bytes,
            "retention_days": self.retention_days,
            "task_count": len(self._tasks),
            "expired_count": len(expired_ids),
            "near_limit": self.max_bytes > 0 and used >= int(self.max_bytes * 0.85),
        }

    def cleanup(self, *, only_expired: bool = True) -> dict[str, Any]:
        """清理过期或已解决的检查点，保留运行中或冲突尚未解决的记录。"""
        now = time.time()
        cutoff = now - self.retention_days * 86400
        removed: list[str] = []
        skipped_protected: list[str] = []

        for tid, task in list(self._tasks.items()):
            if task.status == "running" or tid in self._active_task_ids or self._task_has_unresolved_conflicts(task):
                skipped_protected.append(tid)
                continue
            if only_expired and task.updated_at >= cutoff:
                continue
            shutil.rmtree(self._task_dir(tid), ignore_errors=True)
            self._tasks.pop(tid, None)
            removed.append(tid)

        return {
            "removed": removed,
            "skipped_protected": skipped_protected,
            "storage": self.storage_info(),
        }

    def session_checkpoint_notice(self, session_id: str) -> dict[str, Any]:
        """删除会话时提示关联的检查点，保留工作区文件。"""
        related = [t for t in self._tasks.values() if t.session_id == session_id and t.files]
        return {
            "related_tasks": len(related),
            "retention_days": self.retention_days,
            "message": (
                f"会话已删除，工作区文件保持不变。关联的 {len(related)} 个任务检查点将继续保留 {self.retention_days} 天。"
                if related
                else "会话已删除，工作区文件保持不变。"
            ),
        }
