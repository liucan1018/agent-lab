"""授权目录、最近项目和项目级服务。HTTP 请求显式选择项目，不修改进程工作目录。"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from fastapi import HTTPException
from pydantic import BaseModel, Field

from llm.auth._storage import atomic_write_text

from ..app import CodingAssistantConfig
from .models import WebModels
from .service import WebAgentService


class ProjectPath(BaseModel):
    path: str = Field(min_length=1, max_length=4096)
    expected_id: str | None = None
    replace_id: str | None = None
    session_id: str | None = None


class Pin(BaseModel):
    pinned: bool


def project_id(path: Path) -> str:
    return hashlib.sha256(os.fsencode(os.path.normcase(str(path)))).hexdigest()[:24]


def writable(path: Path) -> bool:
    while not path.exists() and path.parent != path:
        path = path.parent
    return path.is_dir() and os.access(path, os.W_OK | os.X_OK) and bool(path.stat().st_mode & 0o222)


class Projects:
    def __init__(
        self, cfg: CodingAssistantConfig, roots: list[Path], data_dir: Path | None, service: WebAgentService | None
    ):
        self.cfg = replace(cfg, api_key=None)
        self.start = Path(cfg.workspace).resolve(strict=True)
        self.roots = list(dict.fromkeys([self.start, *(r.resolve(strict=True) for r in roots)]))
        if not all(r.is_dir() for r in self.roots):
            raise ValueError("授权根路径必须是目录")
        self.default = project_id(self.start)
        home = (data_dir or Path.home() / ".agent-lab" / "web") / self.default
        self.path = home / "projects.json"
        self.models = WebModels(cfg, home / "models.json")
        self.recent = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}
        self.services: dict[str, WebAgentService] = {}
        self.identities: dict[str, tuple[int, int]] = {}
        try:
            info = self.inspect(str(self.start))
        except HTTPException as exc:
            raise ValueError(exc.detail) from None
        if service:
            service.project_id = self.default
            self.services[self.default] = service
            self.identities[self.default] = self.identity(self.start)
        self.load(info)
        self.touch(info)

    @staticmethod
    def identity(path: Path) -> tuple[int, int]:
        st = path.stat()
        return st.st_dev, st.st_ino

    def inspect(self, raw: str) -> dict[str, Any]:
        try:
            candidate = Path(raw)
            if not candidate.is_absolute():
                candidate = self.start / candidate
            if not any(candidate.is_relative_to(r) for r in self.roots):
                raise HTTPException(403, "目录未授权，请重启服务并使用 --allow-root 授权上级目录")
            path = candidate.resolve(strict=True)
            if not any(path.is_relative_to(r) for r in self.roots):
                raise HTTPException(403, "实际目标超出授权目录，请通过 --allow-root 授权")
            if not path.is_dir() or not os.access(path, os.R_OK | os.X_OK):
                raise HTTPException(403, "请选择有读取权限的目录")
            with os.scandir(path):
                pass
            for state in (".agent-lab", ".my_agent_core"):
                folder = path / state / "sessions"
                if folder.resolve() != folder:
                    raise HTTPException(403, "会话存储目录不能重定向到其他位置")
            return {
                "id": project_id(path),
                "path": str(path),
                "name": path.name or str(path),
                "git": (path / ".git").exists(),
                "writable": writable(path) and not self.cfg.read_only,
                "session_writable": writable(path / ".agent-lab" / "sessions"),
            }
        except (OSError, RuntimeError, ValueError):
            raise HTTPException(404, "无法访问目录，请检查路径和权限或重新定位") from None

    def touch(self, info: dict[str, Any], old: str | None = None) -> None:
        pid = info["id"]
        pinned = self.recent.get(old or pid, {}).get("pinned", False)
        self.recent[pid] = {"path": info["path"], "last": time.time(), "pinned": pinned}

    def persist(self, before: dict[str, Any]) -> None:
        try:
            atomic_write_text(self.path, json.dumps(self.recent, ensure_ascii=False))
        except OSError:
            self.recent = before
            raise HTTPException(503, "无法保存最近项目，请检查设置目录权限") from None

    def load(self, info: dict[str, Any]) -> WebAgentService:
        pid = info["id"]
        path = Path(info["path"])
        identity = self.identity(path)
        svc = self.services.get(pid)
        if svc and (self.identities[pid] != identity or svc.assistant.config.read_only == info["writable"]):
            raise HTTPException(409, "项目目录或权限已改变，请移除后重新打开或重启服务")
        if svc is None:
            cfg = replace(
                self.cfg,
                workspace=path,
                model=None,
                api_key=None,
                read_only=not info["writable"],
                session_id=self.cfg.session_id if pid == self.default else None,
                enable_shell=self.cfg.enable_shell and info["writable"],
            )
            svc = WebAgentService(cfg, llm=self.models)
            svc.project_id = pid
            self.services[pid] = svc
            self.identities[pid] = identity
        svc.session_writable = info["session_writable"]
        return svc

    def resolve(self, pid: str | None) -> WebAgentService:
        pid = pid or self.default
        if pid not in self.services:
            raise HTTPException(404, "项目尚未打开，请重新选择项目")
        info = self.inspect(str(self.services[pid].assistant.workspace))
        if info["id"] != pid:
            raise HTTPException(409, "项目位置已改变，请重新确认")
        return self.load(info)

    def catalog(self) -> dict[str, Any]:
        rows = []
        for pid, record in self.recent.items():
            path = Path(record["path"])
            if not any(path.is_relative_to(r) for r in self.roots):
                continue
            svc = self.services.get(pid)
            pending = svc.list_pending_approvals() if svc else []
            rows.append(
                {
                    **record,
                    "id": pid,
                    "name": path.name or str(path),
                    "running": svc.running_session_ids() if svc else [],
                    "pending": [a.session_id for a in pending],
                }
            )
        rows.sort(key=lambda r: (r["pinned"], r["last"]), reverse=True)
        return {"roots": [str(r) for r in self.roots], "projects": rows}

    async def open(self, body: ProjectPath) -> dict[str, Any]:
        info = self.inspect(body.path)
        if info["id"] != body.expected_id:
            raise HTTPException(409, "目标目录已改变，请重新确认")
        old = body.replace_id
        if old and old != info["id"]:
            self.check_removal(old)
        if info["id"] not in self.recent and info["id"] in self.services:
            cached = self.services[info["id"]]
            changed = self.identities[info["id"]] != self.identity(Path(info["path"]))
            if not cached.any_running and (changed or cached.assistant.config.read_only == info["writable"]):
                await self.release(info["id"])
        svc = self.load(info)
        await svc.initialize()
        if body.session_id:
            try:
                await svc.resume_session(body.session_id)
            except ValueError:
                raise HTTPException(404, "未找到该项目的任务会话") from None
        view = {
            "health": svc.health(),
            "sessions": svc.list_sessions(),
            "tools": svc.list_tools(),
            "history": svc.get_current_messages(),
        }
        before = self.recent.copy()
        self.touch(info, old)
        if old and old != info["id"]:
            self.check_removal(old)
            del self.recent[old]
        self.persist(before)
        if old and old != info["id"]:
            await self.release(old)
        return view

    def pin(self, pid: str, pinned: bool) -> None:
        if pid not in self.recent:
            raise HTTPException(404, "项目未在最近列表中")
        before = self.recent.copy()
        self.recent[pid] = {**self.recent[pid], "pinned": pinned}
        self.persist(before)

    def check_removal(self, pid: str) -> None:
        if pid not in self.recent:
            raise HTTPException(404, "项目已移除")
        if pid in self.services and self.services[pid].any_running:
            raise HTTPException(409, "项目中仍有任务运行，请结束后再移除")

    async def release(self, pid: str) -> None:
        if pid != self.default and pid in self.services:
            svc = self.services.pop(pid)
            self.identities.pop(pid)
            await svc.aclose()

    async def remove(self, pid: str) -> None:
        self.check_removal(pid)
        before = self.recent.copy()
        del self.recent[pid]
        self.persist(before)
