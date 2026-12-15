"""维护工作模式提示、计划版本和确认时使用的文件指纹。"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from llm.auth._storage import atomic_write_text

from ..tools._workspace import resolve_workspace_path, to_relative_posix
from .checkpoints import file_sha256

WorkMode = Literal["ask", "plan", "agent"]
READ_ONLY_TOOL_NAMES: frozenset[str] = frozenset({"ls", "find", "grep", "read_file"})

ASK_MODE_INSTRUCTIONS = (
    "[Work Mode: ASK (Read-Only)]\n"
    "You are in read-only Q&A mode. You MUST NOT modify files or run shell commands.\n"
    "When referencing code or workspace files, include relative paths and 1-based line numbers when available.\n"
    "If you cannot find evidence in the workspace, state that clearly instead of guessing.\n"
    "If the user asks to make changes, explain what would be needed and suggest switching to Plan or Agent mode."
)

PLAN_MODE_INSTRUCTIONS = (
    "[Work Mode: PLAN (Read-Only Planning)]\n"
    "You are in read-only planning mode. You MUST NOT modify files or run shell commands.\n"
    "Inspect the relevant files first, then output a clear, reviewable implementation plan containing:\n"
    "- Goal (目标)\n"
    "- Constraints (限制)\n"
    "- Files (涉及文件, list relative paths in backticks)\n"
    "- Steps (步骤)\n"
    "- Risks (风险)\n"
    "- Verification (验证方法)\n"
    "- Open Questions (待澄清项, if any)\n"
    "Wait for the user to confirm or revise the plan before any code changes happen."
)


def mode_system_instructions(mode: WorkMode, *, plan_context: str | None = None) -> str | None:
    if mode == "ask":
        return ASK_MODE_INSTRUCTIONS
    if mode == "plan":
        return PLAN_MODE_INSTRUCTIONS
    if plan_context:
        return (
            "[Work Mode: AGENT (Executing Confirmed Plan)]\n"
            "Follow the confirmed plan below. Keep changes scoped and verify according to the plan.\n\n"
            f"{plan_context}"
        )
    return None


_FILE_TOKEN_RE = re.compile(r"`([A-Za-z0-9_./\\-]+\.[A-Za-z0-9_+-]+)`")


def extract_mentioned_files(workspace: Path, text: str) -> list[str]:
    """从计划文本中提取工作区内引用的相对文件路径（去重保序）。"""
    found: list[str] = []
    seen: set[str] = set()
    for match in _FILE_TOKEN_RE.finditer(text):
        raw = match.group(1).replace("\\", "/").lstrip("./")
        if not raw or ".." in raw.split("/"):
            continue
        try:
            target = resolve_workspace_path(workspace, raw)
            rel = to_relative_posix(workspace, target)
        except ValueError:
            continue
        if rel not in seen:
            seen.add(rel)
            found.append(rel)
    return found


def _extract_section(text: str, headings: tuple[str, ...]) -> list[str]:
    lines = text.splitlines()
    captured: list[str] = []
    active = False
    md_heading_re = re.compile(r"^\s*#{1,4}\s+([^:：\n]+?)(?:\s*[:：]\s*(.*))?$")
    bold_heading_re = re.compile(r"^\s*(?:-\s*)?\*\*([^*:：\n]+?)\*\*\s*[:：]?\s*(.*)$")
    for line in lines:
        stripped = line.strip()
        m = md_heading_re.match(stripped) or bold_heading_re.match(stripped)
        if m:
            title = m.group(1).strip("-*# ").lower()
            rest = (m.group(2) or "").strip()
            if any(h in title for h in headings):
                active = True
                if rest:
                    captured.append(rest)
                continue
            if active:
                break
        if active:
            if stripped.startswith("#"):
                break
            if stripped:
                captured.append(stripped.lstrip("-*0123456789. ").strip())
    return captured


@dataclass
class PlanVersion:
    plan_id: str
    version: int
    project_id: str
    session_id: str
    task_id: str
    raw_content: str
    goal: str = ""
    constraints: list[str] = field(default_factory=list)
    files: list[str] = field(default_factory=list)
    steps: list[str] = field(default_factory=list)
    risks: list[str] = field(default_factory=list)
    verification: list[str] = field(default_factory=list)
    open_questions: list[str] = field(default_factory=list)
    file_baselines: dict[str, str | None] = field(default_factory=dict)
    status: Literal["draft", "confirmed", "superseded", "cancelled"] = "draft"
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "version": self.version,
            "project_id": self.project_id,
            "session_id": self.session_id,
            "task_id": self.task_id,
            "raw_content": self.raw_content,
            "goal": self.goal,
            "constraints": list(self.constraints),
            "files": list(self.files),
            "steps": list(self.steps),
            "risks": list(self.risks),
            "verification": list(self.verification),
            "open_questions": list(self.open_questions),
            "file_baselines": dict(self.file_baselines),
            "status": self.status,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PlanVersion:
        return cls(
            plan_id=str(data["plan_id"]),
            version=int(data["version"]),
            project_id=str(data.get("project_id", "")),
            session_id=str(data.get("session_id", "")),
            task_id=str(data.get("task_id", "")),
            raw_content=str(data.get("raw_content", "")),
            goal=str(data.get("goal", "")),
            constraints=[str(x) for x in (data.get("constraints") or [])],
            files=[str(x) for x in (data.get("files") or [])],
            steps=[str(x) for x in (data.get("steps") or [])],
            risks=[str(x) for x in (data.get("risks") or [])],
            verification=[str(x) for x in (data.get("verification") or [])],
            open_questions=[str(x) for x in (data.get("open_questions") or [])],
            file_baselines=dict(data.get("file_baselines") or {}),
            status=data.get("status", "draft"),
            created_at=float(data.get("created_at", 0.0)),
        )


class PlanValidationError(ValueError):
    """计划确认失效（过期版本、已取消、跨项目或基线文件变化）。"""

    def __init__(self, message: str, *, code: str = "plan_invalid", changed_files: list[str] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.changed_files = changed_files or []


class PlanManager:
    """按项目保存计划版本及其引用文件的基线指纹。"""

    def __init__(self, workspace: Path, project_id: str = "") -> None:
        self.workspace = Path(workspace).resolve()
        self.project_id = project_id
        self.path = self.workspace / ".agent-lab" / "plans.json"
        self._plans: dict[str, list[PlanVersion]] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for pid, items in raw.items():
                    if isinstance(items, list):
                        self._plans[str(pid)] = [PlanVersion.from_dict(v) for v in items if isinstance(v, dict)]
        except (OSError, ValueError, KeyError):
            self._plans = {}

    def _save(self) -> None:
        payload = {pid: [v.to_dict() for v in versions] for pid, versions in self._plans.items()}
        try:
            atomic_write_text(self.path, json.dumps(payload, ensure_ascii=False, indent=2))
        except OSError:
            pass

    def create_or_revise(
        self,
        *,
        session_id: str,
        task_id: str,
        raw_content: str,
        plan_id: str | None = None,
        explicit_files: list[str] | None = None,
    ) -> PlanVersion:
        pid = plan_id if (plan_id and plan_id in self._plans) else f"plan-{uuid4().hex[:10]}"
        history = self._plans.setdefault(pid, [])
        for old in history:
            if old.status == "draft":
                old.status = "superseded"
        version = len(history) + 1

        files = list(explicit_files) if explicit_files is not None else extract_mentioned_files(self.workspace, raw_content)
        baselines: dict[str, str | None] = {}
        for rel in files:
            try:
                target = resolve_workspace_path(self.workspace, rel)
                baselines[rel] = file_sha256(target)
            except ValueError:
                continue

        goal_lines = _extract_section(raw_content, ("goal", "目标"))
        goal = goal_lines[0] if goal_lines else (raw_content.strip().splitlines()[0][:120] if raw_content.strip() else "")

        plan = PlanVersion(
            plan_id=pid,
            version=version,
            project_id=self.project_id,
            session_id=session_id,
            task_id=task_id,
            raw_content=raw_content,
            goal=goal,
            constraints=_extract_section(raw_content, ("constraint", "限制", "约束")),
            files=files,
            steps=_extract_section(raw_content, ("step", "步骤", "方案")),
            risks=_extract_section(raw_content, ("risk", "风险")),
            verification=_extract_section(raw_content, ("verification", "test", "验证", "测试")),
            open_questions=_extract_section(raw_content, ("question", "待澄清", "疑问")),
            file_baselines=baselines,
            status="draft",
        )
        history.append(plan)
        self._save()
        return plan

    def list_plans(self, session_id: str | None = None) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for versions in self._plans.values():
            if not versions:
                continue
            latest = versions[-1]
            if session_id is not None and latest.session_id != session_id:
                continue
            out.append(self.serialize_plan(latest))
        out.sort(key=lambda item: item["created_at"], reverse=True)
        return out

    def get_plan(self, plan_id: str, version: int | None = None) -> PlanVersion | None:
        versions = self._plans.get(plan_id)
        if not versions:
            return None
        if version is None:
            return versions[-1]
        for item in versions:
            if item.version == version:
                return item
        return None

    def get_latest_for_session(self, session_id: str) -> PlanVersion | None:
        candidates = [v[-1] for v in self._plans.values() if v and v[-1].session_id == session_id]
        if not candidates:
            return None
        candidates.sort(key=lambda p: p.created_at, reverse=True)
        return candidates[0]

    def check_changed_files(self, plan: PlanVersion) -> list[str]:
        changed: list[str] = []
        for rel, expected_sha in plan.file_baselines.items():
            try:
                target = resolve_workspace_path(self.workspace, rel)
            except ValueError:
                changed.append(rel)
                continue
            if file_sha256(target) != expected_sha:
                changed.append(rel)
        return changed

    def serialize_plan(self, plan: PlanVersion) -> dict[str, Any]:
        versions = self._plans.get(plan.plan_id, [])
        latest_version = versions[-1].version if versions else plan.version
        changed = self.check_changed_files(plan)
        return {
            **plan.to_dict(),
            "latest_version": latest_version,
            "is_latest": plan.version == latest_version,
            "changed_files": changed,
            "stale": plan.version != latest_version or bool(changed) or plan.status == "cancelled",
        }

    def cancel_plan(self, plan_id: str) -> dict[str, Any]:
        versions = self._plans.get(plan_id)
        if not versions:
            raise KeyError(f"Plan not found: {plan_id}")
        latest = versions[-1]
        latest.status = "cancelled"
        self._save()
        return self.serialize_plan(latest)

    def confirm_plan(
        self,
        plan_id: str,
        version: int,
        *,
        project_id: str | None = None,
        acknowledge_changes: bool = False,
    ) -> PlanVersion:
        """核对项目归属和计划版本，文件基线变化时要求用户重新确认。"""
        versions = self._plans.get(plan_id)
        if not versions:
            raise PlanValidationError("未找到指定计划，请重新生成计划。", code="plan_not_found")
        latest = versions[-1]
        target = self.get_plan(plan_id, version)
        if target is None:
            raise PlanValidationError(f"未找到计划版本 v{version}。", code="plan_version_not_found")
        if project_id is not None and target.project_id and project_id != target.project_id:
            raise PlanValidationError("计划与当前项目不匹配，无法跨项目确认执行。", code="plan_project_mismatch")
        if target.status == "cancelled":
            raise PlanValidationError("该计划已取消，请重新生成计划。", code="plan_cancelled")
        if version != latest.version:
            raise PlanValidationError(
                f"计划 v{version} 已过期（当前最新为 v{latest.version}），请确认最新版计划。",
                code="plan_outdated",
            )

        changed = self.check_changed_files(target)
        if changed and not acknowledge_changes:
            raise PlanValidationError(
                f"计划生成后以下文件已变化：{', '.join(changed)}。请核对变更后重新确认。",
                code="plan_baseline_changed",
                changed_files=changed,
            )

        if changed and acknowledge_changes:
            for rel in changed:
                try:
                    p = resolve_workspace_path(self.workspace, rel)
                    target.file_baselines[rel] = file_sha256(p)
                except ValueError:
                    pass

        target.status = "confirmed"
        self._save()
        return target
