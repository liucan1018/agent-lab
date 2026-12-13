"""Web 后端核心服务层：按 session_id 隔离运行态、支持多订阅可重连 SSE 事件流与交互式审批队列。"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

from core.agent import Agent
from core.hooks import ToolCallHook
from core.session import Session
from llm.providers.registry import PROVIDER_REGISTRY

from ..app import CodingAssistant, CodingAssistantConfig
from .models import WebModels
from .schemas import (
    ConfigUpdateRequest,
    HealthResponse,
    PendingApprovalInfo,
    SessionMessagesResponse,
    SessionSummary,
    ToolInfo,
    messages_to_timeline,
    serialize_agent_event,
)

MAX_EVENT_HISTORY = 2000
MAX_CACHED_RUNTIMES = 32


_APPROVAL_STRICTNESS: dict[str, int] = {
    "auto": 0,
    "safe": 1,
    "ask": 2,
}


class RunInProgressError(RuntimeError):
    """目标会话或全局配置更新存在运行中任务时抛出的冲突异常。"""


@dataclass
class _PendingApproval:
    """单次挂起的工具审批请求。"""

    approval_id: str
    session_id: str
    tool_name: str
    args: dict[str, Any]
    timestamp: float
    future: asyncio.Future[bool]


@dataclass
class _SessionRuntime:
    """单个会话的独立运行态（与 HTTP/SSE 连接生命周期解耦）。"""

    session_id: str
    session: Session
    agent: Agent
    initialized: bool = False
    running: bool = False
    run_task: asyncio.Task[None] | None = None
    seq: int = 0
    last_persisted_seq: int = 0
    events: list[dict[str, Any]] = field(default_factory=list)
    subscribers: set[asyncio.Queue[dict[str, Any] | None]] = field(default_factory=set)
    pending_approvals: dict[str, _PendingApproval] = field(default_factory=dict)
    last_accessed: float = field(default_factory=time.monotonic)


class WebAgentService:
    """面向 Web API 的 Agent 运行时协调服务（按 session_id 隔离运行态，支持断线重连与并行会话）。"""

    def __init__(
        self,
        config: CodingAssistantConfig | None = None,
        *,
        assistant: CodingAssistant | None = None,
        llm: Any | None = None,
    ) -> None:
        self.models = llm if isinstance(llm, WebModels) else None
        self.project_id = ""
        self.session_writable = True
        self.compacting: set[str] = set()
        self._runtimes: dict[str, _SessionRuntime] = {}
        self._approval_index: dict[str, str] = {}

        if assistant is not None:
            self.assistant = assistant
        else:
            self.assistant = CodingAssistant(
                config or CodingAssistantConfig(),
                llm=llm,
                lazy_session=True,
            )

        self._active_session_id: str | None = None
        self._min_policy = self.assistant.config.approval
        self._min_approval_rank: int = _APPROVAL_STRICTNESS.get(self.assistant.config.approval, 1)
        self._allow_shell_baseline: bool = bool(self.assistant.config.enable_shell)

        has_persisted_session = bool(self.assistant.session.path is not None and self.assistant.session.path.exists())
        if has_persisted_session:
            initial_sid = self.assistant.session.id
            self._active_session_id = initial_sid
            self.assistant.set_confirm_fn(self._make_approval_handler(initial_sid))
            self._runtimes[initial_sid] = _SessionRuntime(
                session_id=initial_sid,
                session=self.assistant.session,
                agent=self.assistant.agent,
            )

    @property
    def active_session_id(self) -> str | None:
        return self._active_session_id

    def running_session_ids(self) -> list[str]:
        return [sid for sid, rt in self._runtimes.items() if rt.running]

    def is_session_running(self, session_id: str | None = None) -> bool:
        sid = session_id if session_id is not None else self._active_session_id
        if not sid:
            return False
        rt = self._runtimes.get(sid)
        return bool(rt and rt.running)

    @property
    def is_running(self) -> bool:
        """当前活跃会话是否正在执行。"""
        return self.is_session_running(self._active_session_id)

    @property
    def any_running(self) -> bool:
        """是否存在任意会话正在后台执行。"""
        return bool(self.compacting) or any(rt.running for rt in self._runtimes.values())

    async def initialize(self) -> None:
        rt = self._get_active_runtime()
        if rt is not None:
            await self._ensure_initialized(rt)
        else:
            await self.assistant.agent.initialize()

    async def aclose(self) -> None:
        tasks: list[asyncio.Task[None]] = []
        for rt in list(self._runtimes.values()):
            self._reject_approvals_for(rt)
            if rt.running:
                rt.agent.abort()
            if rt.run_task is not None and not rt.run_task.done():
                rt.run_task.cancel()
                tasks.append(rt.run_task)
        for task in tasks:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        for rt in list(self._runtimes.values()):
            with contextlib.suppress(Exception):
                await rt.agent.aclose()
        await self.assistant.aclose()

    def health(self) -> HealthResponse:
        cfg = self.assistant.config
        active_rt = self._get_active_runtime()
        agent = active_rt.agent if active_rt is not None else self.assistant.agent
        profile = self.models.current if self.models else None
        return HealthResponse(
            project_id=self.project_id,
            writable=not cfg.read_only,
            session_writable=self.session_writable,
            model_configured=self.models is None or bool(profile and profile.key),
            profile={**profile.public(), "testing": profile.id in self.models.probes}
            if profile and self.models
            else None,
            workspace=str(self.assistant.workspace),
            provider=profile.provider if profile else cfg.provider,
            model=profile.model if profile else ("" if self.models else self.assistant.model_name),
            approval=cfg.approval,
            min_approval=self._min_policy,
            enable_shell=cfg.enable_shell,
            max_turns=cfg.max_turns,
            session_id=active_rt.session_id if active_rt is not None else None,
            running=active_rt.running if active_rt is not None else False,
            tool_count=len(agent.registry.list()),
            providers=sorted(PROVIDER_REGISTRY),
            running_sessions=self.running_session_ids(),
            pending_approvals=(self.list_pending_approvals(active_rt.session_id) if active_rt is not None else []),
        )

    def list_sessions(self) -> list[SessionSummary]:
        current_id = self._active_session_id
        running_ids = set(self.running_session_ids())
        metas = self.assistant.list_sessions()
        return [
            SessionSummary(
                id=m.id,
                name=m.name,
                created_at=m.created_at,
                entries=m.entries,
                is_active=(m.id == current_id),
                is_running=(m.id in running_ids),
            )
            for m in metas
        ]

    def get_session_messages(self, session_id: str | None = None) -> SessionMessagesResponse:
        rt = self._resolve_runtime_sync(session_id)
        msgs = rt.session.get_current_path_messages(hydrate_images=False)
        return SessionMessagesResponse(
            session_id=rt.session_id,
            messages=messages_to_timeline(msgs),
            event_seq=rt.last_persisted_seq,
        )

    def get_current_messages(self) -> SessionMessagesResponse:
        if self._active_session_id is None:
            return SessionMessagesResponse(session_id=None, messages=[], event_seq=0)
        return self.get_session_messages(self._active_session_id)

    def start_draft_session(self) -> SessionMessagesResponse:
        """切换到空白新对话草稿态（不落盘空文件，发送第一条消息时再自动创建会话）。"""
        self._active_session_id = None
        return SessionMessagesResponse(session_id=None, messages=[], event_seq=0)

    async def new_session(self) -> SessionMessagesResponse:
        session = self.assistant.session_store.create()
        rt = self._register_runtime(session)
        await self._ensure_initialized(rt)
        self._set_active_runtime(rt)
        return self.get_session_messages(rt.session_id)

    async def resume_session(self, session_id: str) -> SessionMessagesResponse:
        rt = self._resolve_runtime_sync(session_id)
        await self._ensure_initialized(rt)
        self._set_active_runtime(rt)
        return self.get_session_messages(rt.session_id)

    async def rename_session(self, session_id: str, name: str) -> SessionSummary:
        rt = self._resolve_runtime_sync(session_id)
        self._ensure_session_idle(rt.session_id)
        normalized = rt.session.set_name(name)
        return SessionSummary(
            id=rt.session_id,
            name=normalized,
            created_at=rt.session.created_at,
            entries=len(rt.session.tree.entries),
            is_active=(rt.session_id == self._active_session_id),
            is_running=rt.running,
        )

    async def delete_session(self, session_id: str) -> SessionMessagesResponse:
        resolved_id = self._match_cached_session_id(session_id) or session_id
        self._ensure_session_idle(resolved_id)
        deleting_current = self._active_session_id == resolved_id
        self.assistant.session_store.delete(session_id)
        removed = self._runtimes.pop(resolved_id, None)
        if removed is not None:
            self._reject_approvals_for(removed)
            with contextlib.suppress(Exception):
                await removed.agent.aclose()
        if deleting_current:
            self._active_session_id = None
            return SessionMessagesResponse(session_id=None, messages=[], event_seq=0)
        return self.get_current_messages()

    def list_tools(self) -> list[ToolInfo]:
        active_rt = self._get_active_runtime()
        agent = active_rt.agent if active_rt is not None else self.assistant.agent
        result: list[ToolInfo] = []
        for t in agent.registry.list():
            params = getattr(t, "parameters", None)
            result.append(
                ToolInfo(
                    name=t.name,
                    description=t.description,
                    prompt_snippet=t.prompt_snippet or "",
                    is_parallel_safe=bool(getattr(t, "is_parallel_safe", False)),
                    parameters=params if isinstance(params, dict) else {},
                )
            )
        return result

    async def update_config(self, patch: ConfigUpdateRequest) -> HealthResponse:
        if self.any_running:
            raise RunInProgressError(
                "An agent turn is currently running. Abort active runs before updating global config."
            )
        updates: dict[str, Any] = {}
        if patch.approval is not None:
            requested_rank = _APPROVAL_STRICTNESS.get(patch.approval, 1)
            if requested_rank < self._min_approval_rank:
                raise PermissionError(f"Cannot relax approval policy to '{patch.approval}' below server baseline.")
            updates["approval"] = patch.approval
        if patch.max_turns is not None:
            updates["max_turns"] = patch.max_turns
        if patch.enable_shell is not None:
            if patch.enable_shell and not self._allow_shell_baseline:
                raise PermissionError("Cannot enable shell tool: disabled by server startup policy.")
            updates["enable_shell"] = patch.enable_shell
        if updates:
            old_agents = [rt.agent for rt in self._runtimes.values()]
            self.assistant.update_config(**updates)
            for old_agent in old_agents:
                with contextlib.suppress(Exception):
                    await old_agent.aclose()
            for sid, rt in self._runtimes.items():
                rt.agent = self.assistant.create_agent_for_session(
                    rt.session,
                    confirm_fn=self._make_approval_handler(sid),
                )
                rt.initialized = False
            active_rt = self._get_active_runtime()
            if active_rt is not None:
                self._set_active_runtime(active_rt)
                await self._ensure_initialized(active_rt)
        return self.health()

    def clear_session(self, session_id: str | None = None) -> SessionMessagesResponse:
        if session_id is None and self._active_session_id is None:
            return SessionMessagesResponse(session_id=None, messages=[], event_seq=0)
        rt = self._resolve_runtime_sync(session_id)
        self._ensure_session_idle(rt.session_id)
        rt.agent.reset()
        rt.events.clear()
        rt.seq = 0
        rt.last_persisted_seq = 0
        return self.get_session_messages(rt.session_id)

    async def compact_session(
        self,
        instructions: str | None = None,
        *,
        session_id: str | None = None,
    ) -> dict[str, str]:
        if session_id is None and self._active_session_id is None:
            return {"status": "ok"}
        rt = self._resolve_runtime_sync(session_id)
        self._ensure_session_idle(rt.session_id)
        self.compacting.add(rt.session_id)
        try:
            async with self._model_scope(rt):
                await self._ensure_initialized(rt)
                await rt.agent.compact(instructions=instructions)
        finally:
            self.compacting.discard(rt.session_id)
        return {"status": "ok"}

    def abort(self, session_id: str | None = None) -> dict[str, Any]:
        sid = session_id if session_id is not None else self._active_session_id
        if not sid:
            return {"status": "ok", "session_id": None, "running": False}
        rt = self._runtimes.get(sid)
        if rt is not None:
            self._reject_approvals_for(rt)
            rt.agent.abort()
            return {"status": "ok", "session_id": sid, "running": rt.running}
        return {"status": "ok", "session_id": sid, "running": False}

    def list_pending_approvals(self, session_id: str | None = None) -> list[PendingApprovalInfo]:
        """返回指定会话（或全部会话）当前等待用户确认的审批请求列表。"""
        runtimes = (
            [self._runtimes[session_id]]
            if session_id is not None and session_id in self._runtimes
            else list(self._runtimes.values())
            if session_id is None
            else []
        )
        items: list[PendingApprovalInfo] = []
        for rt in runtimes:
            for item in rt.pending_approvals.values():
                if not item.future.done():
                    items.append(
                        PendingApprovalInfo(
                            approval_id=item.approval_id,
                            session_id=item.session_id,
                            tool_name=item.tool_name,
                            args=item.args,
                            timestamp=item.timestamp,
                        )
                    )
        return items

    def resolve_approval(self, approval_id: str, approved: bool) -> bool:
        """提交指定审批请求的决策结果；跨会话精准路由，若 ID 不存在或已完成则返回 False。"""
        sid = self._approval_index.pop(approval_id, None)
        if sid is None:
            return False
        rt = self._runtimes.get(sid)
        if rt is None:
            return False
        pending = rt.pending_approvals.pop(approval_id, None)
        if pending is None or pending.future.done():
            return False
        pending.future.set_result(approved)
        self._publish(
            rt,
            {
                "type": "approval_resolved",
                "timestamp": time.time(),
                "data": {
                    "approval_id": approval_id,
                    "session_id": sid,
                    "approved": approved,
                },
            },
        )
        return True

    def _model_scope(self, rt: _SessionRuntime) -> Any:
        if self.models is None:
            return contextlib.nullcontext()
        reference = f"{self.assistant.workspace} · {rt.session_id}"
        return self.models.bind(self.models.capture(reference), reference)

    async def start_chat(
        self, user_message: str, *, session_id: str | None = None, draft: bool = False
    ) -> _SessionRuntime:
        """在指定会话上启动后台推理任务；若当前处于无会话草稿态则延迟创建并落盘新会话。"""
        if self.models is not None and not self.assistant.config.read_only and self.running_session_ids():
            raise RunInProgressError("此项目已有任务运行中，请先查看任务或等待结束")
        if draft or (session_id is None and self._active_session_id is None):
            session = self.assistant.session_store.create()
            rt = self._register_runtime(session)
            self._set_active_runtime(rt)
        else:
            rt = self._resolve_runtime_sync(session_id)
        if rt.running or rt.session_id in self.compacting:
            raise RunInProgressError(f"An agent turn is already in progress for session '{rt.session_id}'.")
        scope = self._model_scope(rt)
        rt.running = True
        rt.seq = 0
        rt.last_persisted_seq = 0
        rt.events = []

        async def _producer() -> None:
            try:
                async with scope:
                    await self._ensure_initialized(rt)
                    async for event in rt.agent.prompt_stream(user_message):
                        payload = serialize_agent_event(event)
                        if payload is not None:
                            self._publish(rt, payload)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._publish(
                    rt,
                    {
                        "type": "error",
                        "timestamp": time.time(),
                        "data": {"message": "任务执行失败，请检查模型配置和工作区权限" if self.models else str(exc)},
                    },
                )
            finally:
                self._reject_approvals_for(rt)
                rt.running = False
                rt.run_task = None
                self._broadcast_close(rt)

        rt.run_task = asyncio.create_task(_producer())
        return rt

    async def stream_chat(self, user_message: str, *, session_id: str | None = None) -> AsyncIterator[dict[str, Any]]:
        """启动对话并订阅实时事件流；客户端断开时仅退订，不会强制杀死后台运行中的会话。"""
        rt = await self.start_chat(user_message, session_id=session_id)
        async for item in self.subscribe_session(rt.session_id, after_seq=0):
            yield item

    async def subscribe_session(
        self,
        session_id: str | None = None,
        *,
        after_seq: int = 0,
    ) -> AsyncIterator[dict[str, Any]]:
        """订阅指定会话当前/最近一次运行的事件流（支持通过 after_seq / Last-Event-ID 断线续传）。"""
        rt = self._resolve_runtime_sync(session_id)
        queue: asyncio.Queue[dict[str, Any] | None] | None = None
        if rt.running:
            queue = asyncio.Queue()
            rt.subscribers.add(queue)

        last_seq = after_seq
        snapshot = [ev for ev in rt.events if ev.get("seq", 0) > after_seq]
        try:
            for ev in snapshot:
                last_seq = max(last_seq, int(ev.get("seq", 0)))
                yield ev

            if queue is None:
                return

            while True:
                item = await queue.get()
                if item is None:
                    break
                seq = int(item.get("seq", 0))
                if seq <= last_seq:
                    continue
                last_seq = seq
                yield item
        finally:
            if queue is not None:
                rt.subscribers.discard(queue)

    # ── 内部协调逻辑 ──────────────────────────────────────────

    def _get_active_runtime(self) -> _SessionRuntime | None:
        if self._active_session_id is None:
            return None
        return self._runtimes.get(self._active_session_id)

    def _set_active_runtime(self, rt: _SessionRuntime) -> None:
        rt.last_accessed = time.monotonic()
        self._active_session_id = rt.session_id
        self.assistant.session = rt.session
        self.assistant.agent = rt.agent
        self._evict_idle_runtimes()

    def _evict_idle_runtimes(self) -> None:
        """按 LRU 淘汰超限的空闲非活跃会话运行时，防止长期运行内存无限增长。"""
        if len(self._runtimes) <= MAX_CACHED_RUNTIMES:
            return
        candidates = sorted(
            (
                rt
                for sid, rt in self._runtimes.items()
                if sid != self._active_session_id and not rt.running and not rt.subscribers and not rt.pending_approvals
            ),
            key=lambda rt: rt.last_accessed,
        )
        overflow = len(self._runtimes) - MAX_CACHED_RUNTIMES
        for rt in candidates[:overflow]:
            self._runtimes.pop(rt.session_id, None)

    def _register_runtime(self, session: Session) -> _SessionRuntime:
        sid = session.id
        existing = self._runtimes.get(sid)
        if existing is not None:
            existing.last_accessed = time.monotonic()
            return existing
        agent = self.assistant.create_agent_for_session(
            session,
            confirm_fn=self._make_approval_handler(sid),
        )
        rt = _SessionRuntime(session_id=sid, session=session, agent=agent)
        self._runtimes[sid] = rt
        self._evict_idle_runtimes()
        return rt

    def _match_cached_session_id(self, id_or_prefix: str) -> str | None:
        if id_or_prefix in self._runtimes:
            return id_or_prefix
        matches = [sid for sid in self._runtimes if sid.startswith(id_or_prefix)]
        if len(matches) == 1:
            return matches[0]
        return None

    def _resolve_runtime_sync(self, session_id: str | None) -> _SessionRuntime:
        if session_id is None:
            rt = self._get_active_runtime()
            if rt is None:
                raise ValueError("No active session.")
            rt.last_accessed = time.monotonic()
            return rt
        cached_id = self._match_cached_session_id(session_id)
        if cached_id is not None:
            rt = self._runtimes[cached_id]
            rt.last_accessed = time.monotonic()
            return rt
        session = self.assistant.session_store.open(session_id)
        return self._register_runtime(session)

    async def _ensure_initialized(self, rt: _SessionRuntime) -> None:
        if not rt.initialized:
            await rt.agent.initialize()
            rt.initialized = True

    def _ensure_session_idle(self, session_id: str) -> None:
        if self.is_session_running(session_id) or session_id in self.compacting:
            raise RunInProgressError(
                f"Session '{session_id}' has an active turn running. Abort it before modifying session state."
            )

    def _publish(self, rt: _SessionRuntime, event: dict[str, Any]) -> dict[str, Any]:
        rt.seq += 1
        if event.get("type") == "message_end":
            rt.last_persisted_seq = rt.seq
        enriched = {
            **event,
            "project_id": self.project_id,
            "seq": rt.seq,
            "session_id": rt.session_id,
        }
        rt.events.append(enriched)
        if len(rt.events) > MAX_EVENT_HISTORY:
            del rt.events[: len(rt.events) - MAX_EVENT_HISTORY]
        for sub in list(rt.subscribers):
            sub.put_nowait(enriched)
        return enriched

    def _broadcast_close(self, rt: _SessionRuntime) -> None:
        for sub in list(rt.subscribers):
            sub.put_nowait(None)

    def _make_approval_handler(self, session_id: str) -> Callable[[ToolCallHook], Any]:
        async def _handle_approval_request(hook: ToolCallHook) -> bool:
            rt = self._runtimes.get(session_id)
            if rt is None or not rt.running:
                return False

            approval_id = uuid4().hex[:12]
            now = time.time()
            loop = asyncio.get_running_loop()
            future: asyncio.Future[bool] = loop.create_future()
            pending = _PendingApproval(
                approval_id=approval_id,
                session_id=session_id,
                tool_name=hook.tool_name,
                args=dict(hook.args),
                timestamp=now,
                future=future,
            )
            rt.pending_approvals[approval_id] = pending
            self._approval_index[approval_id] = session_id

            self._publish(
                rt,
                {
                    "type": "approval_required",
                    "timestamp": now,
                    "data": {
                        "approval_id": approval_id,
                        "session_id": session_id,
                        "tool_name": hook.tool_name,
                        "args": hook.args,
                    },
                },
            )
            try:
                return await future
            finally:
                rt.pending_approvals.pop(approval_id, None)
                self._approval_index.pop(approval_id, None)

        return _handle_approval_request

    def _reject_approvals_for(self, rt: _SessionRuntime) -> None:
        for approval_id in list(rt.pending_approvals):
            pending = rt.pending_approvals.pop(approval_id, None)
            self._approval_index.pop(approval_id, None)
            if pending is not None and not pending.future.done():
                pending.future.set_result(False)
