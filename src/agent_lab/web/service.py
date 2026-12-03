"""Web 后端核心服务层：封装 CodingAssistant 生命周期、SSE 事件流与交互式审批队列。"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import AsyncIterator
from dataclasses import replace
from typing import Any
from uuid import uuid4

from core.hooks import ToolCallHook
from llm.providers.registry import PROVIDER_REGISTRY

from ..app import CodingAssistant, CodingAssistantConfig
from .schemas import (
    ConfigUpdateRequest,
    HealthResponse,
    SessionMessagesResponse,
    SessionSummary,
    ToolInfo,
    messages_to_timeline,
    serialize_agent_event,
)


class RunInProgressError(RuntimeError):
    """已有对话轮次正在执行时抛出的冲突异常。"""


class WebAgentService:
    """面向 Web API 的 Agent 运行时协调服务（框架无关，可直接单测）。"""

    def __init__(
        self,
        config: CodingAssistantConfig | None = None,
        *,
        assistant: CodingAssistant | None = None,
        llm: Any | None = None,
    ) -> None:
        self._active_queue: asyncio.Queue[dict[str, Any] | None] | None = None
        self._pending_approvals: dict[str, asyncio.Future[bool]] = {}
        self._run_lock = asyncio.Lock()
        self._running = False

        if assistant is not None:
            self.assistant = assistant
            self.assistant._confirm_fn = self._handle_approval_request
            self.assistant.agent = self.assistant._build_agent(self.assistant.session)
        else:
            self.assistant = CodingAssistant(
                config or CodingAssistantConfig(),
                llm=llm,
                confirm_fn=self._handle_approval_request,
            )

    async def initialize(self) -> None:
        await self.assistant.initialize()

    async def aclose(self) -> None:
        self._reject_all_approvals()
        await self.assistant.aclose()

    @property
    def is_running(self) -> bool:
        return self._running

    def health(self) -> HealthResponse:
        cfg = self.assistant.config
        return HealthResponse(
            workspace=str(self.assistant.workspace),
            provider=cfg.provider,
            model=self.assistant.model_name,
            approval=cfg.approval,
            enable_shell=cfg.enable_shell,
            max_turns=cfg.max_turns,
            session_id=self.assistant.session.id,
            running=self._running,
            tool_count=len(self.assistant.list_tools()),
            providers=sorted(PROVIDER_REGISTRY),
        )

    def list_sessions(self) -> list[SessionSummary]:
        current_id = self.assistant.session.id
        metas = self.assistant.list_sessions()
        return [
            SessionSummary(
                id=m.id,
                created_at=m.created_at,
                entries=m.entries,
                is_active=(m.id == current_id),
            )
            for m in metas
        ]

    def get_current_messages(self) -> SessionMessagesResponse:
        msgs = self.assistant.session.get_current_path_messages(hydrate_images=False)
        return SessionMessagesResponse(
            session_id=self.assistant.session.id,
            messages=messages_to_timeline(msgs),
        )

    async def new_session(self) -> SessionMessagesResponse:
        self._ensure_idle()
        self.assistant.new_session()
        await self.assistant.initialize()
        return self.get_current_messages()

    async def resume_session(self, session_id: str) -> SessionMessagesResponse:
        self._ensure_idle()
        self.assistant.resume_session(session_id)
        await self.assistant.initialize()
        return self.get_current_messages()

    async def delete_session(self, session_id: str) -> SessionMessagesResponse:
        self._ensure_idle()
        deleting_current = self.assistant.session.id == session_id
        self.assistant.session_store.delete(session_id)
        if deleting_current:
            self.assistant.new_session()
            await self.assistant.initialize()
        return self.get_current_messages()

    def list_tools(self) -> list[ToolInfo]:
        result: list[ToolInfo] = []
        for t in self.assistant.list_tools():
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
        self._ensure_idle()
        updates: dict[str, Any] = {}
        if patch.approval is not None:
            updates["approval"] = patch.approval
        if patch.max_turns is not None:
            updates["max_turns"] = patch.max_turns
        if patch.enable_shell is not None:
            updates["enable_shell"] = patch.enable_shell
        if updates:
            self.assistant.config = replace(self.assistant.config, **updates)
            self.assistant.agent = self.assistant._build_agent(self.assistant.session)
            await self.assistant.initialize()
        return self.health()

    def clear_session(self) -> SessionMessagesResponse:
        self._ensure_idle()
        self.assistant.reset()
        return self.get_current_messages()

    async def compact_session(self, instructions: str | None = None) -> dict[str, str]:
        self._ensure_idle()
        await self.assistant.compact(instructions=instructions)
        return {"status": "ok"}

    def abort(self) -> dict[str, Any]:
        self._reject_all_approvals()
        self.assistant.abort()
        return {"status": "ok", "running": self._running}

    def resolve_approval(self, approval_id: str, approved: bool) -> bool:
        """提交指定审批请求的决策结果；若 ID 不存在或已完成则返回 False。"""
        future = self._pending_approvals.pop(approval_id, None)
        if future is None or future.done():
            return False
        future.set_result(approved)
        if self._active_queue is not None:
            self._active_queue.put_nowait(
                {
                    "type": "approval_resolved",
                    "timestamp": time.time(),
                    "data": {"approval_id": approval_id, "approved": approved},
                }
            )
        return True

    async def _handle_approval_request(self, hook: ToolCallHook) -> bool:
        """由 ToolCallHook 触发：推送 approval_required 事件并异步等待前端用户决策。"""
        queue = self._active_queue
        if queue is None:
            return False

        approval_id = uuid4().hex[:12]
        loop = asyncio.get_running_loop()
        future: asyncio.Future[bool] = loop.create_future()
        self._pending_approvals[approval_id] = future

        queue.put_nowait(
            {
                "type": "approval_required",
                "timestamp": time.time(),
                "data": {
                    "approval_id": approval_id,
                    "tool_name": hook.tool_name,
                    "args": hook.args,
                },
            }
        )
        try:
            return await future
        finally:
            self._pending_approvals.pop(approval_id, None)

    def _reject_all_approvals(self) -> None:
        for approval_id in list(self._pending_approvals):
            future = self._pending_approvals.pop(approval_id, None)
            if future is not None and not future.done():
                future.set_result(False)

    def _ensure_idle(self) -> None:
        if self._running:
            raise RunInProgressError("An agent turn is currently running. Abort it before switching state.")

    async def stream_chat(self, user_message: str) -> AsyncIterator[dict[str, Any]]:
        """执行一轮对话并以异步迭代器实时产出标准化事件字典（供 SSE 层推送）。"""
        if self._run_lock.locked():
            raise RunInProgressError("An agent turn is already in progress.")

        async with self._run_lock:
            queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
            self._active_queue = queue
            self._running = True

            async def _producer() -> None:
                try:
                    async for event in self.assistant.prompt_stream(user_message):
                        payload = serialize_agent_event(event)
                        if payload is not None:
                            await queue.put(payload)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    await queue.put(
                        {
                            "type": "error",
                            "timestamp": time.time(),
                            "data": {"message": str(exc)},
                        }
                    )
                finally:
                    await queue.put(None)

            task = asyncio.create_task(_producer())
            try:
                while True:
                    item = await queue.get()
                    if item is None:
                        break
                    yield item
            finally:
                self._reject_all_approvals()
                if not task.done():
                    self.assistant.abort()
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await task
                self._active_queue = None
                self._running = False
