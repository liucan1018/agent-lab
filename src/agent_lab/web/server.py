"""通过 FastAPI 提供 REST 接口、SSE 事件流和前端静态文件。"""

import argparse
import os
import secrets
import sys
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from core.loop import DEFAULT_MAX_TURNS
from llm.providers.registry import PROVIDER_REGISTRY

from ..app import CodingAssistantConfig
from .checkpoints import CheckpointStorageError
from .models import ModelForm
from .plans import PlanValidationError
from .projects import Pin, ProjectPath, Projects
from .schemas import (
    ApprovalDecisionRequest,
    ChatRequest,
    CheckpointCleanupRequest,
    CompactRequest,
    ConfigUpdateRequest,
    HealthResponse,
    PendingApprovalInfo,
    PlanConfirmRequest,
    QueueEnqueueRequest,
    QueueReorderRequest,
    SessionExportRequest,
    SessionForkRequest,
    SessionMessagesResponse,
    SessionRenameRequest,
    SessionRewindRequest,
    SessionSummary,
    SteerRequest,
    TaskKeepRequest,
    TaskRevertPreflightRequest,
    TaskRevertRequest,
    ToolInfo,
    format_sse,
)
from .service import RunInProgressError, SessionBranchError, WebAgentService, _UNSET
from .workspace_files import WorkspaceFileError, list_directory, preview_file, search_files


def _default_static_dir() -> Path | None:
    """默认查找仓库根目录下的 web/dist 构建产物。"""
    candidate = Path(__file__).resolve().parents[3] / "web" / "dist"
    return candidate if candidate.is_dir() else None


def create_app(
    service: WebAgentService | None = None,
    *,
    config: CodingAssistantConfig | None = None,
    static_dir: Path | None = None,
    allowed_roots: Sequence[Path] = (),
    data_dir: Path | None = None,
    cors_origins: Sequence[str] = ("http://localhost:5173", "http://127.0.0.1:5173"),
    auth_token: str | None = None,
) -> Any:
    """构建 FastAPI 应用实例，支持注入自定义 WebAgentService 以便测试或扩展。"""
    try:
        from fastapi import Depends, FastAPI, Header, HTTPException, Request
        from fastapi.exceptions import RequestValidationError
        from fastapi.middleware.cors import CORSMiddleware
        from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
        from fastapi.staticfiles import StaticFiles
    except ImportError as exc:
        raise RuntimeError(
            "Web server dependencies are missing. Run `uv sync` to install `fastapi` and `uvicorn`."
        ) from exc

    cfg = service.assistant.config if service else config or CodingAssistantConfig(approval="ask")
    projects = Projects(cfg, list(allowed_roots), data_dir, service)
    models = projects.models
    svc = projects.services[projects.default]

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await svc.initialize()
        try:
            yield
        finally:
            for mid in list(models.probes):
                models.cancel(mid)
            for item in projects.services.values():
                if item is not service:
                    await item.aclose()

    app = FastAPI(
        title="Agent Lab Web API",
        version="0.4.0",
        lifespan=lifespan,
    )
    app.state.service = svc

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cors_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    allowed_origins = set(cors_origins)

    @app.middleware("http")
    async def guard_api_security(request: Request, call_next: Any) -> Any:
        if request.url.path.startswith("/api/") and request.method != "OPTIONS":
            if auth_token:
                auth_header = request.headers.get("authorization", "")
                bearer = auth_header[7:].strip() if auth_header.lower().startswith("bearer ") else ""
                api_token = request.headers.get("x-api-token", "").strip()
                provided = bearer or api_token
                if not provided or not secrets.compare_digest(provided, auth_token):
                    return JSONResponse(
                        status_code=401,
                        content={"detail": "Unauthorized: invalid or missing API token."},
                    )
            elif request.method not in ("GET", "HEAD"):
                # 未启用令牌认证时，仍需校验请求来源以防跨站请求伪造。
                sec_fetch_site = request.headers.get("sec-fetch-site", "").lower()
                origin = request.headers.get("origin", "").strip()
                if sec_fetch_site == "cross-site" and origin not in allowed_origins:
                    return JSONResponse(
                        status_code=403,
                        content={"detail": "Forbidden: cross-site state-changing request rejected."},
                    )
                if origin and origin not in allowed_origins:
                    host_header = request.headers.get("host", "")
                    same_origin = origin in {f"http://{host_header}", f"https://{host_header}"}
                    if not same_origin:
                        return JSONResponse(
                            status_code=403,
                            content={"detail": "Forbidden: origin not allowed."},
                        )
        return await call_next(request)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
        # 默认 422 会原样包含出错的输入，模型表单可能有凭据。
        return JSONResponse(status_code=422, content={"detail": "参数无效，请检查必填字段和格式"})

    @app.exception_handler(OSError)
    async def storage_error(request: Request, exc: OSError) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": "请检查本地目录、权限和空间"})

    async def project_service(project_id: str | None = Header(None, alias="X-Project-Id")) -> WebAgentService:
        return projects.resolve(project_id)

    scoped_service = Depends(project_service)

    @app.get("/api/projects")
    async def get_projects() -> dict[str, Any]:
        return projects.catalog()

    @app.post("/api/projects/inspect")
    async def inspect_project(body: ProjectPath) -> dict[str, Any]:
        return projects.inspect(body.path)

    @app.post("/api/projects/open")
    async def open_project(body: ProjectPath) -> dict[str, Any]:
        return await projects.open(body)

    @app.patch("/api/projects/{pid}")
    async def pin_project(pid: str, body: Pin) -> dict[str, Any]:
        projects.pin(pid, body.pinned)
        return projects.catalog()

    @app.delete("/api/projects/{pid}")
    async def remove_project(pid: str) -> dict[str, Any]:
        await projects.remove(pid)
        return projects.catalog()

    @app.get("/api/models")
    async def get_models() -> dict[str, Any]:
        return models.catalog()

    @app.post("/api/models")
    async def save_model(body: ModelForm) -> dict[str, Any]:
        if auth_token and body.api_key and body.api_key.get_secret_value().strip() == auth_token:
            raise HTTPException(422, "Web 服务访问令牌不能用作模型密钥")
        models.save(body)
        return models.catalog()

    @app.post("/api/models/{mid}/select")
    async def select_model(mid: str, version: str) -> dict[str, Any]:
        models.get(mid, version)
        models.commit(models.profiles, mid)
        return models.catalog()

    @app.delete("/api/models/{mid}")
    async def delete_model(mid: str, version: str) -> dict[str, Any]:
        models.delete(mid, version)
        return models.catalog()

    @app.post("/api/models/{mid}/test")
    async def test_model(mid: str, version: str) -> dict[str, Any]:
        await models.test(models.get(mid, version))
        return models.catalog()

    @app.delete("/api/models/{mid}/test")
    async def cancel_test(mid: str, version: str) -> dict[str, Any]:
        models.get(mid, version)
        models.cancel(mid)
        return models.catalog()

    def require_storage(svc: WebAgentService) -> None:
        if not svc.session_writable:
            raise HTTPException(403, "会话目录不可写，仅支持浏览历史记录")

    def require_model(svc: WebAgentService, version: str | None = None) -> None:
        require_storage(svc)
        if svc.models and not (models.current and models.current.key):
            raise HTTPException(409, "尚未配置模型，请先设置密钥")
        if version and (not models.current or models.current.version != version):
            raise HTTPException(409, "模型已切换，请刷新并确认后再发送")

    @app.get("/api/health", response_model=HealthResponse)
    async def get_health(svc: WebAgentService = scoped_service) -> HealthResponse:
        return svc.health()

    @app.get("/api/sessions", response_model=list[SessionSummary])
    async def get_sessions(svc: WebAgentService = scoped_service) -> list[SessionSummary]:
        return svc.list_sessions()

    @app.post("/api/sessions", response_model=SessionMessagesResponse)
    async def create_session(svc: WebAgentService = scoped_service) -> SessionMessagesResponse:
        try:
            require_storage(svc)
            return await svc.new_session()
        except RunInProgressError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/sessions/draft", response_model=SessionMessagesResponse)
    async def start_draft_session(svc: WebAgentService = scoped_service) -> SessionMessagesResponse:
        return svc.start_draft_session()

    @app.get("/api/sessions/current/messages", response_model=SessionMessagesResponse)
    async def get_current_messages(svc: WebAgentService = scoped_service) -> SessionMessagesResponse:
        return svc.get_current_messages()

    @app.get("/api/sessions/search")
    async def search_sessions(
        q: str = "",
        scope: str = "active",
        limit: int = 50,
        svc: WebAgentService = scoped_service,
    ) -> dict[str, Any]:
        normalized_scope = scope if scope in ("active", "archived", "all") else "active"
        return svc.search_sessions(q, scope=normalized_scope, limit=limit)  # type: ignore[arg-type]

    @app.get("/api/sessions/{session_id}/messages", response_model=SessionMessagesResponse)
    async def get_session_messages(session_id: str, svc: WebAgentService = scoped_service) -> SessionMessagesResponse:
        try:
            return svc.get_session_messages(session_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/sessions/{session_id}/events")
    async def subscribe_session_events(
        session_id: str,
        after_seq: int = 0,
        task_id: str | None = None,
        last_event_id: str | None = Header(default=None, alias="Last-Event-ID"),
        svc: WebAgentService = scoped_service,
    ) -> StreamingResponse:
        effective_after = after_seq
        if last_event_id is not None:
            try:
                effective_after = max(effective_after, int(last_event_id.strip()))
            except ValueError:
                pass
        try:
            # 先验证会话存在，避免流启动后才报错
            svc.get_session_messages(session_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        async def _event_stream() -> AsyncIterator[str]:
            async for payload in svc.subscribe_session(
                session_id,
                after_seq=effective_after,
                expected_task_id=task_id,
            ):
                yield format_sse(payload)

        return StreamingResponse(
            _event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/sessions/{session_id}/resume", response_model=SessionMessagesResponse)
    async def resume_session(session_id: str, svc: WebAgentService = scoped_service) -> SessionMessagesResponse:
        try:
            return await svc.resume_session(session_id)
        except RunInProgressError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.patch("/api/sessions/{session_id}", response_model=SessionSummary)
    async def rename_session(
        session_id: str, body: SessionRenameRequest, svc: WebAgentService = scoped_service
    ) -> SessionSummary:
        try:
            require_storage(svc)
            name_arg: Any = body.name if "name" in body.model_fields_set else _UNSET
            return await svc.update_session(
                session_id,
                name=name_arg,
                pinned=body.pinned,
                archived=body.archived,
            )
        except RunInProgressError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    # 会话进度、任务队列、导出和分支管理

    @app.get("/api/sessions/{session_id}/telemetry")
    async def get_session_telemetry(session_id: str, svc: WebAgentService = scoped_service) -> dict[str, Any]:
        try:
            return svc.get_session_telemetry(session_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/sessions/{session_id}/steer")
    async def steer_session(
        session_id: str, body: SteerRequest, svc: WebAgentService = scoped_service
    ) -> dict[str, Any]:
        try:
            require_storage(svc)
            return svc.steer_session(
                session_id,
                body.message,
                client_request_id=body.client_request_id,
            )
        except RunInProgressError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/sessions/{session_id}/queue")
    async def get_session_queue(session_id: str, svc: WebAgentService = scoped_service) -> dict[str, Any]:
        try:
            return svc.get_queue(session_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/sessions/{session_id}/queue")
    async def enqueue_session_task(
        session_id: str, body: QueueEnqueueRequest, svc: WebAgentService = scoped_service
    ) -> dict[str, Any]:
        require_model(svc)
        try:
            return await svc.enqueue_task(
                session_id,
                body.message,
                mode=body.mode,
                context_refs=[ref.model_dump() for ref in body.context_refs],
                client_request_id=body.client_request_id,
            )
        except RunInProgressError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.patch("/api/sessions/{session_id}/queue/reorder")
    async def reorder_session_queue(
        session_id: str, body: QueueReorderRequest, svc: WebAgentService = scoped_service
    ) -> dict[str, Any]:
        try:
            return svc.reorder_queue(session_id, body.queue_ids)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.delete("/api/sessions/{session_id}/queue/{queue_id}")
    async def cancel_session_queue_item(
        session_id: str, queue_id: str, svc: WebAgentService = scoped_service
    ) -> dict[str, Any]:
        try:
            return svc.cancel_queued_task(session_id, queue_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/sessions/{session_id}/queue/resume")
    async def resume_session_queue(session_id: str, svc: WebAgentService = scoped_service) -> dict[str, Any]:
        require_model(svc)
        try:
            return await svc.resume_queue(session_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/sessions/{session_id}/queue/clear")
    async def clear_session_queue(session_id: str, svc: WebAgentService = scoped_service) -> dict[str, Any]:
        try:
            return svc.clear_queue_items(session_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/sessions/{session_id}/export")
    async def export_session(
        session_id: str, body: SessionExportRequest | None = None, svc: WebAgentService = scoped_service
    ) -> dict[str, Any]:
        req = body or SessionExportRequest()
        try:
            return svc.export_session(
                session_id,
                include_reasoning=req.include_reasoning,
                include_tool_outputs=req.include_tool_outputs,
                include_attachments=req.include_attachments,
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/sessions/{session_id}/fork")
    async def fork_session(
        session_id: str, body: SessionForkRequest, svc: WebAgentService = scoped_service
    ) -> dict[str, Any]:
        try:
            require_storage(svc)
            return await svc.fork_session(session_id, body.entry_id, name=body.name)
        except (RunInProgressError, SessionBranchError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/sessions/{session_id}/rewind/preview")
    async def preview_rewind_session(
        session_id: str, body: SessionRewindRequest, svc: WebAgentService = scoped_service
    ) -> dict[str, Any]:
        try:
            return svc.preview_rewind_session(session_id, body.entry_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/sessions/{session_id}/rewind", response_model=SessionMessagesResponse)
    async def rewind_session(
        session_id: str, body: SessionRewindRequest, svc: WebAgentService = scoped_service
    ) -> SessionMessagesResponse:
        try:
            require_storage(svc)
            return await svc.rewind_session(session_id, body.entry_id)
        except (RunInProgressError, SessionBranchError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/sessions/{session_id}/branches")
    async def list_session_branches(session_id: str, svc: WebAgentService = scoped_service) -> list[dict[str, Any]]:
        try:
            return svc.list_session_branches(session_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.delete("/api/sessions/{session_id}", response_model=SessionMessagesResponse)
    async def delete_session(session_id: str, svc: WebAgentService = scoped_service) -> SessionMessagesResponse:
        try:
            require_storage(svc)
            return await svc.delete_session(session_id)
        except RunInProgressError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/tools", response_model=list[ToolInfo])
    async def get_tools(svc: WebAgentService = scoped_service) -> list[ToolInfo]:
        return svc.list_tools()

    @app.patch("/api/config", response_model=HealthResponse)
    async def patch_config(body: ConfigUpdateRequest, svc: WebAgentService = scoped_service) -> HealthResponse:
        try:
            return await svc.update_config(body)
        except RunInProgressError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    @app.post("/api/chat/stream")
    async def stream_chat(body: ChatRequest, svc: WebAgentService = scoped_service) -> StreamingResponse:
        require_model(svc, body.model_version)
        try:
            rt = await svc.start_chat(
                body.message,
                session_id=body.session_id,
                draft=body.draft,
                mode=body.mode,
                plan_id=body.plan_id,
                plan_version=body.plan_version,
                acknowledge_plan_changes=body.acknowledge_plan_changes,
                client_request_id=body.client_request_id,
                context_refs=[ref.model_dump() for ref in body.context_refs],
            )
        except RunInProgressError as exc:
            raise HTTPException(409, str(exc)) from exc
        except PlanValidationError as exc:
            raise HTTPException(409, str(exc)) from exc
        except WorkspaceFileError as exc:
            raise HTTPException(exc.status_code, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(404, "未找到当前项目的会话") from exc

        start_seq = rt.stream.run_start_seq
        started_task_id = rt.active_task_id

        async def _event_stream() -> AsyncIterator[str]:
            async for payload in svc.subscribe_session(
                rt.session_id, after_seq=start_seq, expected_task_id=started_task_id
            ):
                yield format_sse(payload)

        return StreamingResponse(
            _event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/chat/abort")
    async def abort_chat(session_id: str | None = None, svc: WebAgentService = scoped_service) -> dict[str, Any]:
        return svc.abort(session_id)

    @app.post("/api/chat/clear", response_model=SessionMessagesResponse)
    async def clear_chat(
        session_id: str | None = None, svc: WebAgentService = scoped_service
    ) -> SessionMessagesResponse:
        try:
            require_storage(svc)
            return svc.clear_session(session_id)
        except RunInProgressError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/chat/compact")
    async def compact_chat(
        body: CompactRequest | None = None, session_id: str | None = None, svc: WebAgentService = scoped_service
    ) -> dict[str, Any]:
        try:
            require_model(svc)
            return await svc.compact_session(
                body.instructions if body else None,
                session_id=session_id,
            )
        except RunInProgressError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/approvals", response_model=list[PendingApprovalInfo])
    async def list_approvals(
        session_id: str | None = None, svc: WebAgentService = scoped_service
    ) -> list[PendingApprovalInfo]:
        return svc.list_pending_approvals(session_id)

    @app.post("/api/approvals/{approval_id}")
    async def submit_approval(
        approval_id: str, body: ApprovalDecisionRequest, svc: WebAgentService = scoped_service
    ) -> dict[str, Any]:
        result = svc.resolve_approval_detailed(approval_id, body.approved, reason=body.reason)
        status = result["status"]
        if status == "not_found":
            raise HTTPException(status_code=404, detail=f"Pending approval not found: {approval_id}")
        if status == "already_resolved":
            raise HTTPException(status_code=409, detail=f"Approval already resolved: {approval_id}")
        if status == "expired":
            raise HTTPException(status_code=409, detail=result.get("reason") or "Approval expired")
        return result

    # 只读文件浏览与预览

    @app.get("/api/files/tree")
    async def get_files_tree(
        path: str = ".",
        query: str = "",
        show_hidden: bool = False,
        svc: WebAgentService = scoped_service,
    ) -> dict[str, Any]:
        try:
            if query.strip():
                return search_files(svc.assistant.workspace, query, raw_path=path)
            return list_directory(svc.assistant.workspace, path, show_hidden=show_hidden)
        except WorkspaceFileError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    @app.get("/api/files/preview")
    async def get_file_preview(
        path: str,
        start_line: int = 1,
        end_line: int | None = None,
        svc: WebAgentService = scoped_service,
    ) -> dict[str, Any]:
        try:
            return preview_file(svc.assistant.workspace, path, start_line=start_line, end_line=end_line)
        except WorkspaceFileError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    # 计划管理

    @app.get("/api/plans")
    async def list_plans(
        session_id: str | None = None, svc: WebAgentService = scoped_service
    ) -> list[dict[str, Any]]:
        return svc.plans.list_plans(session_id)

    @app.get("/api/plans/{plan_id}")
    async def get_plan(
        plan_id: str, version: int | None = None, svc: WebAgentService = scoped_service
    ) -> dict[str, Any]:
        plan = svc.plans.get_plan(plan_id, version)
        if plan is None:
            raise HTTPException(status_code=404, detail=f"Plan not found: {plan_id}")
        return svc.plans.serialize_plan(plan)

    @app.post("/api/plans/{plan_id}/confirm")
    async def confirm_plan(
        plan_id: str, body: PlanConfirmRequest, svc: WebAgentService = scoped_service
    ) -> dict[str, Any]:
        try:
            plan = svc.plans.confirm_plan(
                plan_id,
                body.version,
                project_id=svc.project_id,
                acknowledge_changes=body.acknowledge_changes,
            )
            return svc.plans.serialize_plan(plan)
        except PlanValidationError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/plans/{plan_id}/cancel")
    async def cancel_plan(plan_id: str, svc: WebAgentService = scoped_service) -> dict[str, Any]:
        try:
            return svc.plans.cancel_plan(plan_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    # 任务变更、撤销与检查点清理

    @app.get("/api/tasks")
    async def list_tasks(
        session_id: str | None = None,
        include_all: bool = False,
        svc: WebAgentService = scoped_service,
    ) -> list[dict[str, Any]]:
        return [
            svc.checkpoints.serialize_task(t)
            for t in svc.checkpoints.list_tasks(session_id, include_all=include_all)
        ]

    @app.get("/api/tasks/{task_id}")
    async def get_task(task_id: str, svc: WebAgentService = scoped_service) -> dict[str, Any]:
        task = svc.checkpoints.get_task(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail=f"Task not found: {task_id}")
        return svc.checkpoints.serialize_task(task)

    @app.get("/api/tasks/{task_id}/diff")
    async def get_task_diff(
        task_id: str,
        path: str,
        offset: int = 0,
        limit: int = 400,
        svc: WebAgentService = scoped_service,
    ) -> dict[str, Any]:
        try:
            return svc.checkpoints.get_file_diff(task_id, path, offset=offset, limit=limit)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/tasks/{task_id}/keep")
    async def keep_task_changes(
        task_id: str, body: TaskKeepRequest | None = None, svc: WebAgentService = scoped_service
    ) -> dict[str, Any]:
        try:
            return svc.checkpoints.keep_changes(task_id, body.paths if body else None)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except CheckpointStorageError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/api/tasks/{task_id}/revert/preflight")
    async def preflight_task_revert(
        task_id: str, body: TaskRevertPreflightRequest | None = None, svc: WebAgentService = scoped_service
    ) -> dict[str, Any]:
        try:
            return svc.checkpoints.preflight_revert(task_id, body.paths if body else None)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/tasks/{task_id}/revert")
    async def execute_task_revert(
        task_id: str, body: TaskRevertRequest | None = None, svc: WebAgentService = scoped_service
    ) -> dict[str, Any]:
        req = body or TaskRevertRequest()
        try:
            return svc.checkpoints.execute_revert(
                task_id,
                req.paths,
                allow_partial=req.allow_partial,
                confirm_delete_new=req.confirm_delete_new,
                expected_fingerprints=req.expected_fingerprints,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/checkpoints/storage")
    async def get_checkpoint_storage(svc: WebAgentService = scoped_service) -> dict[str, Any]:
        return svc.checkpoints.storage_info()

    @app.post("/api/checkpoints/cleanup")
    async def cleanup_checkpoints(
        body: CheckpointCleanupRequest | None = None, svc: WebAgentService = scoped_service
    ) -> dict[str, Any]:
        req = body or CheckpointCleanupRequest()
        return svc.checkpoints.cleanup(only_expired=req.only_expired)

    resolved_static = static_dir if static_dir is not None else _default_static_dir()
    if resolved_static and resolved_static.is_dir():
        assets_dir = resolved_static / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        index_html = resolved_static / "index.html"
        if index_html.is_file():
            static_root = resolved_static.resolve()

            @app.get("/{full_path:path}")
            async def serve_spa(full_path: str) -> FileResponse:
                if full_path.startswith("api/"):
                    raise HTTPException(status_code=404, detail="Not found")
                if full_path:
                    try:
                        candidate = (static_root / full_path).resolve()
                    except OSError:
                        candidate = None
                    if candidate is not None and candidate.is_relative_to(static_root) and candidate.is_file():
                        return FileResponse(candidate)
                return FileResponse(index_html)

    return app


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-lab-web",
        description="Start the Agent Lab Web backend (FastAPI + Uvicorn).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000).")
    parser.add_argument(
        "--allow-root", type=Path, action="append", default=[], help="Additional project root (repeatable)."
    )
    parser.add_argument("-w", "--workspace", type=Path, default=Path("."), help="Workspace directory root.")
    parser.add_argument(
        "--provider",
        choices=sorted(PROVIDER_REGISTRY),
        default="openai",
        help="Model provider (default: openai).",
    )
    parser.add_argument("-m", "--model", help="Model name.")
    parser.add_argument("--base-url", help="Optional custom OpenAI-compatible base URL.")
    parser.add_argument("-r", "--resume", help="Resume an existing session by ID or unique prefix.")
    parser.add_argument(
        "--approval",
        choices=("auto", "safe", "ask"),
        default="ask",
        help="Tool approval policy (default: ask).",
    )
    parser.add_argument("--no-shell", action="store_true", help="Disable the bash tool.")
    parser.add_argument("--max-turns", type=int, default=DEFAULT_MAX_TURNS, help="Maximum turns per request.")
    parser.add_argument(
        "--auth-token",
        default=os.environ.get("AGENT_LAB_WEB_TOKEN"),
        help="Optional bearer/API token to protect /api/* endpoints (or set AGENT_LAB_WEB_TOKEN).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        import uvicorn
    except ImportError:
        sys.stderr.write("Error: uvicorn is not installed. Run `uv sync` first.\n")
        return 2

    if args.host not in ("127.0.0.1", "localhost", "::1") and not args.auth_token:
        sys.stderr.write(
            f"Error: refusing to bind non-loopback host '{args.host}' without --auth-token (or AGENT_LAB_WEB_TOKEN).\n"
        )
        return 2

    config = CodingAssistantConfig(
        workspace=args.workspace,
        provider=args.provider,
        model=args.model,
        base_url=args.base_url,
        approval=args.approval,
        enable_shell=not args.no_shell,
        max_turns=max(1, args.max_turns),
        session_id=args.resume,
    )
    try:
        app = create_app(config=config, auth_token=args.auth_token, allowed_roots=args.allow_root)
    except (ValueError, RuntimeError, OSError) as exc:
        sys.stderr.write(f"Error: {exc}\n")
        return 2

    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
