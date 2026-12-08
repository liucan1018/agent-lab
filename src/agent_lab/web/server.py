"""FastAPI + Uvicorn Web 服务入口：提供 REST API、SSE 事件流与前端静态产物托管。"""

from __future__ import annotations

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
from .schemas import (
    ApprovalDecisionRequest,
    ChatRequest,
    CompactRequest,
    ConfigUpdateRequest,
    HealthResponse,
    PendingApprovalInfo,
    SessionMessagesResponse,
    SessionRenameRequest,
    SessionSummary,
    ToolInfo,
    format_sse,
)
from .service import RunInProgressError, WebAgentService


def _default_static_dir() -> Path | None:
    """默认查找仓库根目录下的 web/dist 构建产物。"""
    candidate = Path(__file__).resolve().parents[3] / "web" / "dist"
    return candidate if candidate.is_dir() else None


def create_app(
    service: WebAgentService | None = None,
    *,
    config: CodingAssistantConfig | None = None,
    static_dir: Path | None = None,
    cors_origins: Sequence[str] = ("http://localhost:5173", "http://127.0.0.1:5173"),
    auth_token: str | None = None,
) -> Any:
    """构建 FastAPI 应用实例，支持注入自定义 WebAgentService 以便测试或扩展。"""
    try:
        from fastapi import FastAPI, Header, HTTPException, Request
        from fastapi.middleware.cors import CORSMiddleware
        from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
        from fastapi.staticfiles import StaticFiles
    except ImportError as exc:
        raise RuntimeError(
            "Web server dependencies are missing. Run `uv sync` to install `fastapi` and `uvicorn`."
        ) from exc

    svc = service if service is not None else WebAgentService(config or CodingAssistantConfig())
    owns_service = service is None

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await svc.initialize()
        try:
            yield
        finally:
            if owns_service:
                await svc.aclose()

    app = FastAPI(
        title="Agent Lab Web API",
        version="0.1.0",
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
                # 无 Token 模式下拦截跨站简单请求（CSRF），仅允许同源或显式配置的 CORS 来源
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

    @app.get("/api/health", response_model=HealthResponse)
    async def get_health() -> HealthResponse:
        return svc.health()

    @app.get("/api/sessions", response_model=list[SessionSummary])
    async def get_sessions() -> list[SessionSummary]:
        return svc.list_sessions()

    @app.post("/api/sessions", response_model=SessionMessagesResponse)
    async def create_session() -> SessionMessagesResponse:
        try:
            return await svc.new_session()
        except RunInProgressError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/sessions/draft", response_model=SessionMessagesResponse)
    async def start_draft_session() -> SessionMessagesResponse:
        return svc.start_draft_session()

    @app.get("/api/sessions/current/messages", response_model=SessionMessagesResponse)
    async def get_current_messages() -> SessionMessagesResponse:
        return svc.get_current_messages()

    @app.get("/api/sessions/{session_id}/messages", response_model=SessionMessagesResponse)
    async def get_session_messages(session_id: str) -> SessionMessagesResponse:
        try:
            return svc.get_session_messages(session_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/sessions/{session_id}/events")
    async def subscribe_session_events(
        session_id: str,
        after_seq: int = 0,
        last_event_id: str | None = Header(default=None, alias="Last-Event-ID"),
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
            async for payload in svc.subscribe_session(session_id, after_seq=effective_after):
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
    async def resume_session(session_id: str) -> SessionMessagesResponse:
        try:
            return await svc.resume_session(session_id)
        except RunInProgressError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.patch("/api/sessions/{session_id}", response_model=SessionSummary)
    async def rename_session(session_id: str, body: SessionRenameRequest) -> SessionSummary:
        try:
            return await svc.rename_session(session_id, body.name)
        except RunInProgressError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.delete("/api/sessions/{session_id}", response_model=SessionMessagesResponse)
    async def delete_session(session_id: str) -> SessionMessagesResponse:
        try:
            return await svc.delete_session(session_id)
        except RunInProgressError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/tools", response_model=list[ToolInfo])
    async def get_tools() -> list[ToolInfo]:
        return svc.list_tools()

    @app.patch("/api/config", response_model=HealthResponse)
    async def patch_config(body: ConfigUpdateRequest) -> HealthResponse:
        try:
            return await svc.update_config(body)
        except RunInProgressError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    @app.post("/api/chat/stream")
    async def stream_chat(body: ChatRequest) -> StreamingResponse:
        target_sid = body.session_id or svc.active_session_id
        if target_sid and svc.is_session_running(target_sid):
            raise HTTPException(
                status_code=409,
                detail=f"An agent turn is already in progress for session '{target_sid}'.",
            )

        async def _event_stream() -> AsyncIterator[str]:
            async for payload in svc.stream_chat(body.message, session_id=body.session_id):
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
    async def abort_chat(session_id: str | None = None) -> dict[str, Any]:
        return svc.abort(session_id)

    @app.post("/api/chat/clear", response_model=SessionMessagesResponse)
    async def clear_chat(session_id: str | None = None) -> SessionMessagesResponse:
        try:
            return svc.clear_session(session_id)
        except RunInProgressError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/chat/compact")
    async def compact_chat(
        body: CompactRequest | None = None,
        session_id: str | None = None,
    ) -> dict[str, str]:
        try:
            return await svc.compact_session(
                body.instructions if body else None,
                session_id=session_id,
            )
        except RunInProgressError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/approvals", response_model=list[PendingApprovalInfo])
    async def list_approvals(session_id: str | None = None) -> list[PendingApprovalInfo]:
        return svc.list_pending_approvals(session_id)

    @app.post("/api/approvals/{approval_id}")
    async def submit_approval(approval_id: str, body: ApprovalDecisionRequest) -> dict[str, Any]:
        ok = svc.resolve_approval(approval_id, body.approved)
        if not ok:
            raise HTTPException(status_code=404, detail=f"Pending approval not found: {approval_id}")
        return {"status": "ok", "approval_id": approval_id, "approved": body.approved}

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
                    if (
                        candidate is not None
                        and candidate.is_relative_to(static_root)
                        and candidate.is_file()
                    ):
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
        default="safe",
        help="Tool approval policy (default: safe).",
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
            f"Error: refusing to bind non-loopback host '{args.host}' without --auth-token "
            "(or AGENT_LAB_WEB_TOKEN).\n"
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
        app = create_app(config=config, auth_token=args.auth_token)
    except (ValueError, RuntimeError, OSError) as exc:
        sys.stderr.write(f"Error: {exc}\n")
        return 2

    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
