"""验证会话管理、事件回放和异步工具审批。"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from agent_lab.app import CodingAssistant, CodingAssistantConfig
from agent_lab.web.schemas import ConfigUpdateRequest, format_sse, messages_to_timeline
from agent_lab.web.service import WebAgentService
from tests.core.fakes import FakeLLM
from core.ecosystem import AgentEcosystem
from llm.models import Message, Response, ToolCall


def _make_service(tmp_path: Path, responses: list[Response], *, approval: str = "auto") -> WebAgentService:
    llm = FakeLLM(responses)
    assistant = CodingAssistant(
        CodingAssistantConfig(workspace=tmp_path, approval=approval),  # type: ignore[arg-type]
        llm=llm,
        ecosystem=AgentEcosystem.empty(),
    )
    return WebAgentService(assistant=assistant)


def test_web_service_stream_sessions_and_timeline(tmp_path: Path) -> None:
    (tmp_path / "demo.txt").write_text("hello\n", encoding="utf-8")

    async def run() -> None:
        svc = _make_service(
            tmp_path,
            [
                Response(
                    content="Let me inspect demo.txt.",
                    reasoning_content="Need to read demo.txt first.",
                    model="fake",
                    tool_calls=[ToolCall(id="tc-1", name="read_file", args={"path": "demo.txt"})],
                    finish_reason="tool_calls",
                ),
                Response(
                    content="The file contains hello.",
                    model="fake",
                    finish_reason="stop",
                ),
            ],
        )
        await svc.initialize()

        health = svc.health()
        assert health.status == "ok"
        assert health.running is False
        assert health.tool_count >= 6

        events = [ev async for ev in svc.stream_chat("Read demo.txt")]
        event_types = [ev["type"] for ev in events]
        assert "agent_start" in event_types
        assert "message_delta" in event_types
        assert "tool_start" in event_types
        assert "tool_end" in event_types
        assert "agent_end" in event_types

        sse_frame = format_sse(events[0])
        assert sse_frame.startswith("event: agent_start\ndata: ")
        assert sse_frame.endswith("\n\n")

        # 工具结果合并到发起调用的助手消息中，因此时间线只有三条消息。
        history = svc.get_current_messages()
        assert history.session_id == health.session_id
        assert len(history.messages) == 3
        assert history.messages[0].role == "user"
        assert history.messages[1].role == "assistant"
        assert history.messages[1].reasoning == "Need to read demo.txt first."
        assert len(history.messages[1].tool_calls) == 1
        assert history.messages[1].tool_calls[0].id == "tc-1"
        assert history.messages[1].tool_calls[0].status == "completed"
        assert "hello" in (history.messages[1].tool_calls[0].result or "")
        assert history.messages[2].content == "The file contains hello."

        old_id = history.session_id
        new_res = await svc.new_session()
        assert new_res.session_id != old_id
        assert new_res.messages == []

        sessions = svc.list_sessions()
        assert len(sessions) >= 2
        assert any(s.id == new_res.session_id and s.is_active for s in sessions)

        resumed = await svc.resume_session(old_id)
        assert resumed.session_id == old_id
        assert len(resumed.messages) == 3

        after_delete = await svc.delete_session(old_id)
        assert after_delete.session_id != old_id

        updated = await svc.update_config(ConfigUpdateRequest(approval="ask", max_turns=12))
        assert updated.approval == "ask"
        assert updated.max_turns == 12

    asyncio.run(run())


def test_web_service_interactive_approval_flow(tmp_path: Path) -> None:
    async def run() -> None:
        svc_allow = _make_service(
            tmp_path,
            [
                Response(
                    content="",
                    model="fake",
                    tool_calls=[
                        ToolCall(
                            id="call-write",
                            name="write_file",
                            args={"path": "created.txt", "content": "approved!"},
                        )
                    ],
                    finish_reason="tool_calls",
                ),
                Response(content="Created successfully.", model="fake", finish_reason="stop"),
            ],
            approval="ask",
        )
        await svc_allow.initialize()

        collected: list[dict] = []
        async for ev in svc_allow.stream_chat("create created.txt"):
            collected.append(ev)
            if ev["type"] == "approval_required":
                approval_id = ev["data"]["approval_id"]
                assert ev["data"]["tool_name"] == "write_file"
                assert svc_allow.resolve_approval(approval_id, True) is True

        assert any(e["type"] == "approval_resolved" and e["data"]["approved"] is True for e in collected)
        assert (tmp_path / "created.txt").read_text(encoding="utf-8") == "approved!"

        svc_deny = _make_service(
            tmp_path,
            [
                Response(
                    content="",
                    model="fake",
                    tool_calls=[
                        ToolCall(
                            id="call-deny",
                            name="write_file",
                            args={"path": "blocked.txt", "content": "nope"},
                        )
                    ],
                    finish_reason="tool_calls",
                ),
                Response(content="Understood, not written.", model="fake", finish_reason="stop"),
            ],
            approval="ask",
        )
        await svc_deny.initialize()

        denied_events: list[dict] = []
        async for ev in svc_deny.stream_chat("create blocked.txt"):
            denied_events.append(ev)
            if ev["type"] == "approval_required":
                assert svc_deny.resolve_approval(ev["data"]["approval_id"], False) is True

        tool_ends = [e for e in denied_events if e["type"] == "tool_end"]
        assert len(tool_ends) == 1
        assert tool_ends[0]["data"]["is_error"] is True
        assert not (tmp_path / "blocked.txt").exists()

    asyncio.run(run())


def test_messages_to_timeline_handles_error_tool_result() -> None:
    msgs = [
        Message(role="user", content="run command"),
        Message(
            role="assistant",
            content="Running bash",
            metadata={
                "tool_calls": [{"id": "c1", "name": "bash", "args": {"command": "exit 1"}}],
                "stop_reason": "tool_calls",
            },
        ),
        Message(
            role="tool",
            content="command failed",
            metadata={"tool_call_id": "c1", "is_error": True},
        ),
    ]
    timeline = messages_to_timeline(msgs)
    assert len(timeline) == 2
    tc = timeline[1].tool_calls[0]
    assert tc.status == "error"
    assert tc.is_error is True
    assert tc.result == "command failed"


def test_web_service_reconnect_and_concurrent_sessions(tmp_path: Path) -> None:
    async def run() -> None:
        svc = _make_service(
            tmp_path,
            [
                # 会话 A 的首轮请求在审批处暂停。
                Response(
                    content="Writing report",
                    model="fake",
                    tool_calls=[
                        ToolCall(
                            id="call-a",
                            name="write_file",
                            args={"path": "a.txt", "content": "from-a"},
                        )
                    ],
                    finish_reason="tool_calls",
                ),
                # 等待审批时，会话 B 应能独立完成。
                Response(content="Reply from session B.", model="fake", finish_reason="stop"),
                # 批准后会话 A 才发起第二轮请求。
                Response(content="Session A finished.", model="fake", finish_reason="stop"),
            ],
            approval="ask",
        )
        await svc.initialize()
        sid_a = svc.active_session_id

        # 收到审批请求后主动断开订阅，模拟浏览器刷新。
        stream_a = svc.stream_chat("Write a.txt", session_id=sid_a)
        seen_before_disconnect: list[dict] = []
        approval_id = ""
        async for ev in stream_a:
            seen_before_disconnect.append(ev)
            if ev["type"] == "approval_required":
                approval_id = ev["data"]["approval_id"]
                break
        await stream_a.aclose()
        last_seq = seen_before_disconnect[-1]["seq"]

        assert approval_id
        assert svc.is_session_running(sid_a) is True
        pending = svc.list_pending_approvals(sid_a)
        assert len(pending) == 1 and pending[0].approval_id == approval_id

        # 快照游标只覆盖已落盘的消息，重连时还需回放工具启动和待审批事件。
        snapshot_a = svc.get_session_messages(sid_a)
        assert snapshot_a.event_seq > 0
        assert snapshot_a.event_seq < last_seq
        replayed_after_watermark = [
            ev for ev in seen_before_disconnect if ev["seq"] > snapshot_a.event_seq
        ]
        assert not any(ev["type"] == "message_end" for ev in replayed_after_watermark)
        assert any(ev["type"] == "tool_start" for ev in replayed_after_watermark)
        assert any(ev["type"] == "approval_required" for ev in replayed_after_watermark)

        # 会话 A 暂停期间切换到会话 B。
        session_b = await svc.new_session()
        sid_b = session_b.session_id
        assert sid_b != sid_a
        events_b = [ev async for ev in svc.stream_chat("Hello B", session_id=sid_b)]
        assert any(
            e["type"] == "agent_end" and e["data"]["final_text"] == "Reply from session B."
            for e in events_b
        )
        assert sid_a in svc.health().running_sessions
        assert any(s.id == sid_a and s.is_running for s in svc.list_sessions())

        # 按先前游标重连会话 A，再提交审批。
        reconnected_events: list[dict] = []

        async def _consume_reconnected() -> None:
            async for ev in svc.subscribe_session(sid_a, after_seq=last_seq):
                reconnected_events.append(ev)

        consumer = asyncio.create_task(_consume_reconnected())
        await asyncio.sleep(0)
        assert svc.resolve_approval(approval_id, True) is True
        await consumer

        assert all(ev["seq"] > last_seq for ev in reconnected_events)
        assert any(e["type"] == "approval_resolved" and e["data"]["approved"] is True for e in reconnected_events)
        assert any(e["type"] == "agent_end" and e["data"]["final_text"] == "Session A finished." for e in reconnected_events)
        assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "from-a"
        assert svc.is_session_running(sid_a) is False

        await svc.aclose()

    asyncio.run(run())


def test_web_server_auth_token_events_endpoint_and_spa_guard(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from agent_lab.web.server import create_app

    static_dir = tmp_path / "dist"
    static_dir.mkdir()
    (static_dir / "index.html").write_text("<html>SPA</html>", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("top-secret", encoding="utf-8")

    svc = _make_service(
        tmp_path,
        [Response(content="Hi", model="fake", finish_reason="stop")],
        approval="auto",
    )
    app = create_app(service=svc, static_dir=static_dir, auth_token="dev-secret")

    with TestClient(app) as client:
        assert client.get("/api/health").status_code == 401
        assert client.get("/api/health", headers={"Authorization": "Bearer wrong"}).status_code == 401

        ok_res = client.get("/api/health", headers={"Authorization": "Bearer dev-secret"})
        assert ok_res.status_code == 200
        sid = ok_res.json()["session_id"]

        ok_alt = client.get("/api/approvals", headers={"X-API-Token": "dev-secret"})
        assert ok_alt.status_code == 200
        assert ok_alt.json() == []

        stream_res = client.post(
            "/api/chat/stream",
            json={"message": "hello", "session_id": sid},
            headers={"Authorization": "Bearer dev-secret"},
        )
        assert stream_res.status_code == 200
        assert "event: agent_end" in stream_res.text
        assert "id: " in stream_res.text

        replay_res = client.get(
            f"/api/sessions/{sid}/events?after_seq=0",
            headers={"Authorization": "Bearer dev-secret"},
        )
        assert replay_res.status_code == 200
        assert "event: agent_end" in replay_res.text

        # 静态资源回退路由同样不能读取目录以外的文件。
        spa_res = client.get("/../secret.txt")
        assert spa_res.status_code == 200
        assert "top-secret" not in spa_res.text
        assert "SPA" in spa_res.text


def test_web_service_lazy_session_and_empty_list_after_delete(tmp_path: Path) -> None:
    async def run() -> None:
        svc = WebAgentService(
            config=CodingAssistantConfig(workspace=tmp_path, approval="auto"),
            llm=FakeLLM(
                [
                    Response(content="first reply", model="fake", finish_reason="stop"),
                    Response(content="second reply", model="fake", finish_reason="stop"),
                ]
            ),
        )
        await svc.initialize()

        # 草稿只有在发送首条消息时才应创建会话文件。
        assert svc.health().session_id is None
        assert svc.list_sessions() == []
        assert len(svc.list_tools()) >= 6
        assert svc.get_current_messages().session_id is None

        events = [ev async for ev in svc.stream_chat("hello")]
        assert any(ev["type"] == "agent_end" for ev in events)
        first_sid = svc.health().session_id
        assert first_sid is not None
        assert len(svc.list_sessions()) == 1

        # 删除唯一会话后保持空列表，直到下一次发送。
        after_del = await svc.delete_session(first_sid)
        assert after_del.session_id is None
        assert after_del.messages == []
        assert svc.health().session_id is None
        assert svc.list_sessions() == []

        events2 = [ev async for ev in svc.stream_chat("hello again")]
        assert any(ev["type"] == "agent_end" for ev in events2)
        second_sid = svc.health().session_id
        assert second_sid is not None and second_sid != first_sid
        assert len(svc.list_sessions()) == 1

        renamed = await svc.rename_session(second_sid, "  重构登录模块  ")
        assert renamed.name == "重构登录模块"
        assert svc.list_sessions()[0].name == "重构登录模块"

        cleared = await svc.rename_session(second_sid, "   ")
        assert cleared.name is None
        assert svc.list_sessions()[0].name is None

    asyncio.run(run())


@pytest.mark.parametrize("fail", [False, True])
def test_queue_during_manual_compaction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail: bool) -> None:
    async def run() -> None:
        svc = _make_service(tmp_path, [Response(content="done", model="fake", finish_reason="stop")])
        await svc.initialize()
        await svc.new_session()
        rt = svc._get_active_runtime()
        assert rt is not None
        sid = rt.session_id

        async def compact(instructions=None):
            await svc.enqueue_task(sid, "follow up")
            assert not rt.running and len(rt.task_queue) == 1
            if fail:
                raise RuntimeError("compact failed")

        monkeypatch.setattr(rt.agent, "compact", compact)
        try:
            if fail:
                with pytest.raises(RuntimeError, match="compact failed"):
                    await svc.compact_session(session_id=sid)
                assert svc.get_queue(sid)["paused"] and len(rt.task_queue) == 1
                assert rt.queue_dispatch_task is None
            else:
                await svc.compact_session(session_id=sid)
                assert rt.queue_dispatch_task is not None
                await rt.queue_dispatch_task
                if rt.run_task is not None:
                    await rt.run_task
                assert rt.last_task_id and not rt.task_queue
            assert sid not in svc.compacting
        finally:
            await svc.aclose()

    asyncio.run(run())
