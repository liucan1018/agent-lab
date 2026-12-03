"""Web 后端服务层（REST 逻辑、SSE 序列化、时间线折叠与交互式异步审批）单元测试。"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from agent_lab.app import CodingAssistant, CodingAssistantConfig
from agent_lab.web.schemas import ConfigUpdateRequest, format_sse, messages_to_timeline
from agent_lab.web.service import WebAgentService
from core.checks.fakes import FakeLLM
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

        # 验证 SSE 格式化输出
        sse_frame = format_sse(events[0])
        assert sse_frame.startswith("event: agent_start\ndata: ")
        assert sse_frame.endswith("\n\n")

        # 验证 Session 历史消息能正确折叠为前端时间线（包含 tool_calls 与结果配对）
        history = svc.get_current_messages()
        assert history.session_id == health.session_id
        assert len(history.messages) == 3  # user + assistant(tool_call) + assistant(final)
        assert history.messages[0].role == "user"
        assert history.messages[1].role == "assistant"
        assert history.messages[1].reasoning == "Need to read demo.txt first."
        assert len(history.messages[1].tool_calls) == 1
        assert history.messages[1].tool_calls[0].id == "tc-1"
        assert history.messages[1].tool_calls[0].status == "completed"
        assert "hello" in (history.messages[1].tool_calls[0].result or "")
        assert history.messages[2].content == "The file contains hello."

        # 验证新建会话、切换回旧会话、删除会话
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

        # 验证运行时配置动态更新
        updated = await svc.update_config(ConfigUpdateRequest(approval="ask", max_turns=12))
        assert updated.approval == "ask"
        assert updated.max_turns == 12

    asyncio.run(run())


def test_web_service_interactive_approval_flow(tmp_path: Path) -> None:
    async def run() -> None:
        # 场景 1：用户批准写文件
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

        # 场景 2：用户拒绝写文件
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
