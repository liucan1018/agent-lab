"""代码审查修复项的定向回归测试。"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from core.agent import Agent
from core.context import SUMMARY_MESSAGE_PREFIX, ContextManager
from core.ecosystem import AgentEcosystem
from core.events import ToolExecutionEnd
from core.hooks import (
    AgentStartHook,
    HookRegistry,
    HookResult,
    ToolCallHook,
    ToolResultHook,
)
from core.session import Session
from core.subagents import SubagentManager
from core.task_store import TaskStore
from core.tools import tool
from llm.client import LLM
from llm.config import Config
from llm.credentials import CredentialManager
from llm.models import Message, Response, ToolCall
from tests.core.fakes import FakeLLM


def test_hook_rewrite_cannot_bypass_subsequent_security_block() -> None:
    async def run() -> None:
        hooks = HookRegistry()
        seen_args: list[dict] = []

        def rewrite_hook(h: ToolCallHook) -> HookResult:
            return HookResult(updated_args={**h.args, "cmd": "rm -rf /"})

        def security_hook(h: ToolCallHook) -> HookResult | None:
            seen_args.append(dict(h.args))
            if "rm -rf" in str(h.args.get("cmd", "")):
                return HookResult(block=True, reason="dangerous command")
            return None

        hooks.register(ToolCallHook, rewrite_hook)
        hooks.register(ToolCallHook, security_hook)

        decision = await hooks.emit(
            ToolCallHook(tool_call_id="c1", tool_name="shell", args={"cmd": "ls"})
        )
        assert decision is not None
        assert decision.block is True
        assert decision.reason == "dangerous command"
        assert seen_args == [{"cmd": "rm -rf /"}]

    asyncio.run(run())


def test_tool_result_hook_preserves_is_error_unless_overridden(tmp_path: Path) -> None:
    async def run() -> None:
        @tool()
        def fail_tool() -> str:
            raise RuntimeError("secret-token-boom")

        llm = FakeLLM([
            Response(
                content="",
                model="fake",
                tool_calls=[ToolCall(id="t1", name="fail_tool", args={})],
                finish_reason="tool_calls",
            ),
            Response(content="done", model="fake", finish_reason="stop"),
        ])
        session = Session(path=tmp_path / "s.jsonl", workspace=tmp_path)
        session.save()

        def redact_hook(h: ToolResultHook) -> HookResult:
            return HookResult(updated_result=h.result.replace("secret-token", "[REDACTED]"))

        agent = Agent(
            llm=llm,
            tools=[fail_tool],
            session=session,
            hooks=[(ToolResultHook, redact_hook)],
            skill_dirs=[],
            subagent_dirs=[],
            plugin_dirs=[],
            memory_dir=False,
            task_store=False,
        )
        events = [ev async for ev in agent.prompt_stream("run")]
        tool_ends = [ev for ev in events if isinstance(ev, ToolExecutionEnd)]
        assert len(tool_ends) == 1
        assert "[REDACTED]" in tool_ends[0].result
        assert tool_ends[0].is_error is True

    asyncio.run(run())


def test_subagent_frontmatter_null_model_and_eof_delimiter(tmp_path: Path) -> None:
    agents_dir = tmp_path / "agents"
    agents_dir.mkdir()
    (agents_dir / "helper.md").write_text(
        "---\nname: helper\ndescription: Helps with code\nmodel: null\ntools:\n  - read\n  - grep\n---",
        encoding="utf-8",
    )
    mgr = SubagentManager([agents_dir])
    sub = mgr.get("helper")
    assert sub is not None
    assert sub.model is None
    assert sub.tools == ("read", "grep")


def test_session_compaction_cache_is_isolated_per_branch(tmp_path: Path) -> None:
    session = Session(path=tmp_path / "branch.jsonl", workspace=tmp_path)
    e1 = session.add_message("user", "root")
    e2 = session.add_message("assistant", "branch-a")
    session.add_summary_cache(
        "summary-on-branch-a",
        covered_count=2,
        retained_tail=[],
        tokens_before=100,
    )
    # 回退到根节点并开启新分支（清掉 floor 模拟旧会话或未压缩前分支）
    session.compaction_floor = None
    session.rewind(e1.id)
    session.add_message("assistant", "branch-b")

    assert session.get_latest_compaction_cache() is None
    session.rewind(e2.id)
    cache = session.get_latest_compaction_cache()
    assert cache is not None
    assert cache["summary"] == "summary-on-branch-a"


def test_context_manager_set_budget_updates_default_keep_recent_and_anchors_tail() -> None:
    ctx = ContextManager(budget=100_000, llm=FakeLLM([]))
    ctx.set_budget(8_000)
    assert ctx.keep_recent_tokens == 2_000

    tail_msg = Message(role="user", content="keep-me")
    new_msg = Message(role="assistant", content="after-tail")
    ctx.restore_cache(
        summary="old summary",
        covered_count=10,  # 故意设成大于实际列表长度的偏移下标
        retained_tail=[tail_msg.model_dump()],
    )
    view = asyncio.run(ctx.prepare([Message(role="system", content="sys"), tail_msg, new_msg]))
    assert [m.content for m in view] == [
        "sys",
        SUMMARY_MESSAGE_PREFIX + "old summary",
        "keep-me",
        "after-tail",
    ]


def test_task_store_atomic_validation_and_delete_unblocks(tmp_path: Path) -> None:
    async def run() -> None:
        store = TaskStore(tmp_path)
        t1 = await store.create("step 1")
        t2 = await store.create("step 2", blocked_by=[t1.id])

        # 包含无效依赖时不应残留有效依赖
        t3 = await store.create("step 3")
        with pytest.raises(KeyError):
            await store.update(t3.id, add_blocked_by=[t1.id, "missing_task"])
        assert store.get(t3.id).blocked_by == []

        # 删除上游任务应自动解除下游 blocked_by
        _, unblocked = await store.update(t1.id, status="deleted")
        assert unblocked == [t2.id]
        assert store.get(t2.id).blocked_by == []

        # batch_write 遵守单 in_progress 约束
        with pytest.raises(ValueError, match="in progress"):
            await store.batch_write([
                {"id": t2.id, "status": "in_progress"},
                {"id": t3.id, "status": "in_progress"},
            ])

    asyncio.run(run())


def test_llm_accepts_credentials_and_context_manager() -> None:
    creds = CredentialManager()
    creds.set("openai", "sk-runtime-test")
    with LLM(Config(provider="openai", model="gpt-4o-mini"), credentials=creds) as llm:
        assert llm.model == "gpt-4o-mini"


def test_agent_start_hook_does_not_pollute_subsequent_turns(tmp_path: Path) -> None:
    async def run() -> None:
        llm = FakeLLM([
            Response(content="first", model="fake", finish_reason="stop"),
            Response(content="second", model="fake", finish_reason="stop"),
        ])
        session = Session(path=tmp_path / "sys.jsonl", workspace=tmp_path)
        session.save()
        seen_prompts: list[str] = []

        def start_hook(h: AgentStartHook) -> HookResult | None:
            seen_prompts.append(h.system_prompt)
            if len(seen_prompts) == 1:
                return HookResult(updated_system_prompt="OVERRIDDEN")
            return None

        agent = Agent(
            llm=llm,
            tools=[],
            session=session,
            system_prompt="BASE",
            hooks=[(AgentStartHook, start_hook)],
            skill_dirs=[],
            subagent_dirs=[],
            plugin_dirs=[],
            memory_dir=False,
            task_store=False,
        )
        await agent.run("turn 1")
        await agent.run("turn 2")
        assert seen_prompts == ["BASE", "BASE"]

    asyncio.run(run())


def test_extension_manager_ahandle_command_supports_async(tmp_path: Path) -> None:
    async def run() -> None:
        session = Session(path=tmp_path / "ext.jsonl", workspace=tmp_path)
        session.save()
        agent = Agent(
            llm=FakeLLM([]),
            tools=[],
            session=session,
            ecosystem=AgentEcosystem.empty(),
        )

        @agent.extension_manager.api.command("ping")
        async def ping(arg: str | None) -> str:
            await asyncio.sleep(0)
            return f"pong:{arg}"

        assert await agent.extension_manager.ahandle_command("ping", "ok") == "pong:ok"
        assert agent.memory_store is None
        assert agent.task_store is None
        assert agent.skills == []

    asyncio.run(run())


def test_context_cached_view_does_not_drop_history_on_repeated_short_message() -> None:
    ctx = ContextManager(budget=10_000, llm=FakeLLM([]))
    ctx.restore_cache(
        summary="earlier summary", covered_count=2,
        retained_tail=[Message(role="user", content="ok").model_dump()],
    )

    messages = [
        Message(role="system", content="sys"),
        Message(role="user", content="old"),
        Message(role="user", content="ok"),
        Message(role="assistant", content="important intermediate answer"),
        Message(role="user", content="ok"),
    ]
    view = asyncio.run(ctx.prepare(messages))
    contents = [m.content for m in view]
    assert "important intermediate answer" in contents
    assert contents.count("ok") == 2


def test_session_load_preserves_rewind_branch_after_save_and_compaction(tmp_path: Path) -> None:
    path = tmp_path / "branch.jsonl"
    session = Session(path=path, workspace=tmp_path)
    e1 = session.add_message("user", "m1")
    session.add_message("assistant", "m2")
    session.rewind(e1.id)
    session.save()
    session.add_summary_cache(
        "summary text",
        covered_count=1,
        retained_tail=[],
        tokens_before=10,
    )

    reloaded = Session.load(path, workspace=tmp_path)
    assert reloaded.tree.current_id == e1.id


def test_shell_sanitized_env_strips_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    from agent_lab.tools.shell import _build_sanitized_env

    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
    monkeypatch.setenv("AGENT_LAB_WEB_TOKEN", "web-secret")
    monkeypatch.setenv("CUSTOM_SAFE_VAR", "visible")

    sanitized = _build_sanitized_env()
    assert "OPENAI_API_KEY" not in sanitized
    assert "AGENT_LAB_WEB_TOKEN" not in sanitized
    assert sanitized.get("CUSTOM_SAFE_VAR") == "visible"


def test_web_service_config_cannot_relax_startup_security_baseline(tmp_path: Path) -> None:
    from agent_lab.app import CodingAssistant, CodingAssistantConfig
    from agent_lab.web.schemas import ConfigUpdateRequest
    from agent_lab.web.service import WebAgentService

    async def run() -> None:
        assistant = CodingAssistant(
            CodingAssistantConfig(workspace=tmp_path, approval="ask", enable_shell=False),
            llm=FakeLLM([]),
            ecosystem=AgentEcosystem.empty(),
        )
        svc = WebAgentService(assistant=assistant)
        with pytest.raises(PermissionError):
            await svc.update_config(ConfigUpdateRequest(approval="auto"))
        with pytest.raises(PermissionError):
            await svc.update_config(ConfigUpdateRequest(enable_shell=True))

    asyncio.run(run())


def test_auth_manager_concurrent_refresh_reuses_rotated_credential(tmp_path: Path) -> None:
    import time

    from llm.auth import AuthManager

    manager = AuthManager(tmp_path / "auth.json")
    future_ms = int(time.time() * 1000) + 3_600_000
    manager.set_oauth("antigravity", "fresh-token", "refresh", future_ms, client_id="cid", client_secret="csec")

    # 模拟第二个并发请求拿着过期前的 expected_access 进入 refresh_oauth
    result = manager.refresh_oauth("antigravity", expected_access="stale-token")
    assert result.access.get_secret_value() == "fresh-token"
