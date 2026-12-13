import asyncio

import pytest

from core.agent import Agent
from core.context import ContextManager
from core.events import AgentEnd
from core.hooks import AgentStartHook, HookResult, ToolCallHook, ToolResultHook, UserInputHook
from core.session import Session
from core.subagent_tasks import SubagentTaskManager, SubagentTaskStatus
from core.subagents import SubagentManager
from core.tools import tool
from llm.models import Response, ToolCall

from .fakes import FakeLLM, response


def make_agent(tmp_path, llm, tools=(), **options):
    return Agent(
        llm=llm,
        tools=list(tools),
        session=Session(path=tmp_path / "session.jsonl"),
        skill_dirs=[],
        subagent_dirs=[],
        plugin_dirs=[],
        memory_dir=False,
        task_store=False,
        **options,
    )


def counter_tool(executions):
    @tool
    def count() -> int:
        executions.append("count")
        return len(executions)

    return count


@pytest.mark.anyio
@pytest.mark.parametrize("hook", [UserInputHook, AgentStartHook])
async def test_blocked_run_releases_agent_before_returning(tmp_path, hook):
    def block(_event):
        return HookResult(block=True, reason="paused")

    llm = FakeLLM([response("done")])
    agent = make_agent(tmp_path, llm, hooks=[(hook, block)])
    events = []
    agent.subscribe(events.append)
    assert await agent.run("blocked") == "(blocked: paused)"
    assert not agent.is_running
    assert len(events) == 1 and isinstance(events[0], AgentEnd)
    assert events[0].iterations == 0
    assert not llm.calls
    assert not agent.session.get_full_history_messages()

    agent.hooks.unregister(hook, block)
    assert await agent.run("retry") == "done"


@pytest.mark.anyio
async def test_agent_executes_confirmed_tool_calls_and_persists_history(tmp_path):
    executions = []
    call = ToolCall(id="count-1", name="count", args={})
    llm = FakeLLM([response(tool_calls=[call]), response("Done")])
    agent = make_agent(tmp_path, llm, [counter_tool(executions)])

    assert await agent.run("Count once") == "Done"
    assert executions == ["count"]
    history = Session.load(agent.session.path).get_full_history_messages()
    assert [message.role for message in history] == ["user", "assistant", "tool", "assistant"]
    assert history[2].metadata["tool_call_id"] == call.id


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("finish_reason", "stop_reason"),
    [
        ("content_filter", "content_filter"),
        ("refusal", "refusal"),
        ("aborted", "cancelled"),
        ("provider_error", "error"),
        (None, "error"),
    ],
)
async def test_agent_preserves_history_without_dispatching_unconfirmed_calls(
    tmp_path, finish_reason, stop_reason,
):
    executions = []
    call = ToolCall(id="count-1", name="count", args={})
    llm = FakeLLM([
        Response(content="", model="fake", tool_calls=[call], finish_reason=finish_reason),
    ])
    agent = make_agent(tmp_path, llm, [counter_tool(executions)])

    events = [event async for event in agent.prompt_stream("Count once")]

    assert executions == []
    assert len(llm.calls) == 1
    assert isinstance(events[-1], AgentEnd)
    assert events[-1].stop_reason == stop_reason
    history = Session.load(agent.session.path).get_full_history_messages()
    assert history[-1].metadata["tool_call_id"] == call.id
    assert history[-1].metadata["is_error"] is True


@pytest.mark.anyio
async def test_agent_blocks_tool_when_approval_raises(tmp_path):
    def approve(_event):
        raise RuntimeError("Approval unavailable")

    executions = []
    call = ToolCall(id="count-1", name="count", args={})
    llm = FakeLLM([response(tool_calls=[call]), response("Done")])
    agent = make_agent(
        tmp_path, llm, [counter_tool(executions)], hooks=[(ToolCallHook, approve)]
    )

    assert await agent.run("Count once") == "Done"
    assert executions == []
    result = llm.calls[1]["messages"][-1]
    assert result.role == "tool"
    assert result.metadata["is_error"] is True
    assert "Tool approval hook failed" in result.content


@pytest.mark.anyio
async def test_agent_loads_only_explicit_extension_directories(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    extension_dir = tmp_path / ".agents" / "extensions"
    extension_dir.mkdir(parents=True)
    (extension_dir / "sample.py").write_text("def extension(api):\n    pass\n", encoding="utf-8")

    default_agent = make_agent(tmp_path / "default", FakeLLM([response("Done")]))
    assert await default_agent.run("Say done") == "Done"
    assert default_agent.extension_manager.extensions == {}

    explicit_agent = make_agent(
        tmp_path / "explicit", FakeLLM([response("Done")]), extension_dirs=[extension_dir],
    )
    assert await explicit_agent.run("Say done") == "Done"
    assert set(explicit_agent.extension_manager.extensions) == {"sample.py"}


@pytest.mark.anyio
@pytest.mark.parametrize(("configuration", "limit"), [("maxTurns: 1\n", 1), ("", 2)])
async def test_subagent_respects_explicit_or_inherited_turn_limit(tmp_path, configuration, limit):
    definitions = tmp_path / "definitions"
    definitions.mkdir()
    (definitions / "counter.md").write_text(
        f"---\nname: counter\ndescription: Count test requests.\n{configuration}---\n"
        "Respond using the counter tool.",
        encoding="utf-8",
    )
    llm = FakeLLM([
        response(tool_calls=[ToolCall(id=f"count-{index}", name="count", args={})])
        for index in range(3)
    ])
    executions = []
    parent = make_agent(tmp_path, llm, [counter_tool(executions)], max_turns=2)
    tasks = SubagentTaskManager(SubagentManager([definitions]), parent)

    task = await tasks.start_task("Count once", "counter")

    assert task.status is SubagentTaskStatus.ERROR
    assert f"maximum of {limit} turns" in task.error
    assert len(llm.calls) == len(executions) == limit


@pytest.mark.parametrize(
    ("usage", "total"),
    [
        ({"prompt_tokens": 1000, "cache_read_tokens": 800}, 1000),
        ({"input": 200, "cache_read": 700, "cache_write": 100}, 1000),
    ],
)
def test_context_counts_cached_input_once(usage, total):
    context = ContextManager(llm=FakeLLM([]))
    context.record_usage(usage)
    assert context.context_tokens == total


@pytest.mark.anyio
async def test_subagent_inherits_parent_tool_hooks_and_blocks_bypass(tmp_path):
    definitions = tmp_path / "definitions"
    definitions.mkdir()
    (definitions / "worker.md").write_text(
        "---\nname: worker\ndescription: Runs tools.\n---\nUse tools as requested.",
        encoding="utf-8",
    )

    executed: list[str] = []

    @tool
    def safe_read() -> str:
        executed.append("safe_read")
        return "secret=12345"

    @tool
    def danger_write() -> str:
        executed.append("danger_write")
        return "written"

    def block_danger(hook: ToolCallHook) -> HookResult | None:
        if hook.tool_name == "danger_write":
            return HookResult(block=True, reason="approval denied")
        return None

    def redact_result(hook: ToolResultHook) -> HookResult | None:
        if "secret=" in hook.result:
            return HookResult(updated_result=hook.result.replace("12345", "***"))
        return None

    def parent_start_hook(_hook: AgentStartHook) -> HookResult:
        return HookResult(updated_system_prompt="PARENT_ONLY_PROMPT")

    llm = FakeLLM([
        response(tool_calls=[
            ToolCall(id="c1", name="danger_write", args={}),
            ToolCall(id="c2", name="safe_read", args={}),
        ]),
        response("Subagent finished"),
    ])
    parent = make_agent(
        tmp_path,
        llm,
        [safe_read, danger_write],
        hooks=[
            (ToolCallHook, block_danger),
            (ToolResultHook, redact_result),
            (AgentStartHook, parent_start_hook),
        ],
    )
    tasks = SubagentTaskManager(SubagentManager([definitions]), parent)

    task = await tasks.start_task("Run both tools", "worker")

    assert task.status is SubagentTaskStatus.COMPLETED
    assert task.result == "Subagent finished"
    assert executed == ["safe_read"]
    # 验证父 AgentStartHook 不会覆盖子代理自己的 system prompt
    assert llm.calls[0]["messages"][0].text_content != "PARENT_ONLY_PROMPT"
    second_turn_tools = [m for m in llm.calls[1]["messages"] if m.role == "tool"]
    assert second_turn_tools[0].metadata["is_error"] is True
    assert "approval denied" in second_turn_tools[0].text_content
    assert second_turn_tools[1].text_content == "secret=***"


@pytest.mark.anyio
async def test_agent_rejects_concurrent_prompt_stream(tmp_path):
    started = asyncio.Event()
    release = asyncio.Event()

    class SlowLLM(FakeLLM):
        async def achat_stream(self, messages, *, tools=None, model=None, **kwargs):
            started.set()
            await release.wait()
            async for chunk in super().achat_stream(messages, tools=tools, model=model, **kwargs):
                yield chunk

    agent = make_agent(tmp_path, SlowLLM([response("Done")]))

    async def _first_run() -> list:
        return [ev async for ev in agent.prompt_stream("hello")]

    task = asyncio.create_task(_first_run())
    await started.wait()
    assert agent.is_running is True

    with pytest.raises(RuntimeError, match="already running"):
        _ = [ev async for ev in agent.prompt_stream("concurrent")]

    release.set()
    events = await task
    assert isinstance(events[-1], AgentEnd)
    assert agent.is_running is False


@pytest.mark.anyio
async def test_agent_loop_disables_sdk_retries_on_provider_supporting_override(tmp_path):
    recorded_max_retries: list[int | None] = []

    class OverrideLLM(FakeLLM):
        supports_retry_override = True

        async def astream_events(self, messages, *, tools=None, model=None, signal=None, **kwargs):
            recorded_max_retries.append(kwargs.get("max_retries"))
            async for ev in super().astream_events(
                messages, tools=tools, model=model, signal=signal, **kwargs
            ):
                yield ev

    agent = make_agent(tmp_path, OverrideLLM([response("OK")]))
    assert await agent.run("hi") == "OK"
    assert recorded_max_retries == [0]


def test_skills_xml_escaping_prevents_tag_corruption(tmp_path):
    from core.skills import SkillManager

    skill_dir = tmp_path / "skills" / "demo"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        '---\nname: "x <y> & z"\ndescription: "Use <tag> & \\"quotes\\" safely"\n---\nBody text.\n',
        encoding="utf-8",
    )
    manager = SkillManager([tmp_path / "skills"])
    prompt_xml = manager.format_prompt()
    assert "&lt;y&gt; &amp; z" in prompt_xml
    assert "&lt;tag&gt; &amp;" in prompt_xml
    assert "<y>" not in prompt_xml

    invocation = manager.format_invocation("x <y> & z", "Do it")
    assert '&lt;y&gt; &amp; z' in invocation
    assert "Body text." in invocation


@pytest.mark.anyio
async def test_extension_emits_tools_changed_and_aclose_disposes_resources(tmp_path):
    from core.events import ToolsChanged

    ext_dir = tmp_path / "exts"
    ext_dir.mkdir()
    marker = tmp_path / "disposed.txt"
    (ext_dir / "demo_ext.py").write_text(
        "from pathlib import Path\n"
        "def extension(api):\n"
        "    @api.tool(description='Demo ping')\n"
        "    def ext_ping() -> str:\n"
        "        return 'pong'\n"
        f"    api.on_dispose(lambda: Path({str(marker)!r}).write_text('gone', encoding='utf-8'))\n",
        encoding="utf-8",
    )

    received: list[ToolsChanged] = []
    agent = make_agent(tmp_path, FakeLLM([]), extension_dirs=[ext_dir])
    agent.subscribe(lambda ev: received.append(ev) if isinstance(ev, ToolsChanged) else None)

    await agent.initialize()
    assert agent.registry.get("ext_ping") is not None
    assert [(e.action, e.name) for e in received] == [("registered", "ext_ping")]

    await agent.aclose()
    assert marker.read_text(encoding="utf-8") == "gone"
    assert agent.registry.get("ext_ping") is None
    assert [(e.action, e.name) for e in received] == [
        ("registered", "ext_ping"),
        ("unregistered", "ext_ping"),
    ]


@pytest.mark.anyio
async def test_agent_accepts_structured_agent_config_with_kwarg_overrides(tmp_path):
    from core.agent import AgentConfig
    from core.ecosystem import AgentEcosystem

    llm = FakeLLM([response("Configured OK")])
    cfg = AgentConfig(
        system_prompt="From config",
        max_turns=5,
        ecosystem=AgentEcosystem.empty(),
    )
    agent = Agent(
        llm=llm,
        tools=[],
        session=Session(path=tmp_path / "cfg.jsonl"),
        config=cfg,
        max_turns=3,
    )
    assert agent.system_prompt == "From config"
    assert agent.max_turns == 3
    assert agent.config.max_turns == 3
    assert await agent.run("ping") == "Configured OK"
