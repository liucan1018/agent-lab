import pytest

from core.agent import Agent
from core.context import ContextManager
from core.events import AgentEnd
from core.hooks import ToolCallHook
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
