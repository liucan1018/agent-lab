import asyncio
import json

import pytest

from agent_lab.tools.filesystem import make_write_file_tool
from core.agent import Agent
from core.events import ToolExecutionEnd, ToolExecutionStart
from core.hooks import HookResult, ToolCallHook, ToolResultHook
from core.loop.cancel import CancellationToken
from core.loop.tool_turn import _execute_tools_turn
from core.registry import ToolRegistry, ToolResult, tool
from core.session import Session
from llm.models import ToolCall

from .fakes import FakeLLM, response

pytestmark = pytest.mark.anyio


def node(key, name="source", **args):
    return {"id": key, "tool": name, "args": args}


def plan(*tasks):
    return ToolCall(id="outer", name="execute_plan", args={"tasks": list(tasks)})


async def turn(tools, *calls, **options):
    registry = ToolRegistry()
    for entry in tools:
        registry.register(entry)
    return [e async for e in _execute_tools_turn(registry=registry, tool_calls=calls, **options)]


@tool(is_parallel_safe=True)
def source():
    return {"items": [{"value": 42}], "path": "out.txt"}


async def test_model_schema_forward_reference_and_single_history_pair(tmp_path):
    @tool(is_parallel_safe=True)
    def consume(values: list[int]):
        return sum(values)

    call = plan(node("B", "consume", values=[1, {"$ref": "A.data.items.0.value"}]),
                node("A"), {**node("C"), "depends_on": ["B"]})
    llm = FakeLLM([response(tool_calls=[call]), response("done")])
    agent = Agent(llm=llm, tools=[source, consume], session=Session(path=tmp_path / "s.jsonl"),
                  skill_dirs=[], subagent_dirs=[], plugin_dirs=[], memory_dir=False, task_store=False)
    events = [e async for e in agent.prompt_stream("calculate")]
    assert "execute_plan" in [s["function"]["name"] for s in llm.calls[0]["tools"]]
    history = Session.load(agent.session.path).get_full_history_messages()
    assert [m.role for m in history] == ["user", "assistant", "tool", "assistant"]
    assert history[2].metadata["tool_call_id"] == "outer"
    report = json.loads(history[2].content)
    assert list(report) == ["B", "A", "C"]
    assert report["B"]["data"] == 43
    assert [e.tool_call_id for e in events if isinstance(e, ToolExecutionStart)] == [
        "outer", "outer:A", "outer:B", "outer:C"]
    assert len([e for e in events if isinstance(e, ToolExecutionEnd)]) == 4


async def test_dynamic_readiness_no_layer_barrier():
    release = asyncio.Event()

    @tool(is_parallel_safe=True)
    async def slow():
        await release.wait()

    @tool(is_parallel_safe=True)
    async def fast(data: dict):
        release.set()
        return data["path"]

    events = await asyncio.wait_for(turn([source, slow, fast], plan(
        node("S", "slow"), node("A"), node("B", "fast", data={"$ref": "A.data"})
    )), 2)
    assert json.loads(events[-1].message.content)["B"]["data"] == "out.txt"


@pytest.mark.parametrize("block", [False, True])
async def test_result_hook_then_resolved_file_approval(tmp_path, block):
    seen = []

    def after(hook: ToolResultHook):
        if hook.tool_name == "source":
            return HookResult(updated_result="filtered")

    def before(hook: ToolCallHook):
        if hook.tool_name == "write_file":
            seen.append(hook.args)
            return HookResult(block=block, reason="denied",
                              updated_args={**hook.args, "path": "approved"})

    events = await turn([source, make_write_file_tool(tmp_path)], plan(
        node("A"), node("B", "write_file", path={"$ref": "A.data"}, content="ok"),
        {**node("C"), "depends_on": ["B"]}, node("D")
    ), before_tool_call=before, after_tool_call=after)
    assert seen == [{"path": "filtered", "content": "ok"}]
    assert not (tmp_path / "filtered").exists()
    report = json.loads(events[-1].message.content)
    assert report["D"]["status"] == "success"
    if block:
        assert report["B"]["status"] == "failed"
        assert report["C"]["status"] == "skipped"
        assert not (tmp_path / "approved").exists()
    else:
        assert (tmp_path / "approved").read_text() == "ok"


@pytest.mark.parametrize("bad", [
    node("A"), node("B", "execute_plan"), node("B", "absent"),
    node("B", value={"$ref": "X.data"}), node("B", value={"$ref": "A.bad"}),
    node("B", value={"$ref": "A.data", "extra": 1}),
    {**node("B"), "depends_on": ["B"]},
])
async def test_invalid_graph_rejected_before_side_effects(bad):
    called = []

    @tool(name="source")
    def record():
        called.append(True)

    events = await turn([record], plan(node("A"), bad))
    assert events[-1].message.metadata["is_error"]
    assert not called


async def test_missing_reference_and_transitive_skip():
    events = await turn([source], plan(
        node("A"), node("B", x={"$ref": "A.data.items.9"}),
        node("C", x={"$ref": "B.data"}), node("D")
    ))
    report = json.loads(events[-1].message.content)
    assert "Unresolved" in report["B"]["error"]
    assert report["C"]["failed_dependencies"] == ["B"]
    assert report["D"]["status"] == "success"


async def test_reject_mixed_turn_and_allow_user_registered_name():
    called = []

    @tool
    def record():
        called.append(True)

    events = await turn([record], plan(node("A", "record")), ToolCall(id="r", name="record"))
    assert not called
    assert len([e for e in events if isinstance(e, ToolExecutionEnd) and e.is_error]) == 2

    @tool(name="execute_plan")
    def custom():
        return "custom"

    events = await turn([custom], ToolCall(id="custom", name="execute_plan"))
    assert events[-1].message.content == "custom"


async def test_terminate_prevents_downstream():
    @tool
    def stop():
        return ToolResult(ok=True, data="done", terminate=True)

    events = await turn([source, stop], plan(node("A", "stop"), node("B")))
    assert events[-1].message.metadata["terminate"]
    assert json.loads(events[-1].message.content)["B"]["status"] == "cancelled"


async def test_cancel_running_plan_reaps_children():
    signal = CancellationToken()
    entered, exited = asyncio.Event(), asyncio.Event()

    @tool
    async def wait():
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            exited.set()

    task = asyncio.create_task(turn([wait, source], plan(node("A", "wait"), node("B")),
                                    signal=signal))
    await asyncio.wait_for(entered.wait(), 2)
    signal.cancel()
    events = await asyncio.wait_for(task, 2)
    assert exited.is_set()
    assert events[-1].message.metadata["tool_call_id"] == "outer"
    assert not any(isinstance(e, ToolExecutionStart) and e.tool_name == "source" for e in events)


async def test_read_only_coding_assistant_restricts_plan_children(tmp_path):
    from agent_lab import CodingAssistant, CodingAssistantConfig

    (tmp_path / "note").write_text("hello")
    llm = FakeLLM([
        response(tool_calls=[plan(node("R", "read_file", path="note"))]),
        response(tool_calls=[ToolCall(id="next", name="execute_plan", args={
            "tasks": [node("W", "write_file", path="note", content="changed")]
        })]),
        response("done"),
    ])
    assistant = CodingAssistant(CodingAssistantConfig(workspace=tmp_path, read_only=True), llm=llm)
    events = [e async for e in assistant.prompt_stream("test")]
    plans = [e for e in events if isinstance(e, ToolExecutionEnd) and e.tool_name == "execute_plan"]
    assert "hello" in plans[0].result and not plans[0].is_error
    assert plans[1].is_error and "write_file" in plans[1].result
    assert (tmp_path / "note").read_text() == "hello"


async def test_plan_large_results_stay_json_and_references_are_not_truncated():
    @tool(is_parallel_safe=True)
    def large():
        return "字" * 30000

    @tool(is_parallel_safe=True)
    def length(text: str):
        return len(text)

    events = await turn([large, length], plan(
        node("A", "large"), node("B", "length", text={"$ref": "A.data"})
    ))
    report = json.loads(events[-1].message.content)
    assert report["A"]["truncated"] and report["B"]["data"] == 30000


async def test_hook_blocked_result_is_never_forwarded():
    def after(hook):
        if hook.tool_name == "source":
            return HookResult(block=True, reason="unavailable")

    events = await turn([source], plan(node("A"), node("B", x={"$ref": "A.data"})),
                        after_tool_call=after)
    report = json.loads(events[-1].message.content)
    assert report["A"]["status"] == "failed"
    assert report["B"]["status"] == "skipped"
    assert "out.txt" not in events[-1].message.content


async def test_dynamic_path_conflicts_with_existing_workspace_writer(tmp_path):
    from core.scheduler.resources import Access

    registry = ToolRegistry()
    registry.register(source)
    registry.register(make_write_file_tool(tmp_path))
    approved = asyncio.Event()

    def before(hook):
        if hook.tool_name == "write_file":
            approved.set()

    async def run():
        call = plan(node("A"), node("B", "write_file", path={"$ref": "A.data.path"}, content="ok"))
        return [e async for e in _execute_tools_turn(
            tool_calls=[call], registry=registry, before_tool_call=before
        )]

    # 读锁允许上游任务先执行，但解析出目标路径后的写操作必须等待锁释放。
    async with registry.lock_manager.hold(Access(True, tmp_path / "out.txt"), "reader", None):
        task = asyncio.create_task(run())
        await asyncio.wait_for(approved.wait(), 2)
        assert not task.done() and not (tmp_path / "out.txt").exists()
    events = await asyncio.wait_for(task, 3)
    assert not events[-1].message.metadata["is_error"]
    assert (tmp_path / "out.txt").read_text() == "ok"


@pytest.mark.parametrize("tasks", [
    [],
    [node(f"t{i}") for i in range(33)],
    [node("A", data={"$ref": "B.data"}), {**node("B"), "depends_on": ["A"]}],
])
async def test_limits_and_mixed_reference_cycle(tasks):
    events = await turn([source], plan(*tasks))
    assert events[-1].message.metadata["is_error"]
    assert [e.tool_call_id for e in events if isinstance(e, ToolExecutionStart)] == ["outer"]


async def test_truncated_plan_never_dispatches(tmp_path):
    call = plan(node("W", "write_file", path="blocked", content="bad"))
    llm = FakeLLM([response(tool_calls=[call], finish_reason="length"), response("done")])
    agent = Agent(llm=llm, tools=[make_write_file_tool(tmp_path)],
                  session=Session(path=tmp_path / "s.jsonl", workspace=tmp_path),
                  skill_dirs=[], subagent_dirs=[], plugin_dirs=[], memory_dir=False, task_store=False)
    events = [e async for e in agent.prompt_stream("truncated")]
    assert not (tmp_path / "blocked").exists()
    assert not any(isinstance(e, ToolExecutionStart) and e.tool_name == "write_file" for e in events)
    assert any(isinstance(e, ToolExecutionEnd) and e.is_error for e in events)
