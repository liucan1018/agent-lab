import asyncio
from types import SimpleNamespace

from core.context import ContextManager
from core.events import ToolExecutionEnd, TurnEnd
from core.session import SessionStore
from core.tools import Tool
from eval.experiment import run_episode
from eval.metrics import EventMetrics, TaskMetrics
from eval.report import summarize
from eval.tau import RetailEpisode, ReplayModel, ReplayTrace, ReplayUser
from llm.models import Message, Response, ToolCall


def test_tool_errors_use_schema_and_disjoint_categories():
    metrics = TaskMetrics()
    tool = Tool(
        lambda args: args,
        name="lookup",
        raw_schema={"type": "object", "required": ["id"], "properties": {"id": {"type": "string"}}},
    )
    observer = EventMetrics([tool], metrics)
    calls = [
        ToolCall(id="1", name="lookup", args={"id": "unknown-order"}),
        ToolCall(id="2", name="lookup", args={"id": 7}),
        ToolCall(id="3", name="unknown"),
        ToolCall(id="4", name="lookup", error="Malformed JSON", raw_arguments="{"),
    ]
    response = Response(content="", model="test", tool_calls=calls, finish_reason="tool_calls")
    observer.observe(TurnEnd(message=response.to_message()))
    observer.observe(ToolExecutionEnd("1", "lookup", "Error: order not found", True))
    result = metrics.record()

    assert result["tool_calls"] == 4
    assert result["tool_format_errors"] == 2
    assert result["tool_argument_errors"] == 1
    assert result["tool_execution_errors"] == 1
    assert result["tool_error_rate"] == 0.75


def test_token_and_cache_metrics_keep_usage_coverage_and_compare_paired_rows():
    metrics = TaskMetrics()
    metrics.agent.requests = 2
    metrics.agent.record({"prompt_tokens": 80, "completion_tokens": 20, "cache_read_tokens": 40})
    metrics.agent.record({"prompt_tokens": 10, "completion_tokens": 5})
    metrics.summary.requests = 1
    metrics.summary.record({"total_tokens": 50})
    metrics.user.requests = 1
    assert metrics.record()["total_tokens"] is None
    metrics.user.record({"total_tokens": 35})
    record = metrics.record()
    assert record["total_tokens"] == 200
    assert record["cache_hit_rate"] == 0.5

    full = {**record, "policy": "full", "task_id": 0, "trial": 0, "pass_at_1": 1, "persisted_outputs": 0}
    epoch = {**full, "policy": "epoch", "total_tokens": 150}
    manifest = {"task_ids": [0], "trials": 1, "mode": "live"}
    aggregate = summarize(manifest, [full, epoch])
    comparison = aggregate["epoch_vs_baseline"]["full"]
    assert comparison["pass_at_1_delta"] == 0.0
    assert comparison["token_reduction"] == 0.25
    assert comparison["cache_hit_delta"] is None
    assert aggregate["policies"]["full"]["agent_cache_report_coverage"] == 0.5
    assert summarize({**manifest, "task_ids": [0, 1]}, [full, epoch])["epoch_vs_baseline"] == {}


def test_replay_executes_the_tool_and_scores_the_last_allowed_model_turn(tmp_path):
    trace = ReplayTrace([
        {"role": "user", "content": "Change my order."},
        {"role": "assistant", "content": "Which order?"},
        {"role": "user", "content": "Order 7."},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call-1", "function": {"name": "change_order", "arguments": '{"order_id":"7"}'}}
        ]},
        {"role": "tool", "content": "This result must be regenerated."},
        {"role": "assistant", "content": "Changed order 7."},
        {"role": "user", "content": "###STOP###"},
    ], reward=1.0)

    class Env:
        wiki = "Ask for the order ID."
        tools_info = [{"function": {
            "name": "change_order",
            "description": "Change an order.",
            "parameters": {"type": "object", "required": ["order_id"], "properties": {"order_id": {"type": "string"}}},
        }}]

        def reset(self, task_index):
            self.order_id = None
            return SimpleNamespace(observation=self.user.reset())

        def step(self, action):
            if action.name == "change_order":
                self.order_id = action.kwargs["order_id"]
                return SimpleNamespace(observation="Applied change.", done=False)
            user_message = self.user.step(action.kwargs["content"])
            done = user_message == "###STOP###"
            return SimpleNamespace(observation=user_message, done=done, reward=float(self.order_id == "7"))

    env = Env()
    env.user = ReplayUser(trace)
    sessions = SessionStore(workspace=tmp_path)
    result = asyncio.run(run_episode(
        RetailEpisode(env, SimpleNamespace, "respond"), ReplayModel(trace), "mock", TaskMetrics(), sessions,
        task_id=0, trial=0, policy="full", run_id="mock", max_turns=3,
        context_budget=8_000, keep_recent_tokens=2_000, spill_chars=20_000,
    ))
    assert result["pass_at_1"] == 1
    assert result["stop_reason"] == "user_stop"
    assert result["turns"] == 3
    assert result["user_turns"] == 2
    assert result["tool_calls"] == 1
    assert result["cache_hit_rate"] is None
    history = sessions.open(result["session_id"]).get_full_history_messages()
    assert [message.text_content for message in history if message.role == "tool"] == ["Applied change."]


def test_epoch_keeps_preview_and_summarizes_each_covered_block_once(tmp_path):
    class Summarizer:
        def __init__(self):
            self.transcripts = []

        async def achat(self, messages, tools):
            self.transcripts.append(messages[-1].text_content)
            return Response(content="<summary>Earlier context.</summary>", model="test")

    summarizer = Summarizer()
    context = ContextManager(
        llm=summarizer, budget=1_500, keep_recent_tokens=500,
        results_dir=tmp_path, tool_output_max_chars=2_500,
    )
    tool_call = ToolCall(id="call-1", name="read_record")
    raw_output = "r" * 6_000
    history = [
        Message(role="system", content="s" * 3_200),
        Message(role="user", content="Original request"),
        Response(content="", model="test", tool_calls=[tool_call], finish_reason="tool_calls").to_message(),
        Message(role="tool", content=raw_output, metadata={"tool_call_id": tool_call.id}),
    ]

    async def prepare():
        first = await context.prepare(history)
        assert context.pending_compaction.covered_count == 2
        assert first[-2].metadata["tool_calls"][0]["id"] == first[-1].metadata["tool_call_id"]
        assert first[-1].text_content.startswith("<persisted-output>\n")
        assert history[-1].text_content == raw_output
        assert await context.prepare(history) == first
        assert context.pending_compaction is None
        assert len(summarizer.transcripts) == 1
        await context.prepare([*history, Message(role="user", content="Follow-up" * 1_000)])
        assert context.pending_compaction.covered_count == 4
        assert "Earlier context." in summarizer.transcripts[-1]
        assert "Original request" not in summarizer.transcripts[-1]

    asyncio.run(prepare())
    assert [path.read_text(encoding="utf-8") for path in tmp_path.glob("*.txt")] == [raw_output]
