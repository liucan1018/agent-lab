import pytest

from core.agent import Agent
from core.context import SUMMARY_MESSAGE_PREFIX, ContextManager, estimate_tokens
from core.events import ContextCompacted
from core.session import Session
from llm.models import Message

from .fakes import FakeLLM, response


@pytest.mark.anyio
@pytest.mark.parametrize("failure", ["empty", "exception", "no_history"])
async def test_failed_manual_compaction_keeps_cache_and_clears_pending(failure):
    class Summarizer(FakeLLM):
        async def achat(self, messages, **kwargs):
            if self.calls and failure == "exception":
                raise RuntimeError("unavailable")
            return await super().achat(messages, **kwargs)

    ctx = ContextManager(llm=Summarizer([response("<summary>first</summary>"), response("  ")]))
    history = [Message(role="system", content="sys"), Message(role="user", content="request")]
    first = await ctx.compact(history)
    assert ctx.pending_compaction.summary == "first"

    retry = history[:1] if failure == "no_history" else history
    assert await ctx.compact(retry) == retry
    assert ctx.pending_compaction is None
    assert await ctx.prepare(history) == first


@pytest.mark.anyio
async def test_file_list_alone_cannot_replace_history():
    ctx = ContextManager(llm=FakeLLM([response("<analysis>draft</analysis><summary> </summary>")]))
    history = [
        Message(role="user", content="review this file"),
        Message(
            role="assistant",
            content="",
            metadata={"tool_calls": [{"id": "a", "name": "read_file", "args": {"path": "main.py"}}]},
        ),
        Message(role="tool", content="print(1)", metadata={"tool_call_id": "a"}),
    ]
    assert await ctx.compact(history) == history
    assert ctx.pending_compaction is None


@pytest.mark.anyio
async def test_manual_compaction_persists_latest_summary_before_notification(tmp_path):
    session = Session(path=tmp_path / "session.jsonl")
    session.add_message("user", "question")
    llm = FakeLLM([response("first"), response("second"), response("")])
    agent = Agent(llm=llm, session=session, tools=[], system_prompt="sys")
    seen = []

    def observe(event):
        if isinstance(event, ContextCompacted):
            cache = Session.load(session.path).get_latest_compaction_cache()
            seen.append((event.summarized_count, cache["summary"], agent.context_manager.pending_compaction))

    agent.subscribe(observe)
    await agent.compact()
    await agent.compact("focus on open questions")
    await agent.compact()
    assert seen == [(1, "first", None), (1, "second", None)]
    assert "focus on open questions" in llm.calls[1]["messages"][-1].content
    assert "Previous summary:\n(none)" in llm.calls[1]["messages"][-1].content
    assert all(call["tools"] == [] for call in llm.calls)
    resumed = Agent(llm=llm, session=Session.load(session.path), tools=[], system_prompt="sys")
    view = await resumed.context_manager.prepare(resumed.messages)
    assert [m.content for m in view] == ["sys", SUMMARY_MESSAGE_PREFIX + "second"]
    assert [m.content for m in resumed.messages] == ["sys", "question"]


@pytest.mark.anyio
async def test_automatic_compaction_notifies_once_and_keeps_full_branch(tmp_path):
    session = Session(path=tmp_path / "session.jsonl")
    session.add_message("user", "earlier " * 500)
    history = session.get_full_history_messages()
    llm = FakeLLM([response("<summary>brief</summary>"), response("done")])
    agent = Agent(llm=llm, session=session, tools=[], context_budget=500, keep_recent_tokens=1)
    seen = []
    agent.subscribe(seen.append)
    events = [event async for event in agent.prompt_stream("continue")]
    assert seen == events
    assert sum(isinstance(e, ContextCompacted) for e in events) == 1
    assert agent.context_manager.pending_compaction is None
    assert [m.content for m in llm.calls[-1]["messages"]] == [SUMMARY_MESSAGE_PREFIX + "brief", "continue"]
    restored = Session.load(session.path)
    assert restored.get_latest_compaction_cache()["summary"] == "brief"
    assert restored.get_full_history_messages() == agent.messages
    assert agent.messages[:1] == history


@pytest.mark.anyio
async def test_usage_calibration_clamps_ratio_and_reset_forgets_it():
    ctx = ContextManager(llm=FakeLLM([]))
    messages = [Message(role="user", content="example")]
    for actual, ratio in [(100_000, 2.5), (1, 0.1)]:
        await ctx.prepare(messages)
        ctx.record_usage({"prompt_tokens": actual, "cache_read_tokens": actual})
        await ctx.prepare(messages)
        assert ctx.context_tokens == estimate_tokens(messages, ratio)
    ctx.reset()
    assert ctx.context_tokens == 0
    await ctx.prepare(messages)
    assert ctx.context_tokens == estimate_tokens(messages)


@pytest.mark.anyio
async def test_restored_tail_sets_incremental_boundary_after_system_prompt_change():
    llm = FakeLLM([response("<summary>updated</summary>")])
    ctx = ContextManager(llm=llm, budget=100, keep_recent_tokens=1)
    tail = Message(role="assistant", content="keep this reply")
    ctx.restore_cache(summary="old", covered_count=2, retained_tail=[tail.model_dump()])
    # 恢复时少了一条临时 system 提示，实际尾部比原切点早一条。
    history = [Message(role="user", content="covered"), tail, Message(role="user", content="next" * 200)]
    view = await ctx.prepare(history)
    assert ctx.pending_compaction.summarized_count == 1
    prompt = llm.calls[0]["messages"][-1].content
    assert "assistant: keep this reply" in prompt
    assert "user: covered" not in prompt
    assert view[-1] == history[-1]


@pytest.mark.anyio
async def test_summary_omits_image_data_and_tracks_both_tool_formats():
    llm = FakeLLM([response("<analysis>draft</analysis><summary>done</summary>")])
    ctx = ContextManager(llm=llm)
    calls = [
        {"id": "a", "name": "read_file", "args": {"path": "a.py"}},
        {"id": "b", "function": {"name": "edit_file", "arguments": '{"file_path":"b.py"}'}},
    ]
    history = [
        Message(role="user", content=[{"type": "image", "data": "private-image-data"}]),
        Message(role="assistant", content="", metadata={"tool_calls": calls}),
        Message(role="tool", content="read", metadata={"tool_call_id": "a"}),
        Message(role="tool", content="edited", metadata={"tool_call_id": "b"}),
    ]
    view = await ctx.compact(history)
    prompt = llm.calls[0]["messages"][-1].content
    assert "[image]" in prompt and "private-image-data" not in prompt
    assert "draft" not in view[0].content
    assert "<read-files>\na.py\n</read-files>" in view[0].content
    assert "<modified-files>\nb.py\n</modified-files>" in view[0].content
