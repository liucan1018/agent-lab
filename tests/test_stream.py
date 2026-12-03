import asyncio
import unittest
from types import SimpleNamespace

from llm.events import StreamDoneEvent, StreamErrorEvent, StreamStartEvent, ToolCallDoneEvent
from llm.models import Response, StreamChunk, ToolCall
from llm.provider import Provider
from llm.stream import StreamAccumulator


class StreamFinishTests(unittest.TestCase):
    def test_finish_reason_is_preserved_without_final_response(self):
        for reason, expected in [("length", "length"), ("content_filter", "content_filter"),
                                 ("stop", "completed"), (None, "unknown")]:
            with self.subTest(reason=reason):
                acc = StreamAccumulator()
                acc.feed(StreamChunk(content="partial", finish_reason=reason))
                metadata = acc.finish().message.metadata
                self.assertEqual(metadata["stop_reason"], expected)
                if reason is not None:
                    self.assertEqual(metadata["finish_reason"], reason)

    def test_missing_finish_reason_does_not_imply_successful_tool_call(self):
        acc = StreamAccumulator()
        acc.feed(StreamChunk(content="", tool_calls=[ToolCall(id="1", name="f")]))
        self.assertEqual(acc.finish().message.metadata["stop_reason"], "unknown")

    def test_tool_events_require_a_tool_call_finish_reason(self):
        call = ToolCall(id="1", name="f")
        for reason in (None, "length", "content_filter", "aborted", "error"):
            with self.subTest(reason=reason):
                events = StreamAccumulator().feed(StreamChunk(content="", tool_calls=[call], finish_reason=reason))
                self.assertFalse(any(isinstance(event, ToolCallDoneEvent) for event in events))
        acc = StreamAccumulator()
        acc.feed(StreamChunk(content="", tool_calls=[call]))
        events = acc.feed(StreamChunk(content="", finish_reason="tool_calls"))
        self.assertEqual(sum(isinstance(event, ToolCallDoneEvent) for event in events), 1)


class StreamLifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def test_cancel_at_eof_or_between_tool_events_stops_dispatch(self):
        for when, expected in (("eof", []), ("after_first", ["a"]), ("after_last", ["a", "b"])):
            with self.subTest(when=when):
                signal = SimpleNamespace(cancelled=False)
                calls = [ToolCall(id=name, name=name) for name in ("a", "b")]

                async def source():
                    yield StreamChunk(content="partial", tool_calls=calls, finish_reason="tool_calls")
                    if when == "eof":
                        signal.cancelled = True

                events = []
                delivered = []
                async for event in StreamAccumulator().stream(source(), signal):
                    events.append(event)
                    if isinstance(event, ToolCallDoneEvent):
                        delivered.append(event.tool_call.name)
                        if when == "after_first" or (when == "after_last" and event.index == 1):
                            signal.cancelled = True
                self.assertEqual(delivered, expected)
                self.assertIsInstance(events[-1], StreamErrorEvent)
                self.assertEqual(events[-1].stop_reason, "cancelled")
                self.assertEqual(events[-1].error.content, "partial")
                self.assertFalse(any(isinstance(e, StreamDoneEvent) for e in events))

    async def test_tool_events_wait_until_source_closes_successfully(self):
        closed = False

        async def source():
            nonlocal closed
            try:
                yield StreamChunk(content="", finish_reason="tool_calls", tool_calls=[ToolCall(id="1", name="f")])
            finally:
                closed = True

        events = StreamAccumulator().stream(source())
        observed = []
        async for event in events:
            if isinstance(event, ToolCallDoneEvent):
                self.assertTrue(closed)
            observed.append(event)
        self.assertEqual(sum(isinstance(event, ToolCallDoneEvent) for event in observed), 1)
        self.assertIsInstance(observed[-1], StreamDoneEvent)

    async def test_cancelled_stream_does_not_emit_tool_events(self):
        signal = SimpleNamespace(cancelled=False)

        async def source():
            yield StreamChunk(content="", finish_reason="tool_calls", tool_calls=[ToolCall(id="1", name="f")])

        observed = []
        async for event in StreamAccumulator().stream(source(), signal):
            observed.append(event)
            signal.cancelled = True
        self.assertFalse(any(isinstance(event, ToolCallDoneEvent) for event in observed))
        self.assertIsInstance(observed[-1], StreamErrorEvent)

    async def test_invalid_arguments_are_only_in_final_response(self):
        call = ToolCall.model_validate({"id": "1", "function": {"name": "f", "arguments": "{"}})

        async def source():
            yield StreamChunk(content="", finish_reason="tool_calls", tool_calls=[call])

        observed = [event async for event in StreamAccumulator().stream(source())]
        self.assertFalse(any(isinstance(event, ToolCallDoneEvent) for event in observed))
        self.assertIsInstance(observed[-1], StreamDoneEvent)
        self.assertIsNotNone(observed[-1].message.metadata["tool_calls"][0]["error"])

    async def test_tool_calls_embedded_only_in_final_response(self):
        call = ToolCall(id="1", name="f")

        async def source():
            yield StreamChunk(content="", response=Response(content="", model="m", tool_calls=[call], finish_reason="tool_calls"))

        observed = [event async for event in StreamAccumulator().stream(source())]
        self.assertEqual(sum(isinstance(event, ToolCallDoneEvent) for event in observed), 1)
        self.assertEqual(observed[-1].message.metadata["stop_reason"], "tool_calls")

    async def test_only_final_tool_calls_are_emitted(self):
        first = ToolCall(id="1", name="f", args={"value": 1})
        final = ToolCall(id="1", name="f", args={"value": 2})

        async def source():
            yield StreamChunk(content="", finish_reason="tool_calls", tool_calls=[first])
            yield StreamChunk(content="", response=Response(content="", model="m", tool_calls=[final], finish_reason="tool_calls"))

        observed = [event async for event in StreamAccumulator().stream(source())]
        tool_events = [event for event in observed if isinstance(event, ToolCallDoneEvent)]
        self.assertEqual(len(tool_events), 1)
        self.assertEqual(tool_events[0].tool_call.args, {"value": 2})
        self.assertEqual(tool_events[0].partial.metadata["tool_calls"][0]["args"], {"value": 2})

    async def test_tool_event_mutation_does_not_change_final_message(self):
        async def source():
            yield StreamChunk(content="", finish_reason="tool_calls", tool_calls=[ToolCall(id="1", name="f", args={"value": 1})])

        async for event in StreamAccumulator().stream(source()):
            if isinstance(event, ToolCallDoneEvent):
                event.tool_call.args["value"] = 99
                event.partial.metadata["tool_calls"][0]["args"]["value"] = 99
            elif isinstance(event, StreamDoneEvent):
                self.assertEqual(event.message.metadata["tool_calls"][0]["args"], {"value": 1})

    async def test_late_chunk_cannot_replace_final_response_tool_calls(self):
        final = ToolCall(id="1", name="f", args={"value": 1})
        late = ToolCall(id="1", name="f", args={"value": 2})

        async def source():
            yield StreamChunk(content="", response=Response(content="", model="m", tool_calls=[final], finish_reason="tool_calls"))
            yield StreamChunk(content="", tool_calls=[late])

        events = [event async for event in StreamAccumulator().stream(source())]
        tool_event = next(event for event in events if isinstance(event, ToolCallDoneEvent))
        self.assertEqual(tool_event.tool_call.args, {"value": 1})
        self.assertEqual(events[-1].message.metadata["tool_calls"][0]["args"], {"value": 1})

    async def test_error_after_tool_terminal_suppresses_tool_events(self):
        async def source():
            yield StreamChunk(content="", finish_reason="tool_calls", tool_calls=[ToolCall(id="1", name="f")])
            raise RuntimeError("connection failed")

        observed = [event async for event in StreamAccumulator().stream(source())]
        self.assertFalse(any(isinstance(event, ToolCallDoneEvent) for event in observed))
        self.assertIsInstance(observed[-1], StreamErrorEvent)
    async def test_cancel_while_waiting_closes_source(self):
        signal = SimpleNamespace(cancelled=False)
        started = asyncio.Event()
        closed = asyncio.Event()

        async def source():
            try:
                started.set()
                await asyncio.Event().wait()
                yield StreamChunk(content="never")
            finally:
                closed.set()

        async def collect():
            return [event async for event in StreamAccumulator().stream(source(), signal)]

        task = asyncio.create_task(collect())
        await started.wait()
        signal.cancelled = True
        events = await asyncio.wait_for(task, timeout=2)
        self.assertIsInstance(events[-1], StreamErrorEvent)
        self.assertEqual(events[-1].stop_reason, "cancelled")
        self.assertTrue(closed.is_set())

    async def test_closing_high_level_stream_closes_source(self):
        closed = asyncio.Event()

        class FakeProvider(Provider):
            def __init__(self, config):
                pass

            def chat(self, messages, *, model, tools=None, **kwargs):
                raise NotImplementedError

            def stream(self, messages, *, model, tools=None, **kwargs):
                raise NotImplementedError

            async def achat(self, messages, *, model, tools=None, **kwargs):
                raise NotImplementedError

            async def achat_stream(self, messages, *, model, tools=None, **kwargs):
                try:
                    yield StreamChunk(content="hello")
                    yield StreamChunk(content="later")
                finally:
                    closed.set()

        events = FakeProvider(None).astream_events([], model="test")
        self.assertIsInstance(await anext(events), StreamStartEvent)
        await events.aclose()
        self.assertTrue(closed.is_set())
