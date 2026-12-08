import asyncio
import inspect
from concurrent.futures import ThreadPoolExecutor
from functools import wraps
from threading import Event
from types import SimpleNamespace
from typing import Annotated

import pytest
from pydantic import BaseModel, Field, RootModel, field_validator

from core.registry import ToolRegistry
from core.tools import ToolResult, tool
from core.tools.core import DEFAULT_TOOL_MAX_BYTES, DEFAULT_TOOL_MAX_LINES, truncate_tool_output
from llm import Message


class Point(BaseModel):
    x: int


@pytest.mark.anyio
async def test_inferred_schema_and_runtime_use_the_same_typed_parameters():
    @tool
    def scale(points: list[Point], /, count: Annotated[int, Field(gt=0)] = 1, *, tool_call_id):
        return [point.x * count for point in points], tool_call_id

    schema = scale.to_openai_schema()["function"]["parameters"]
    assert schema["properties"]["count"]["exclusiveMinimum"] == 0
    assert "tool_call_id" not in schema["properties"]
    assert (await scale.execute({"points": [{"x": 7}]}, tool_call_id="call1")).data == ([7], "call1")
    assert not (await scale.execute({"points": [{"x": 7}], "count": -1}, tool_call_id="call2")).ok


@pytest.mark.anyio
async def test_root_mapping_preserves_typed_keyword_arguments():
    @tool(params_model=RootModel[dict[str, Point]])
    def coordinate(point):
        return point.x

    assert (await coordinate.execute({"point": {"x": 8}})).data == 8


@pytest.mark.anyio
async def test_custom_validator_errors_are_tool_results():
    class Params(BaseModel):
        count: int

        @field_validator("count")
        @classmethod
        def check_count(cls, value):
            if value == 0:
                raise TypeError("invalid count")
            return value

    @tool(params_model=Params)
    def count_items(count):
        return count

    result = await count_items.execute({"count": 0})
    assert not result.ok and "invalid count" in result.error
    assert (await count_items.execute({"count": 2})).data == 2


@pytest.mark.anyio
async def test_raw_schema_validates_before_dispatch_and_accepts_an_empty_schema():
    schema = {
        "type": "object",
        "$defs": {"count": {"type": "integer", "minimum": 1}},
        "properties": {"count": {"$ref": "#/$defs/count"}},
        "required": ["count"],
        "additionalProperties": False,
    }
    calls = []

    def record(args, /, *, tool_call_id):
        calls.append((args, tool_call_id))
        return args

    constrained = tool(record, raw_schema=schema)
    for args in ({}, {"count": 0}, {"count": "2"}, {"count": 2, "unknown": 0}):
        assert not (await constrained.execute(args, tool_call_id="bad")).ok
    assert not calls
    assert (await constrained.execute({"count": 2}, tool_call_id="ok")).ok

    unrestricted = tool(record, raw_schema={})
    assert unrestricted.to_openai_schema()["function"]["parameters"] == {}
    assert (await unrestricted.execute({"other": 3}, tool_call_id="raw")).ok
    assert calls == [({"count": 2}, "ok"), ({"other": 3}, "raw")]

    class Counts(BaseModel):
        count: int

    constrained_model = tool(lambda count: count, raw_schema=schema, params_model=Counts)
    assert not (await constrained_model.execute({"count": "2"})).ok
    assert (await constrained_model.execute({"count": 2})).data == 2

    unrestricted.raw_schema["required"] = ["added"]
    assert unrestricted.to_openai_schema()["function"]["parameters"] == {"required": ["added"]}
    assert not (await unrestricted.execute({}, tool_call_id="missing")).ok


@pytest.mark.parametrize("data", [
    [{"type": "text", "text": "ok"}, 3],
    [{"type": "text", "value": "missing text"}],
    [{"type": "image", "mime_type": "image/png"}],
    [],
])
def test_ordinary_lists_produce_valid_text_messages(data):
    content = ToolResult(ok=True, data=data).serialize()
    assert Message(role="tool", content=content).content == str(data)


def test_valid_content_blocks_are_preserved():
    blocks = [{"type": "text", "text": "preview"}, {"type": "image", "data": "YWJj"}]
    content = ToolResult(ok=True, data=blocks).serialize()
    assert content == blocks
    assert Message(role="tool", content=content).content[1]["mime_type"] == "image/png"


@pytest.mark.parametrize(("content", "max_bytes", "max_lines"), [
    ("x" * (DEFAULT_TOOL_MAX_BYTES + 1), DEFAULT_TOOL_MAX_BYTES, DEFAULT_TOOL_MAX_LINES),
    ("x\n" * (DEFAULT_TOOL_MAX_LINES + 1), DEFAULT_TOOL_MAX_BYTES, DEFAULT_TOOL_MAX_LINES),
    ("汉字🙂" * 100, 89, 3),
    ("a\r\n\r\nb\r\nc", 200, 3),
    ("a\u2028b\u2028c", 200, 2),
    ("x" * 100, 25, 1),
    ("x" * 100, 2, 2),
    ("x", 0, 1),
    ("x", 1, 0),
])
def test_truncation_includes_the_notice_in_both_limits(content, max_bytes, max_lines):
    result = truncate_tool_output(content, max_bytes, max_lines)
    assert len(result.encode("utf-8")) <= max_bytes
    assert len(result.splitlines()) <= max_lines
    if max_bytes >= 18 and max_lines:
        assert "[Output truncated" in result
    if max_bytes == DEFAULT_TOOL_MAX_BYTES:
        assert result.startswith("x")


def test_text_at_the_limit_preserves_whitespace_and_is_utf8_encodable():
    assert truncate_tool_output("a \r\n", 4, 1) == "a \r\n"
    assert truncate_tool_output("x\ud800", 2, 1) == "x?"


@pytest.mark.anyio
async def test_wrapped_async_tools_await_the_result_and_honour_the_deadline():
    entered = asyncio.Event()
    exited = asyncio.Event()

    def decorate(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            return fn(*args, **kwargs)
        return wrapper

    @tool(timeout=0.15)
    @decorate
    async def wrapped(wait: bool):
        if wait:
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                exited.set()
        return "finished"

    assert (await wrapped.execute({"wait": False})).data == "finished"
    result = await asyncio.wait_for(wrapped.execute({"wait": True}), timeout=2)
    assert not result.ok and "timed out" in result.error
    assert entered.is_set() and exited.is_set()


@pytest.mark.anyio
@pytest.mark.parametrize("deadline", [None, 5.0])
async def test_tool_timeout_error_preserves_the_original_cause(deadline):
    @tool(timeout=deadline)
    def inner_timeout():
        raise TimeoutError("connection read timeout")

    result = await inner_timeout.execute({})
    assert not result.ok and "connection read timeout" in result.error
    assert "timed out after" not in result.error


@pytest.mark.anyio
async def test_running_async_tool_is_cancelled_and_joined():
    signal = SimpleNamespace(cancelled=False)
    entered = asyncio.Event()
    exited = asyncio.Event()

    @tool
    async def wait():
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            exited.set()

    call = asyncio.create_task(wait.execute({}, signal=signal))
    await asyncio.wait_for(entered.wait(), timeout=2)
    signal.cancelled = True
    result = await asyncio.wait_for(call, timeout=2)
    assert not result.ok and "interrupted" in result.error and exited.is_set()
    entered.clear()
    assert not (await wait.execute({}, signal=SimpleNamespace(is_cancelled=lambda: True))).ok
    assert not entered.is_set()

    call = asyncio.create_task(wait.execute({}))
    await asyncio.wait_for(entered.wait(), timeout=2)
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call


@pytest.mark.anyio
async def test_timed_out_sync_write_blocks_retries_and_dependent_batch_steps_until_exit():
    release = Event()
    entered = Event()
    writes = []
    updates = []

    @tool(timeout=0.15)
    def write(value: int, on_update):
        entered.set()
        on_update("entered")
        if value == 1:
            assert release.wait(3)
        writes.append(value)
        on_update("finished")

    @tool(is_parallel_safe=True)
    def read():
        return list(writes)

    registry = ToolRegistry()
    registry.register(write)
    registry.register(read)
    try:
        first, second = await asyncio.wait_for(
            registry.execute_batch([("write", {"value": 1}, updates.append), ("read", {})]), timeout=2
        )
        assert entered.is_set() and not first.ok and "timed out" in first.error
        assert first.meta["worker_still_running"] is True
        assert not second.ok and "still running" in second.error
        retry = await write.execute({"value": 2})
        assert not retry.ok and "still running" in retry.error
        assert not writes
    finally:
        release.set()

    async with asyncio.timeout(2):
        while write.has_unfinished_worker:
            await asyncio.sleep(0.001)
    assert writes == [1] and updates == ["entered"]
    assert (await registry.execute_tool(name="write", args={"value": 2})).ok
    assert (await registry.execute_tool(name="read")).data == [1, 2]


@pytest.mark.anyio
async def test_coroutine_returned_by_a_late_worker_is_closed():
    release = Event()
    returned = []

    async def value():
        return 1

    @tool(timeout=0.15)
    def wrapped():
        assert release.wait(3)
        returned.append(value())
        return returned[-1]

    try:
        assert not (await asyncio.wait_for(wrapped.execute({}), timeout=2)).ok
    finally:
        release.set()
    async with asyncio.timeout(2):
        while not returned or inspect.getcoroutinestate(returned[0]) != inspect.CORO_CLOSED:
            await asyncio.sleep(0.001)
    assert not wrapped.has_unfinished_worker


@pytest.mark.anyio
async def test_cancelling_a_queued_invocation_keeps_the_serial_call_reserved():
    entered = asyncio.Event()
    release = asyncio.Event()
    calls = []

    @tool
    async def record(value: int):
        calls.append(value)
        if value == 1:
            entered.set()
            await release.wait()
        return value

    first = asyncio.create_task(record.execute({"value": 1}))
    await asyncio.wait_for(entered.wait(), timeout=2)
    queued_signal = SimpleNamespace(cancelled=False)
    queued = asyncio.create_task(record.execute({"value": 2}, signal=queued_signal))
    third = asyncio.create_task(record.execute({"value": 3}))
    try:
        await asyncio.sleep(0)
        queued_signal.cancelled = True
        assert not (await asyncio.wait_for(queued, timeout=2)).ok
        assert calls == [1]
    finally:
        release.set()
    assert [result.data for result in await asyncio.gather(first, third)] == [1, 3]
    assert calls == [1, 3]


@pytest.mark.anyio
async def test_external_cancellation_keeps_registry_guard_after_unregister():
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = Event()

    @tool
    def write():
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(3)

    @tool
    def read():
        return "done"

    registry = ToolRegistry()
    registry.register(write)
    registry.register(read)
    task = asyncio.create_task(registry.execute_tool(name="write"))
    try:
        await asyncio.wait_for(entered.wait(), timeout=2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        registry.unregister("write")
        assert not (await registry.execute_tool(name="read")).ok
    finally:
        release.set()
    async with asyncio.timeout(2):
        while write.has_unfinished_worker:
            await asyncio.sleep(0.001)
    assert (await registry.execute_tool(name="read")).data == "done"


@pytest.mark.anyio
async def test_parallel_safe_calls_can_run_together():
    both_running = asyncio.Event()
    entered = []

    @tool(is_parallel_safe=True)
    async def read(value: int):
        entered.append(value)
        if len(entered) == 2:
            both_running.set()
        await both_running.wait()
        return value

    registry = ToolRegistry()
    registry.register(read)
    calls = [("read", {"value": 1}), ("read", {"value": 2})]
    results = await asyncio.wait_for(registry.execute_batch(calls), timeout=2)
    assert [result.data for result in results] == [1, 2]


def test_sync_call_expiring_in_the_executor_queue_never_runs():
    calls = []

    @tool(timeout=0.1)
    def record(value: int):
        calls.append(value)

    async def exercise():
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
        release = Event()
        occupied = loop.run_in_executor(None, release.wait, 3)
        try:
            result = await record.execute({"value": 1})
            assert not result.ok and "timed out" in result.error
            assert not result.meta and not record.has_unfinished_worker
        finally:
            release.set()
        await occupied
        assert (await record.execute({"value": 2})).ok
        assert calls == [2]

    asyncio.run(exercise())
