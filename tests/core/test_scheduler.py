import asyncio
from threading import Event
from types import SimpleNamespace

import pytest

from core.registry import ToolRegistry, tool

pytestmark = pytest.mark.anyio


async def test_mixed_batch_has_parallel_read_groups_and_ordered_results():
    registry = ToolRegistry(max_concurrency=2)
    entered = []
    gates = [asyncio.Event(), asyncio.Event()]

    @tool(is_parallel_safe=True)
    async def read(i: int):
        entered.append(i)
        if i % 2:
            gates[i // 2].set()
        await gates[i // 2].wait()
        return i

    @tool
    async def write():
        entered.append("write")
        return "write"

    registry.register(read)
    registry.register(write)
    calls = [("read", {"i": i}) for i in range(4)]
    calls.insert(2, "write")
    results = await asyncio.wait_for(registry.execute_batch(calls), 2)
    assert entered == [0, 1, "write", 2, 3]
    assert [r.data for r in results] == entered


async def test_writer_blocks_later_readers_across_batches_and_direct_calls():
    registry = ToolRegistry()
    started, release = asyncio.Event(), asyncio.Event()
    order = []

    @tool(is_parallel_safe=True)
    async def read():
        order.append("read")
        started.set()
        await release.wait()

    @tool
    async def write():
        order.append("write")
        await asyncio.sleep(0)
        order.append("done")

    registry.register(read)
    registry.register(write)
    first = asyncio.create_task(registry.execute_batch(["read"]))
    await asyncio.wait_for(started.wait(), 2)
    writer = asyncio.create_task(registry.execute_tool("write"))
    last = asyncio.create_task(registry.execute_batch(["read"]))
    for _ in range(5):
        await asyncio.sleep(0)
    assert order == ["read"]
    release.set()
    await asyncio.wait_for(asyncio.gather(first, writer, last), 2)
    assert order == ["read", "write", "done", "read"]


async def test_cancel_waiting_writer_and_running_batch():
    registry = ToolRegistry()
    started = asyncio.Event()

    @tool(is_parallel_safe=True)
    async def read():
        started.set()
        await asyncio.Event().wait()

    @tool
    async def write():
        return 42

    registry.register(read)
    registry.register(write)
    batch = asyncio.create_task(registry.execute_batch(["read", "write"]))
    await asyncio.wait_for(started.wait(), 2)
    signal = SimpleNamespace(cancelled=False)
    waiting = asyncio.create_task(registry.execute_tool("write", signal=signal))
    await asyncio.sleep(0)
    signal.cancelled = True
    assert not (await asyncio.wait_for(waiting, 1)).ok
    batch.cancel()
    with pytest.raises(asyncio.CancelledError):
        await batch
    assert (await asyncio.wait_for(registry.execute_tool("write"), 1)).data == 42


async def test_dynamic_success_dependencies_and_limit():
    registry = ToolRegistry(max_concurrency=2)
    released = asyncio.Event()
    entered = []

    @tool(is_parallel_safe=True)
    async def read(i: int):
        entered.append(i)
        if i == 0:
            await released.wait()
        if i == 1:
            await asyncio.sleep(0)
            assert entered == [0, 1]
        if i == 2:
            released.set()
            raise ValueError("failed")
        return i

    @tool
    async def write():
        return "ran"

    registry.register(read)
    registry.register(write)
    calls = [("read", {"i": i}) for i in range(6)] + ["write"]
    result = await asyncio.wait_for(
        registry.execute_batch(calls, requires={2: [1], 3: [2], 4: [3]}), 2
    )
    assert entered == [0, 1, 5, 2]
    assert [r.ok for r in result] == [True, True, False, False, False, True, True]
    assert "Skipped" in result[4].error
    assert result[6].data == "ran"


@pytest.mark.parametrize("requires", [{1: [0], 0: [1]}, {0: [2]}, {-1: []}])
async def test_invalid_plan_has_no_side_effects(requires):
    registry = ToolRegistry()
    entered = []

    @tool
    async def write():
        entered.append(True)

    registry.register(write)
    results = await registry.execute_batch(["write", "write"], requires=requires)
    assert not entered
    assert len(results) == 2 and all(not r.ok for r in results)


async def test_cancelled_sync_reader_blocks_writes_after_unregister():
    registry = ToolRegistry()
    started, release = Event(), Event()

    @tool(is_parallel_safe=True)
    def read():
        started.set()
        release.wait(3)

    @tool
    async def write():
        return True

    registry.register(read)
    registry.register(write)
    task = asyncio.create_task(registry.execute_tool("read"))
    try:
        assert await asyncio.to_thread(started.wait, 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        registry.unregister("read")
        assert "still running" in (await registry.execute_tool("write")).error
    finally:
        release.set()
    async with asyncio.timeout(2):
        while read.has_unfinished_reader:
            await asyncio.sleep(0)
    assert (await registry.execute_tool("write")).ok
