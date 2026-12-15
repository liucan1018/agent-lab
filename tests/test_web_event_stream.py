import asyncio

from agent_lab.web.event_stream import SessionEventStream


def publish(stream, kind="delta", task="a"):
    return stream.publish({"type": kind}, project_id="p", session_id="s", task_id=task)


def subscribe(stream, **kwargs):
    return stream.subscribe(project_id="p", session_id="s", task_id="a", **kwargs)


def test_slow_reader_resync_does_not_interrupt_fast_reader():
    async def run():
        stream = SessionEventStream(capacity=2)
        slow = subscribe(stream, running=True)
        fast = subscribe(stream, running=True)
        first = publish(stream, "message_end")
        assert await anext(slow) == await anext(fast) == first
        assert stream.snapshot_cursor == 1
        for _ in range(3):
            event = publish(stream)
            assert await anext(fast) == event
        [resync] = [event async for event in slow]
        assert resync["type"] == "resync_required"
        assert resync["data"]["reason"] == "window_exceeded"
        assert resync["data"]["earliest_seq"] == 3
        assert stream.snapshot_cursor == 2
        replay = subscribe(stream, running=False, after_seq=stream.snapshot_cursor)
        assert [event["seq"] async for event in replay] == [3, 4]
        assert stream.has_subscribers
        await fast.aclose()
        assert not stream.has_subscribers

    asyncio.run(run())


def test_close_drains_only_the_original_task():
    async def run():
        stream = SessionEventStream()
        first = publish(stream)
        reader = subscribe(stream, running=True)
        assert await anext(reader) == first
        last = publish(stream, "message_end")
        stream.close_run()
        stream.run_start_seq = stream.seq
        following = publish(stream, task="b")
        assert [event async for event in reader] == [last]
        assert [event async for event in subscribe(stream, running=False)] == [following]
        assert stream.snapshot_cursor == last["seq"]

    asyncio.run(run())


def test_waiting_subscriber_wakes_on_publish_and_close():
    async def run():
        stream = SessionEventStream()
        reader = subscribe(stream, running=True)
        pending = asyncio.create_task(anext(reader))
        await asyncio.sleep(0)
        assert stream.has_subscribers
        event = publish(stream)
        assert await asyncio.wait_for(pending, 1) == event
        pending = asyncio.create_task(anext(reader, None))
        await asyncio.sleep(0)
        stream.close_run()
        assert await asyncio.wait_for(pending, 1) is None
        assert not stream.has_subscribers

    asyncio.run(run())
