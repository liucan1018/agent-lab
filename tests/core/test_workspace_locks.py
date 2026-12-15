import asyncio
from threading import Barrier, Event

import pytest

from agent_lab.tools import filesystem as fs
from core.agent import Agent
from core.registry import ToolRegistry, tool
from core.scheduler.resources import Access, WorkspaceLockManager
from core.session import Session
from llm.models import ToolCall

from .fakes import FakeLLM, response

pytestmark = pytest.mark.anyio


def agent(root, name, tools, **kwargs):
    return Agent(
        llm=kwargs.pop("llm", FakeLLM([])), tools=tools,
        session=Session(path=root / f"{name}.jsonl", workspace=root),
        skill_dirs=[], plugin_dirs=[], memory_dir=False, task_store=False, **kwargs,
    )


async def test_real_file_batch_parallel_writes_then_alias_edit_and_read(tmp_path, monkeypatch):
    both = Barrier(2, timeout=3)
    original = fs._write_text

    def write(target, rel, content, **kwargs):
        if content in ("first", "second"):
            both.wait()
        return original(target, rel, content, **kwargs)

    monkeypatch.setattr(fs, "_write_text", write)
    reg = ToolRegistry()
    for factory in (fs.make_write_file_tool, fs.make_edit_file_tool, fs.make_read_file_tool):
        reg.register(factory(tmp_path))
    results = await reg.execute_batch([
        ("write_file", {"path": "a", "content": "first"}),
        ("write_file", {"path": "b", "content": "second"}),
        ("edit_file", {"path": "d/../a", "old_text": "first", "new_text": "edited"}),
        {"function": {"name": "read_file", "arguments": '{"path":"./a"}'}},
    ])
    assert all(r.ok for r in results), results
    assert "edited" in results[-1].data
    assert (tmp_path / "b").read_text() == "second"


async def test_agents_share_conflicts_but_allow_unrelated_files(tmp_path):
    started, release = asyncio.Event(), asyncio.Event()

    @tool(file_resource=lambda args: tmp_path / args["path"])
    async def change(path: str):
        started.set()
        await release.wait()
        (tmp_path / path).write_text("new")

    a = agent(tmp_path, "one", [change])
    b = agent(tmp_path / ".", "two", [fs.make_read_file_tool(tmp_path)])
    assert a.registry.lock_manager is b.registry.lock_manager
    assert a.registry.lock_manager is not WorkspaceLockManager.for_workspace(tmp_path / "other")
    (tmp_path / "b").write_text("independent")
    writer = asyncio.create_task(a.registry.execute_tool(("change", {"path": "a"})))
    await asyncio.wait_for(started.wait(), 2)
    reader = asyncio.create_task(b.registry.execute_tool(("read_file", {"path": "./a"})))
    try:
        other = await asyncio.wait_for(b.registry.execute_tool(("read_file", {"path": "b"})), 2)
        assert other.ok and not reader.done()
    finally:
        release.set()
    assert (await writer).ok
    assert "new" in (await asyncio.wait_for(reader, 2)).data


async def test_detached_file_worker_across_agents_and_loops(tmp_path):
    started, release = Event(), Event()

    @tool(file_resource=lambda args: tmp_path / args["path"])
    def change(path: str):
        started.set()
        release.wait(4)

    a = agent(tmp_path, "one", [change])
    b = agent(tmp_path, "two", [fs.make_write_file_tool(tmp_path)])
    task = asyncio.create_task(a.registry.execute_tool(("change", {"path": "a"})))

    async def write(path):
        return await b.registry.execute_tool(("write_file", {"path": path, "content": "ok"}))

    try:
        assert await asyncio.to_thread(started.wait, 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        a.registry.unregister("change")
        assert "still running" in (await asyncio.to_thread(asyncio.run, write("a"))).error
        assert (await write("b")).ok
    finally:
        release.set()
    async with asyncio.timeout(2):
        while not (await write("a")).ok:
            await asyncio.sleep(0)


async def test_waiting_global_writer_cancellation_releases_later_reader(tmp_path):
    manager = WorkspaceLockManager()
    async with manager.hold(Access(True, tmp_path / "a"), "read", None):
        async def enter(access):
            async with manager.hold(access, "test", None):
                return True

        writer = asyncio.create_task(enter(Access(False)))
        reader = asyncio.create_task(enter(Access(True, tmp_path / "b")))
        await asyncio.sleep(0)
        assert not writer.done() and not reader.done()
        writer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await writer
        assert await asyncio.wait_for(reader, 1)


async def test_builtin_delegation_does_not_own_child_workspace_lock(tmp_path):
    definitions = tmp_path / "definitions"
    definitions.mkdir()
    (definitions / "writer.md").write_text(
        "---\nname: writer\ndescription: Write a file.\n---\nUse write_file."
    )
    llm = FakeLLM([
        response(tool_calls=[ToolCall(id="write", name="write_file",
                                      args={"path": "a", "content": "done"})]),
        response("complete"),
    ])
    parent = agent(tmp_path, "parent", [fs.make_write_file_tool(tmp_path)],
                   llm=llm, subagent_dirs=[definitions])
    result = await asyncio.wait_for(parent.registry.execute_tool(
        ("task", {"prompt": "write", "agent_type": "writer"})
    ), 4)
    assert result.ok and result.data == "complete", result
    assert (tmp_path / "a").read_text() == "done"


async def test_cross_loop_waiter_wakes_on_release(tmp_path):
    manager = WorkspaceLockManager.for_workspace(tmp_path)
    queued = Event()

    async def other_loop():
        async def signal_queued():
            queued.set()

        asyncio.create_task(signal_queued())
        async with manager.hold(Access(False, tmp_path / "a"), "write", None):
            return True

    async with manager.hold(Access(True, tmp_path / "a"), "read", None):
        waiter = asyncio.create_task(asyncio.to_thread(asyncio.run, other_loop()))
        assert await asyncio.to_thread(queued.wait, 2)
        assert not waiter.done()
    assert await asyncio.wait_for(waiter, 2)


async def test_hard_link_and_managed_writes_fall_back_to_workspace(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from agent_lab.web.checkpoints import ACTIVE_TASK_CONTEXT

    target = tmp_path / "a"
    target.write_text("text")
    alias = tmp_path / "alias"
    try:
        alias.hardlink_to(target)
    except PermissionError:
        # 受限的 Windows 环境可能允许读取链接数，却不允许创建硬链接。
        alias.write_text("text")
        stat = type(target).stat

        def linked_stat(path, **kwargs):
            info = stat(path, **kwargs)
            if path in (target, alias):
                return SimpleNamespace(st_mode=info.st_mode, st_nlink=2)
            return info

        monkeypatch.setattr(type(target), "stat", linked_stat)
    write = fs.make_write_file_tool(tmp_path)
    assert ToolRegistry._access(write, {"path": "alias"}) == Access(False)
    assert ToolRegistry._access(write, {"path": "a"}) == Access(False)
    token = ACTIVE_TASK_CONTEXT.set(object())
    try:
        assert ToolRegistry._access(write, {"path": "new"}) == Access(False)
    finally:
        ACTIVE_TASK_CONTEXT.reset(token)
    assert ToolRegistry._access(write, {"path": "new"}) == Access(False, tmp_path / "new")
