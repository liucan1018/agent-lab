import base64
import io
import os
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
from PIL import Image

from core.session import MessageEntry, Session, SessionConflictError, SessionJsonlError
from llm.models import Message


def test_stale_session_cannot_overwrite_committed_messages(tmp_path):
    session = Session(path=tmp_path / "session.jsonl")
    session.add_message("user", "Initial")
    stale = Session.load(session.path)
    session.add_message("assistant", "Committed")

    with pytest.raises(SessionConflictError, match="Reopen"):
        stale.add_message("assistant", "Stale")

    assert [message.content for message in stale.get_state().messages] == ["Initial"]
    reloaded = Session.load(session.path)
    reloaded.add_message("user", "Next")
    assert [message.content for message in reloaded.get_state().messages] == [
        "Initial", "Committed", "Next",
    ]


def test_session_checks_the_revision_under_the_write_lock(tmp_path):
    session = Session(path=tmp_path / "session.jsonl")
    session.add_message("user", "Initial")
    ready = Barrier(2, timeout=5)

    def write(message):
        snapshot = Session.load(session.path)
        ready.wait()
        try:
            snapshot.add_message("assistant", message)
        except SessionConflictError:
            return None
        return message

    with ThreadPoolExecutor(max_workers=2) as pool:
        saved = [message for message in pool.map(write, ["One", "Two"]) if message is not None]

    assert len(saved) == 1
    assert [m.content for m in Session.load(session.path).get_state().messages] == ["Initial", *saved]


@pytest.mark.anyio
async def test_append_only_storage_also_invalidates_loaded_snapshot(tmp_path):
    session = Session(path=tmp_path / "session.jsonl")
    initial = session.add_message("user", "Initial")
    appended = MessageEntry(
        parent_id=initial.id, message=Message(role="assistant", content="Appended"),
    )
    await session.storage.append(appended)

    with pytest.raises(SessionConflictError):
        session.save()
    assert (await session.storage.read_all())[-1] == appended


def test_failed_save_rolls_back_in_memory_changes(tmp_path):
    session = Session(path=tmp_path / "session.jsonl")
    session.add_message("user", "Initial")

    with pytest.raises(SessionJsonlError):
        session.add_message("assistant", "Invalid", invalid_metadata=object())

    assert [m.content for m in session.get_state().messages] == ["Initial"]
    assert [m.content for m in Session.load(session.path).get_state().messages] == ["Initial"]
    session.add_message("assistant", "Retry")
    assert [m.content for m in Session.load(session.path).get_state().messages] == ["Initial", "Retry"]


def test_snapshot_retries_a_transient_windows_sharing_failure(tmp_path, monkeypatch):
    session = Session(path=tmp_path / "session.jsonl")
    session.add_message("user", "Initial")
    original_replace = os.replace
    attempts = []

    def replace(source, target):
        attempts.append((source, target))
        if len(attempts) == 1:
            error = PermissionError("Temporary sharing failure")
            error.winerror = 5
            raise error
        original_replace(source, target)

    with monkeypatch.context() as scope:
        scope.setattr(os, "replace", replace)
        session.save()

    assert len(attempts) == 2 and attempts[0] == attempts[1]
    assert [m.content for m in Session.load(session.path).get_state().messages] == ["Initial"]
    assert list(tmp_path.glob("*.tmp")) == []


def test_session_incremental_operations_use_true_append_only_without_rewrite(tmp_path, monkeypatch):
    session = Session(path=tmp_path / "append.jsonl")
    e1 = session.add_message("user", "Root")

    def forbid_replace(_src, _dst):
        raise AssertionError("Incremental append operations must not trigger full-file os.replace")

    with monkeypatch.context() as scope:
        scope.setattr(os, "replace", forbid_replace)
        e2 = session.add_message("assistant", "Reply A")
        e3 = session.add_message("user", "Followup A")
        session.rewind(e1.id)
        e4 = session.add_message("assistant", "Branch B")
        session.add_summary_cache(
            "Summary B",
            covered_count=1,
            retained_tail=[],
            tokens_before=42,
        )
        session.rewind(e4.id)

    reloaded = Session.load(session.path)
    assert reloaded.tree.current_id == e4.id
    assert reloaded.compaction_floor == e4.id
    assert [m.content for m in reloaded.get_current_path_messages()] == ["Root", "Branch B"]
    assert reloaded.get_latest_compaction_cache()["summary"] == "Summary B"
    assert e2.id in reloaded.tree.entries and e3.id in reloaded.tree.entries


def test_session_images_round_trip_and_fork_across_directories(tmp_path):
    buffer = io.BytesIO()
    Image.new("RGB", (2, 1)).save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    session = Session(path=tmp_path / "source" / "session.jsonl")
    entry = session.add_message("user", [
        {"type": "text", "text": "Example"},
        {"type": "image", "data": f"data:image/png;base64,{encoded}"},
    ])

    reloaded = Session.load(session.path)
    stored_image = reloaded.get_current_path_messages(hydrate_images=False)[0].content[1]
    assert (reloaded.path.parent / stored_image["asset_path"]).read_bytes() == buffer.getvalue()
    assert stored_image["width"] == 2
    fork = reloaded.fork(entry.id, tmp_path / "fork" / "session.jsonl")
    restored_image = Session.load(fork.path).get_full_history_messages()[0].content[1]
    assert restored_image["data"] == encoded
    assert "asset_path" not in restored_image


def test_session_images_and_compaction_cache_enforce_the_same_directory(tmp_path):
    session = Session(path=tmp_path / "session.jsonl")
    reference = Message(role="user", content=[{"type": "image", "asset_path": "outside.png"}])
    session.append_entry(MessageEntry(message=reference))
    session.add_summary_cache(
        "Summary", covered_count=0, retained_tail=[reference.model_dump()], tokens_before=10,
    )
    reloaded = Session.load(session.path)

    with pytest.raises(ValueError, match="inside the images directory"):
        reloaded.get_full_history_messages()
    with pytest.raises(ValueError, match="inside the images directory"):
        reloaded.get_latest_compaction_cache()


def test_session_store_delete_cleans_associated_artifacts(tmp_path):
    from core.session import SessionStore

    store = SessionStore(workspace=tmp_path)
    target = store.create()
    other = store.create()

    # 模拟关联的 tool-results 目录与子代理会话
    tool_dir = target.path.parent / "tool-results" / target.path.name
    tool_dir.mkdir(parents=True)
    (tool_dir / "abc.txt").write_text("big output", encoding="utf-8")

    subagents_dir = target.path.parent / "subagents"
    child_of_target = Session(
        path=subagents_dir / "agent-child-1.jsonl",
        workspace=tmp_path,
        metadata={"parent_session_id": target.id, "agent_type": "default"},
    )
    child_of_target.save()

    child_of_other = Session(
        path=subagents_dir / "agent-child-2.jsonl",
        workspace=tmp_path,
        metadata={"parent_session_id": other.id, "agent_type": "default"},
    )
    child_of_other.save()

    store.delete(target.id)

    assert not target.path.exists()
    assert not tool_dir.exists()
    assert not child_of_target.path.exists()
    # 不影响其他会话及其子代理
    assert other.path.exists()
    assert child_of_other.path.exists()


@pytest.mark.anyio
async def test_memory_and_task_stores_preserve_concurrent_instance_writes(tmp_path):
    from core.memory import MemoryStore
    from core.task_store import TaskStore

    mem_dir = tmp_path / "memory"
    mem_a = MemoryStore(mem_dir)
    mem_a.load_from_disk()
    mem_b = MemoryStore(mem_dir)
    mem_b.load_from_disk()

    assert "Added" in mem_a.add("memory", "fact from A")
    assert "Added" in mem_b.add("memory", "fact from B")

    mem_check = MemoryStore(mem_dir)
    mem_check.load_from_disk()
    snapshot = mem_check.format_for_system_prompt("memory") or ""
    assert "fact from A" in snapshot and "fact from B" in snapshot

    task_a = TaskStore(tmp_path)
    task_b = TaskStore(tmp_path)
    t1 = await task_a.create("First task")
    t2 = await task_b.create("Second task")
    assert t1.id != t2.id

    task_check = TaskStore(tmp_path)
    subjects = {t.subject for t in task_check.list()}
    assert subjects == {"First task", "Second task"}
