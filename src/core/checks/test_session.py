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
        session.add_message("assistant", "Committed")

    assert len(attempts) == 2 and attempts[0] == attempts[1]
    assert [m.content for m in Session.load(session.path).get_state().messages] == ["Initial", "Committed"]
    assert list(tmp_path.glob("*.tmp")) == []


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
