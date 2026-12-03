import base64
import io
import json

import pytest
from PIL import Image

from core.agent import Agent
from core.context import ContextSessionBridge, budget_tool_results
from core.session import Session, SessionStore
from core.task_store import TaskStore
from llm.models import Message

from .fakes import FakeLLM


def test_default_store_creates_new_sessions_and_opens_legacy_sessions(tmp_path):
    legacy = SessionStore(".my_agent_core/sessions", workspace=tmp_path)
    original = legacy.create()
    original.add_message("user", "Original")

    store = SessionStore(workspace=tmp_path)
    created = store.create()
    assert created.path.parent == tmp_path / ".agent-lab" / "sessions"
    assert {meta.id for meta in store.list()} == {original.id, created.id}
    assert [meta.id for meta in legacy.list()] == [original.id]

    resumed = store.open(original.id)
    assert resumed.path == original.path
    assert resumed.workspace == tmp_path
    resumed.add_message("assistant", "Resumed")
    restored = Session.load(original.path)
    assert restored.workspace == tmp_path
    assert [message.content for message in restored.get_full_history_messages()] == [
        "Original", "Resumed",
    ]


def test_forking_legacy_session_copies_images_to_new_session_directory(tmp_path):
    image = io.BytesIO()
    Image.new("RGB", (1, 1)).save(image, format="PNG")
    data = base64.b64encode(image.getvalue()).decode("ascii")
    original = SessionStore(".my_agent_core/sessions", workspace=tmp_path).create()
    entry = original.add_message("user", [{"type": "image", "data": data}])

    fork = SessionStore(workspace=tmp_path).fork(original.id, entry.id)

    assert fork.path.parent == tmp_path / ".agent-lab" / "sessions"
    assert Session.load(fork.path).get_full_history_messages()[0].content[0]["data"] == data


@pytest.mark.parametrize("state_name", [".agent-lab", ".my_agent_core"])
def test_agent_state_uses_bound_workspace_when_session_root_is_custom(
    tmp_path, monkeypatch, state_name,
):
    workspace = tmp_path / "workspace"
    project_state = workspace / state_name
    (project_state / "memory").mkdir(parents=True)
    (project_state / "tasks.json").write_text('{"tasks": []}', encoding="utf-8")
    elsewhere = tmp_path / "elsewhere"
    (elsewhere / ".agent-lab" / "memory").mkdir(parents=True)
    (elsewhere / ".agent-lab" / "tasks.json").write_text('{"tasks": []}', encoding="utf-8")
    monkeypatch.chdir(elsewhere)

    session_root = tmp_path / "custom-sessions"
    store = SessionStore(root=session_root, workspace=workspace)
    original = store.create()
    original.cwd = str(elsewhere)
    original.save()
    session = store.open(original.id)

    assert session.path.parent == session_root
    assert session.cwd == str(elsewhere)
    assert Session.load(session.path).workspace == session_root
    agent = Agent(
        llm=FakeLLM([]), tools=[], session=session, skill_dirs=[], subagent_dirs=[], plugin_dirs=[],
    )
    assert agent.task_store.file_path == project_state / "tasks.json"
    assert agent.memory_store.mem_dir == project_state / "memory"


@pytest.mark.anyio
async def test_new_task_store_creates_file_under_agent_lab(tmp_path):
    store = TaskStore(tmp_path)
    task = await store.create("Example")

    assert store.file_path == tmp_path / ".agent-lab" / "tasks.json"
    saved = json.loads(store.file_path.read_text(encoding="utf-8"))
    assert saved["tasks"][0]["id"] == task.id


def test_tool_results_stay_next_to_session_and_keep_distinct_outputs(tmp_path):
    session_root = tmp_path / "custom"
    first = Session(path=session_root / "first.jsonl")
    second = Session(path=session_root / "second.jsonl")
    first_dir = ContextSessionBridge(first).results_dir()
    second_dir = ContextSessionBridge(second).results_dir()
    assert first_dir == session_root / "tool-results" / "first.jsonl"
    assert second_dir == session_root / "tool-results" / "second.jsonl"

    messages = [
        Message(role="tool", content=content, metadata={"tool_call_id": "provider/call-1"})
        for content in ("First tool output", "Second tool output")
    ]
    previews = budget_tool_results(messages, max_chars=1, results_dir=first_dir)
    budget_tool_results(messages[:1], max_chars=1, results_dir=second_dir)

    first_files = {path.read_text(encoding="utf-8") for path in first_dir.glob("*.txt")}
    second_files = {path.read_text(encoding="utf-8") for path in second_dir.glob("*.txt")}
    assert first_files == {"First tool output", "Second tool output"}
    assert second_files == {"First tool output"}
    assert all(str(first_dir) in message.content for message in previews)
