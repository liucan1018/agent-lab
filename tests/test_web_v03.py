"""离线验证工作模式、文件预览、变更审查和检查点撤销。"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agent_lab.app import CodingAssistantConfig
from agent_lab.web.checkpoints import CheckpointManager, CheckpointStorageError
from agent_lab.web.server import create_app
from llm.client import LLM
from llm.events import StreamDoneEvent
from llm.models import Response, ToolCall

SECRET = "marker-v03-secret-key"
FORM = dict(provider="deepseek", model="v03-model", name="V03", api_key=SECRET, source="memory")


@pytest.fixture
def workspace_pair(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    for prefix in ("OPENAI", "DEEPSEEK"):
        for var in ("API_KEY", "BASE_URL", "MODEL"):
            monkeypatch.delenv(prefix + "_" + var, raising=False)
    proj = tmp_path / "non_git_project"
    proj.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir(parents=True)
    return proj, outside


def _make_client(proj: Path, **cfg_kwargs):
    app = create_app(
        config=CodingAssistantConfig(workspace=proj, approval=cfg_kwargs.pop("approval", "ask"), **cfg_kwargs),
        data_dir=proj.parent / "web-data",
    )
    return TestClient(app)


def _configure_model(client: TestClient) -> dict:
    resp = client.post("/api/models", json=FORM)
    assert resp.status_code == 200, resp.text
    return resp.json()["profiles"][0]


def _wait_for_approval(client: TestClient, job) -> list[dict]:
    for _ in range(150):
        items = client.get("/api/approvals").json()
        if items or job.done():
            return items
        time.sleep(0.02)
    return client.get("/api/approvals").json()


def test_c05_work_modes_plan_versioning_and_duplicate_approval(
    workspace_pair: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证只读模式、计划版本和审批请求的有效性。"""
    proj, _ = workspace_pair
    auth_file = proj / "src" / "auth.py"
    auth_file.parent.mkdir(parents=True)
    auth_file.write_text("TIMEOUT = 30\n", encoding="utf-8")

    turn_script: list[Response] = []

    async def fake_stream(self, **kwargs):
        msg = turn_script.pop(0)
        yield StreamDoneEvent(msg.to_message())

    monkeypatch.setattr(LLM, "astream_events", fake_stream)

    with _make_client(proj, approval="ask") as c, ThreadPoolExecutor(1) as pool:
        _configure_model(c)

        # 只读模式拒绝写入后，历史仍需保留配对的工具结果。
        turn_script.extend(
            [
                Response(
                    model="v03-model",
                    content="",
                    finish_reason="tool_calls",
                    tool_calls=[
                        ToolCall(id="ask-w1", name="write_file", args={"path": "src/auth.py", "content": "HACKED"})
                    ],
                ),
                Response(model="v03-model", content="当前为 Ask 只读模式，无法修改 src/auth.py。", finish_reason="stop"),
            ]
        )
        res = c.post("/api/chat/stream", json={"message": "请直接修改 auth.py", "draft": True, "mode": "ask"})
        assert res.status_code == 200
        assert auth_file.read_text(encoding="utf-8") == "TIMEOUT = 30\n"
        history = c.get("/api/sessions/current/messages").json()
        sid = history["session_id"]
        tool_calls = [tc for m in history["messages"] for tc in m["tool_calls"]]
        assert len(tool_calls) == 1
        assert tool_calls[0]["id"] == "ask-w1"
        assert tool_calls[0]["is_error"] is True

        # 修订计划后，旧版本的确认和执行请求都应失效。
        turn_script.append(
            Response(
                model="v03-model",
                content="# 目标\n修复登录超时\n# 涉及文件\n- `src/auth.py`\n# 步骤\n1. 调整超时为 10 秒\n# 验证\n运行测试",
                finish_reason="stop",
            )
        )
        r_plan1 = c.post("/api/chat/stream", json={"message": "制定修复计划", "session_id": sid, "mode": "plan"})
        assert r_plan1.status_code == 200
        assert "plan_ready" in r_plan1.text
        plans = c.get(f"/api/plans?session_id={sid}").json()
        assert len(plans) == 1
        plan_id = plans[0]["plan_id"]
        assert plans[0]["version"] == 1

        turn_script.append(
            Response(
                model="v03-model",
                content="# 目标\n保留公开接口并修复超时\n# 涉及文件\n- `src/auth.py`\n# 步骤\n1. 调整超时为 10 秒\n2. 保留接口",
                finish_reason="stop",
            )
        )
        r_plan2 = c.post(
            "/api/chat/stream",
            json={"message": "补充：保留公开接口", "session_id": sid, "mode": "plan", "plan_id": plan_id},
        )
        assert r_plan2.status_code == 200
        plans = c.get(f"/api/plans?session_id={sid}").json()
        assert plans[0]["version"] == 2

        assert c.post(f"/api/plans/{plan_id}/confirm", json={"version": 1}).status_code == 409
        assert (
            c.post(
                "/api/chat/stream",
                json={"message": "按 v1 执行", "session_id": sid, "mode": "agent", "plan_id": plan_id, "plan_version": 1},
            ).status_code
            == 409
        )

        # 确认最新计划后，同一审批只能生效一次。
        turn_script.extend(
            [
                Response(
                    model="v03-model",
                    content="",
                    finish_reason="tool_calls",
                    tool_calls=[
                        ToolCall(
                            id="agent-e1",
                            name="edit_file",
                            args={"path": "src/auth.py", "old_text": "TIMEOUT = 30", "new_text": "TIMEOUT = 10"},
                        )
                    ],
                ),
                Response(model="v03-model", content="已按 v2 计划更新超时。", finish_reason="stop"),
            ]
        )
        job = pool.submit(
            c.post,
            "/api/chat/stream",
            json={"message": "确认 v2 执行", "session_id": sid, "mode": "agent", "plan_id": plan_id, "plan_version": 2},
        )
        approvals = _wait_for_approval(c, job)
        assert len(approvals) == 1
        aid = approvals[0]["approval_id"]
        assert approvals[0]["relative_path"] == "src/auth.py"
        assert approvals[0]["operation_type"] == "modify"
        assert "-TIMEOUT = 30" in (approvals[0]["preview_diff"] or "")

        first_decision = c.post(f"/api/approvals/{aid}", json={"approved": True})
        assert first_decision.status_code == 200
        dup_decision = c.post(f"/api/approvals/{aid}", json={"approved": True})
        assert dup_decision.status_code == 409

        stream_res = job.result(timeout=5)
        assert stream_res.status_code == 200
        assert auth_file.read_text(encoding="utf-8") == "TIMEOUT = 10\n"


def test_c06_files_preview_security_and_stale_approval(
    workspace_pair: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证文件可见范围、预览限制和审批期间的文件变更。"""
    proj, outside = workspace_pair
    (proj / "empty_dir").mkdir()
    (proj / ".git").mkdir()
    (proj / ".git" / "config").write_text("ignored", encoding="utf-8")
    (proj / ".env").write_text("API_SECRET=123\n", encoding="utf-8")
    (proj / "bin.dat").write_bytes(b"\x00\x01\x02binary")
    (proj / "big.txt").write_text("\n".join(f"line-{i}" for i in range(1, 451)) + "\n", encoding="utf-8")
    target = proj / "app.py"
    target.write_text("v = 1\n", encoding="utf-8")
    (outside / "secret.txt").write_text("outside-data", encoding="utf-8")

    turn_script: list[Response] = []

    async def fake_stream(self, **kwargs):
        msg = turn_script.pop(0)
        yield StreamDoneEvent(msg.to_message())

    monkeypatch.setattr(LLM, "astream_events", fake_stream)

    with _make_client(proj, approval="ask") as c, ThreadPoolExecutor(1) as pool:
        _configure_model(c)

        # 目录排在文件之前，忽略版本库目录。
        tree = c.get("/api/files/tree").json()
        names = [e["name"] for e in tree["entries"]]
        assert names[0] == "empty_dir"
        assert ".git" not in names
        empty_tree = c.get("/api/files/tree?path=empty_dir").json()
        assert empty_tree["empty"] is True
        assert c.get("/api/files/tree?path=nonexistent").status_code == 404

        p1 = c.get("/api/files/preview?path=big.txt&start_line=1").json()
        assert p1["truncated"] is True
        assert p1["start_line"] == 1 and p1["end_line"] == 200 and p1["total_lines"] == 450
        p2 = c.get("/api/files/preview?path=big.txt&start_line=201").json()
        assert p2["start_line"] == 201 and p2["end_line"] == 400

        pbin = c.get("/api/files/preview?path=bin.dat").json()
        assert pbin["is_binary"] is True and pbin["lines"] == [] and pbin["size"] == 9

        assert c.get("/api/files/preview?path=../outside/secret.txt").status_code == 403

        # 敏感文件不得引用，已变更的引用需重新确认。
        assert (
            c.post(
                "/api/chat/stream",
                json={"message": "看下配置", "draft": True, "mode": "ask", "context_refs": [{"path": ".env"}]},
            ).status_code
            == 403
        )
        app_preview = c.get("/api/files/preview?path=app.py").json()
        target.write_text("v = 2\n", encoding="utf-8")
        assert (
            c.post(
                "/api/chat/stream",
                json={
                    "message": "分析 app.py",
                    "draft": True,
                    "mode": "ask",
                    "context_refs": [{"path": "app.py", "sha256": app_preview["sha256"]}],
                },
            ).status_code
            == 409
        )

        # 批准前目标文件发生变化，旧审批不能覆盖外部改动。
        turn_script.extend(
            [
                Response(
                    model="v03-model",
                    content="",
                    finish_reason="tool_calls",
                    tool_calls=[
                        ToolCall(id="stale-1", name="edit_file", args={"path": "app.py", "old_text": "v = 2", "new_text": "v = 3"})
                    ],
                ),
                Response(model="v03-model", content="审批因文件外部变更失效。", finish_reason="stop"),
            ]
        )
        job = pool.submit(c.post, "/api/chat/stream", json={"message": "改 app.py", "draft": True, "mode": "agent"})
        approvals = _wait_for_approval(c, job)
        assert len(approvals) == 1
        target.write_text("v = 999 # edited externally\n", encoding="utf-8")
        approve_res = c.post(f"/api/approvals/{approvals[0]['approval_id']}", json={"approved": True})
        assert approve_res.status_code == 409
        assert job.result(timeout=5).status_code == 200
        assert target.read_text(encoding="utf-8") == "v = 999 # edited externally\n"


def test_c07_aggregated_net_diff_unchanged_and_rejected_test(
    workspace_pair: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证同一文件多次编辑后的净差异和被拒绝的验证命令。"""
    proj, _ = workspace_pair
    (proj / "main.py").write_text("a = 1\nb = 2\n", encoding="utf-8")
    (proj / "noop.py").write_text("stay = True\n", encoding="utf-8")

    turn_script: list[Response] = [
        Response(
            model="v03-model",
            content="",
            finish_reason="tool_calls",
            tool_calls=[
                ToolCall(id="e1", name="edit_file", args={"path": "main.py", "old_text": "a = 1", "new_text": "a = 2"}),
                ToolCall(id="e2", name="edit_file", args={"path": "main.py", "old_text": "a = 2", "new_text": "a = 3"}),
                ToolCall(id="e3", name="edit_file", args={"path": "main.py", "old_text": "a = 3", "new_text": "a = 4"}),
                ToolCall(id="n1", name="edit_file", args={"path": "noop.py", "old_text": "True", "new_text": "False"}),
                ToolCall(id="n2", name="edit_file", args={"path": "noop.py", "old_text": "False", "new_text": "True"}),
            ],
        ),
        Response(
            model="v03-model",
            content="",
            finish_reason="tool_calls",
            tool_calls=[ToolCall(id="t1", name="bash", args={"command": "pytest -q"})],
        ),
        Response(model="v03-model", content="已完成修改，测试命令被拒绝未运行。", finish_reason="stop"),
    ]

    async def fake_stream(self, **kwargs):
        msg = turn_script.pop(0)
        yield StreamDoneEvent(msg.to_message())

    monkeypatch.setattr(LLM, "astream_events", fake_stream)

    with _make_client(proj, approval="ask") as c, ThreadPoolExecutor(1) as pool:
        _configure_model(c)
        job = pool.submit(c.post, "/api/chat/stream", json={"message": "修改并测试", "draft": True, "mode": "agent"})

        handled = 0
        while not job.done() and handled < 6:
            approvals = _wait_for_approval(c, job)
            if not approvals:
                break
            ap = approvals[0]
            allow = ap["tool_name"] != "bash"
            c.post(f"/api/approvals/{ap['approval_id']}", json={"approved": allow, "reason": "暂不运行测试"})
            handled += 1

        assert job.result(timeout=5).status_code == 200
        tasks = c.get("/api/tasks").json()
        assert len(tasks) == 1
        task = tasks[0]
        assert task["summary"]["written_files"] == 1
        assert task["summary"]["additions"] == 1
        assert task["summary"]["deletions"] == 1

        by_path = {f["path"]: f for f in task["files"]}
        assert by_path["main.py"]["status"] == "modified"
        assert by_path["main.py"]["write_count"] == 3
        assert by_path["noop.py"]["status"] == "unchanged"

        # 净差异应直接比较首次写入前和最后写入后的内容。
        diff = c.get(f"/api/tasks/{task['task_id']}/diff?path=main.py&offset=0&limit=50").json()
        diff_text = "\n".join(diff["lines"])
        assert "-a = 1" in diff_text and "+a = 4" in diff_text
        assert "a = 2" not in diff_text and "a = 3" not in diff_text

        assert len(task["verifications"]) == 1
        assert task["verifications"][0]["status"] == "rejected"

        kept = c.post(f"/api/tasks/{task['task_id']}/keep", json={"paths": ["main.py"]}).json()
        assert next(f for f in kept["files"] if f["path"] == "main.py")["status"] == "kept"


def test_c08_c09_safe_revert_crlf_conflict_restart_and_session_delete(
    workspace_pair: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证逐字节恢复、冲突处理、异常重启和会话删除后的文件状态。"""
    proj, _ = workspace_pair
    auth_path = proj / "src" / "auth.py"
    auth_path.parent.mkdir(parents=True)
    # 原件包含字节顺序标记、CRLF 换行及任务开始前的未提交改动。
    original_bytes = b"\xef\xbb\xbf# uncommitted user log\r\nTIMEOUT = 30\r\n"
    auth_path.write_bytes(original_bytes)

    turn_script: list[Response] = [
        Response(
            model="v03-model",
            content="",
            finish_reason="tool_calls",
            tool_calls=[
                ToolCall(id="w1", name="edit_file", args={"path": "src/auth.py", "old_text": "TIMEOUT = 30", "new_text": "TIMEOUT = 10"}),
                ToolCall(id="w2", name="write_file", args={"path": "tests/test_auth.py", "content": "def test_ok():\n    assert True\n"}),
            ],
        ),
        Response(model="v03-model", content="已更新 auth.py 并新增测试。", finish_reason="stop"),
    ]

    async def fake_stream(self, **kwargs):
        msg = turn_script.pop(0)
        yield StreamDoneEvent(msg.to_message())

    monkeypatch.setattr(LLM, "astream_events", fake_stream)

    with _make_client(proj, approval="auto") as c:
        _configure_model(c)
        res = c.post("/api/chat/stream", json={"message": "修复超时并加测试", "draft": True, "mode": "agent"})
        assert res.status_code == 200
        sid = c.get("/api/health").json()["session_id"]

        tasks = c.get("/api/tasks").json()
        task_id = tasks[0]["task_id"]
        assert (proj / "tests" / "test_auth.py").is_file()

        # 恢复后逐字节比较原件，避免遗漏编码或换行变化。
        pre1 = c.post(f"/api/tasks/{task_id}/revert/preflight", json={"paths": ["src/auth.py"]}).json()
        assert pre1["can_revert_count"] == 1
        rev1 = c.post(
            f"/api/tasks/{task_id}/revert",
            json={"paths": ["src/auth.py"], "expected_fingerprints": pre1["fingerprints"]},
        ).json()
        assert rev1["blocked"] is False
        assert auth_path.read_bytes() == original_bytes

        rev1_again = c.post(f"/api/tasks/{task_id}/revert", json={"paths": ["src/auth.py"]}).json()
        assert rev1_again["results"][0]["status"] == "already_reverted"
        assert auth_path.read_bytes() == original_bytes

        # 删除任务新建的文件须确认，并保留父目录。
        blocked_new = c.post(
            f"/api/tasks/{task_id}/revert",
            json={"paths": ["tests/test_auth.py"], "confirm_delete_new": False},
        ).json()
        assert blocked_new["blocked"] is True
        assert (proj / "tests" / "test_auth.py").is_file()

        rev_new = c.post(
            f"/api/tasks/{task_id}/revert",
            json={"paths": ["tests/test_auth.py"], "confirm_delete_new": True},
        ).json()
        assert rev_new["blocked"] is False
        assert not (proj / "tests" / "test_auth.py").exists()
        assert (proj / "tests").is_dir()

        # 任务修改两个文件后，用户又编辑了其中一个。
        (proj / "a.py").write_text("a = 1\n", encoding="utf-8")
        (proj / "b.py").write_text("b = 1\n", encoding="utf-8")
        turn_script.extend(
            [
                Response(
                    model="v03-model",
                    content="",
                    finish_reason="tool_calls",
                    tool_calls=[
                        ToolCall(id="c1", name="edit_file", args={"path": "a.py", "old_text": "a = 1", "new_text": "a = 2"}),
                        ToolCall(id="c2", name="edit_file", args={"path": "b.py", "old_text": "b = 1", "new_text": "b = 2"}),
                    ],
                ),
                Response(model="v03-model", content="完成。", finish_reason="stop"),
            ]
        )
        assert c.post("/api/chat/stream", json={"message": "改两个文件", "session_id": sid, "mode": "agent"}).status_code == 200
        task2_id = c.get("/api/tasks").json()[0]["task_id"]

        (proj / "a.py").write_text("a = 2 # user followup edit\n", encoding="utf-8")

        pre_conflict = c.post(f"/api/tasks/{task2_id}/revert/preflight").json()
        assert pre_conflict["has_conflicts"] is True
        assert pre_conflict["conflict_count"] == 1 and pre_conflict["can_revert_count"] == 1
        conflict_item = next(i for i in pre_conflict["items"] if i["path"] == "a.py")
        assert conflict_item["versions"]["before"]["text"].strip() == "a = 1"
        assert conflict_item["versions"]["after"]["text"].strip() == "a = 2"
        assert "user followup edit" in conflict_item["versions"]["current"]["text"]

        # 整批撤销遇到冲突时默认保留所有文件。
        blocked_batch = c.post(f"/api/tasks/{task2_id}/revert", json={"allow_partial": False}).json()
        assert blocked_batch["blocked"] is True
        assert (proj / "b.py").read_text(encoding="utf-8") == "b = 2\n"
        assert "user followup edit" in (proj / "a.py").read_text(encoding="utf-8")

        # 只撤销无冲突的文件，保留用户随后编辑的版本。
        partial = c.post(f"/api/tasks/{task2_id}/revert", json={"allow_partial": True}).json()
        assert partial["blocked"] is False
        assert (proj / "b.py").read_text(encoding="utf-8") == "b = 1\n"
        assert "user followup edit" in (proj / "a.py").read_text(encoding="utf-8")

        # 删除会话时保留工作区文件及检查点提示。
        del_res = c.delete(f"/api/sessions/{sid}").json()
        assert del_res["checkpoint_notice"]["related_tasks"] >= 2
        assert del_res["checkpoint_notice"]["retention_days"] == 7
        assert "user followup edit" in (proj / "a.py").read_text(encoding="utf-8")

    # 模拟异常退出。重启后应能识别中断的任务并安全撤销。
    crash_dir = proj / ".agent-lab" / "checkpoints" / "task-crashed"
    (crash_dir / "originals").mkdir(parents=True)
    (crash_dir / "finals").mkdir(parents=True)
    crashed_file = proj / "crashed.txt"
    before_b = b"before-crash\n"
    after_b = b"after-crash\n"
    crashed_file.write_bytes(after_b)
    (crash_dir / "originals" / "orig.bin").write_bytes(before_b)
    (crash_dir / "finals" / "fin.bin").write_bytes(after_b)
    import hashlib

    manifest = {
        "task_id": "task-crashed",
        "project_id": "p",
        "session_id": "s",
        "mode": "agent",
        "status": "running",
        "created_at": time.time(),
        "updated_at": time.time(),
        "files": {
            "crashed.txt": {
                "path": "crashed.txt",
                "existed_before": True,
                "before_sha256": hashlib.sha256(before_b).hexdigest(),
                "before_blob": "originals/orig.bin",
                "after_sha256": hashlib.sha256(after_b).hexdigest(),
                "after_blob": "finals/fin.bin",
                "write_count": 1,
                "status": "modified",
            }
        },
        "verifications": [],
        "untracked_notes": [],
    }
    (crash_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    restarted = CheckpointManager(proj)
    loaded = restarted.get_task("task-crashed")
    assert loaded is not None and loaded.status == "interrupted"
    reverted = restarted.execute_revert("task-crashed")
    assert reverted["blocked"] is False
    assert crashed_file.read_bytes() == before_b

    # 检查点容量不足时，必须在修改目标文件前失败。
    tight = CheckpointManager(proj, max_bytes=10)
    t_quota = tight.create_task(session_id="s-quota")
    (proj / "protected.txt").write_text("important local data longer than ten bytes\n", encoding="utf-8")
    with pytest.raises(CheckpointStorageError):
        tight.prepare_managed_write(t_quota.task_id, "protected.txt")
    assert (proj / "protected.txt").read_text(encoding="utf-8") == "important local data longer than ten bytes\n"


@pytest.mark.parametrize("operation", ["create", "overwrite", "edit", "manifest"])
def test_checkpoint_quota_blocks_target_write(tmp_path: Path, operation: str) -> None:
    from agent_lab.tools.filesystem import make_edit_file_tool, make_write_file_tool
    from agent_lab.web.checkpoints import ACTIVE_TASK_CONTEXT, ActiveTaskContext, CheckpointQuotaExceededError

    manager = CheckpointManager(tmp_path, max_bytes=4096)
    task = manager.create_task(session_id="quota")
    target = tmp_path / "demo.txt"
    original = b"old"
    if operation != "create":
        target.write_bytes(original)
    token = ACTIVE_TASK_CONTEXT.set(ActiveTaskContext(manager, task.task_id, "agent"))
    try:
        with pytest.raises(CheckpointQuotaExceededError):
            if operation == "edit":
                make_edit_file_tool(tmp_path).func(target.name, "old", "x" * 4096)
            else:
                # 原件和最终快照都能容纳，但剩余容量不足以保存清单。
                size = 4090 if operation == "manifest" else 4097
                make_write_file_tool(tmp_path).func(target.name, "x" * size)
        assert not task.files
        assert manager.storage_bytes() == 0
        if operation == "create":
            assert not target.exists()
        else:
            assert target.read_bytes() == original
    finally:
        ACTIVE_TASK_CONTEXT.reset(token)


def test_failed_replace_preserves_previous_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from agent_lab.web import checkpoints

    manager = CheckpointManager(tmp_path)
    task = manager.create_task(session_id="retry")
    target = tmp_path / "demo.txt"
    target.write_bytes(b"original")

    def write(data: bytes) -> None:
        manager.write_managed_bytes(task.task_id, target.name, data, expected_sha256=None, has_expected_sha256=False)

    write(b"first")
    previous = task.files[target.name].to_dict()
    atomic_write = checkpoints.atomic_write_bytes

    def fail_target(path: Path, data: bytes) -> None:
        if path == target:
            raise PermissionError("target locked")
        atomic_write(path, data)

    with monkeypatch.context() as patch:
        patch.setattr(checkpoints, "atomic_write_bytes", fail_target)
        with pytest.raises(PermissionError):
            write(b"second")
    assert target.read_bytes() == b"first"
    assert task.files[target.name].to_dict() == previous
    manager.finish_task(task.task_id, "completed")
    restarted = CheckpointManager(tmp_path)
    assert restarted.get_task(task.task_id).files[target.name].to_dict() == previous
    assert not restarted.execute_revert(task.task_id)["blocked"]
    assert target.read_bytes() == b"original"
