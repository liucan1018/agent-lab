"""离线验证任务干预、用量统计、事件回放和会话分支。"""

from __future__ import annotations

import asyncio
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest
from fastapi.testclient import TestClient

from agent_lab.app import CodingAssistantConfig
from agent_lab.web.server import create_app
from agent_lab.web.telemetry import PricingConfig, UsageTracker
from llm.client import LLM
from llm.events import StreamDoneEvent
from llm.models import Response, ToolCall

SECRET = "sk-v04-marker-secret-998877"
FORM = dict(provider="deepseek", model="v04-model", name="V04", api_key=SECRET, source="memory")


def _parse_sse(raw: str) -> list[dict]:
    events: list[dict] = []
    for frame in raw.split("\n\n"):
        for line in frame.splitlines():
            if line.startswith("data:"):
                try:
                    events.append(json.loads(line[5:].strip()))
                except ValueError:
                    pass
    return events


@pytest.fixture
def project_pair(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    for prefix in ("OPENAI", "DEEPSEEK"):
        for var in ("API_KEY", "BASE_URL", "MODEL"):
            monkeypatch.delenv(prefix + "_" + var, raising=False)
    proj_a = tmp_path / "alpha" / "repo"
    proj_b = tmp_path / "beta" / "repo"
    proj_a.mkdir(parents=True)
    proj_b.mkdir(parents=True)
    return proj_a, proj_b


def _make_client(proj_a: Path, proj_b: Path | None = None, **cfg_kwargs) -> TestClient:
    roots = [proj_b] if proj_b is not None else []
    app = create_app(
        config=CodingAssistantConfig(workspace=proj_a, approval=cfg_kwargs.pop("approval", "ask"), **cfg_kwargs),
        allowed_roots=roots,
        data_dir=proj_a.parents[1] / "web-data",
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


def test_usage_tracker_cache_rate_missing_and_pricing() -> None:
    """验证缓存命中率、缺失用量与费用估算的条件。"""
    tracker = UsageTracker()
    tracker.record_main(
        {"prompt_tokens": 1000, "completion_tokens": 200, "total_tokens": 1200, "cache_read_tokens": 700},
        duration_ms=350,
    )
    data = tracker.to_dict()
    assert data["main"]["input_tokens"] == 1000
    assert data["main"]["output_tokens"] == 200
    assert data["main"]["total_tokens"] == 1200
    assert data["main"]["cache_read_tokens"] == 700
    assert data["main"]["cache_hit_rate"] == pytest.approx(0.7, abs=1e-4)
    assert data["main"]["usage_status"] == "complete"
    assert data["cost_estimate"] is None

    tracker.record_main(None, duration_ms=100)
    partial = tracker.to_dict()
    assert partial["main"]["usage_status"] == "partial"
    assert partial["main"]["missing_usage_calls"] == 1

    # 所有调用都缺少用量时，统计值应保持为空。
    missing_only = UsageTracker()
    missing_only.record_main(None, duration_ms=80)
    mdata = missing_only.to_dict()
    assert mdata["main"]["usage_status"] == "missing"
    assert mdata["main"]["input_tokens"] is None
    assert mdata["main"]["output_tokens"] is None
    assert mdata["main"]["cache_hit_rate"] is None

    unknown_denom = UsageTracker()
    unknown_denom.record_main({"cache_read_tokens": 300, "completion_tokens": 50})
    assert unknown_denom.to_dict()["main"]["cache_hit_rate"] is None

    priced = UsageTracker(
        pricing=PricingConfig(
            currency="USD",
            effective_at="2026-12-01",
            input_per_million=2.0,
            output_per_million=8.0,
            cache_read_per_million=0.5,
            source="unit-test",
        )
    )
    priced.record_main({"prompt_tokens": 1000, "completion_tokens": 200, "cache_read_tokens": 700})
    est = priced.to_dict()["cost_estimate"]
    assert est is not None
    assert est["currency"] == "USD"
    assert est["effective_at"] == "2026-12-01"
    assert est["actual_billing"] is None
    assert est["estimated_amount"] == pytest.approx(0.00255, abs=1e-6)


def test_c10_steer_replay_queue_cancel_pause_and_usage(
    project_pair: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证审批期间的补充要求、后续任务、断线恢复和手动压缩。"""
    proj_a, _ = project_pair
    target = proj_a / "auth.py"
    target.write_text("TIMEOUT = 30\n", encoding="utf-8")

    turn_script: list[Response] = []
    seen_model_calls: list[list[str]] = []
    compaction_script: list[Response | Exception] = []

    async def fake_stream(self, **kwargs):
        msgs = kwargs.get("messages") or []
        seen_model_calls.append([m.text_content for m in msgs if m.role == "user"])
        resp = turn_script.pop(0)
        yield StreamDoneEvent(resp.to_message())

    async def fake_achat(self, **kwargs):
        item = compaction_script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(LLM, "astream_events", fake_stream)
    monkeypatch.setattr(LLM, "achat", fake_achat)

    with _make_client(proj_a, approval="ask") as c, ThreadPoolExecutor(2) as pool:
        _configure_model(c)

        # 在审批处暂停，留出提交补充要求和调整队列的时间。
        turn_script.extend(
            [
                Response(
                    model="v04-model",
                    content="",
                    finish_reason="tool_calls",
                    tool_calls=[
                        ToolCall(
                            id="c10-e1",
                            name="edit_file",
                            args={"path": "auth.py", "old_text": "TIMEOUT = 30", "new_text": "TIMEOUT = 15"},
                        )
                    ],
                    usage={"prompt_tokens": 1000, "completion_tokens": 200, "total_tokens": 1200, "cache_read_tokens": 700},
                ),
                # 第二轮故意省略用量，使汇总状态为部分缺失。
                Response(model="v04-model", content="已按要求保留原接口并调整超时。", finish_reason="stop", usage=None),
            ]
        )

        job = pool.submit(
            c.post,
            "/api/chat/stream",
            json={"message": "调整登录超时", "draft": True, "mode": "agent"},
        )
        approvals = _wait_for_approval(c, job)
        assert len(approvals) == 1
        sid = approvals[0]["session_id"]
        task1_id = approvals[0]["task_id"]

        tele_mid = c.get(f"/api/sessions/{sid}/telemetry").json()
        assert tele_mid["running"] is True
        assert tele_mid["progress"]["status"] == "waiting_approval"
        assert tele_mid["progress"]["plan_steps_total"] is None
        assert "auth.py" in tele_mid["progress"]["touched_files"]

        # 模拟重复提交，确认同一请求只送达一次。
        s1 = c.post(
            f"/api/sessions/{sid}/steer",
            json={"message": "保留原接口", "client_request_id": "steer-req-1"},
        ).json()
        s1_dup = c.post(
            f"/api/sessions/{sid}/steer",
            json={"message": "保留原接口", "client_request_id": "steer-req-1"},
        ).json()
        assert s1["steer_id"] == s1_dup["steer_id"]
        assert s1["status"] == "queued"

        # 调整顺序并取消中间项，预期仅执行 C 和 A。
        q_a = c.post(f"/api/sessions/{sid}/queue", json={"message": "队列任务A", "mode": "ask"}).json()["enqueued"]
        q_b = c.post(f"/api/sessions/{sid}/queue", json={"message": "队列任务B_取消", "mode": "ask"}).json()["enqueued"]
        q_c = c.post(f"/api/sessions/{sid}/queue", json={"message": "队列任务C_优先", "mode": "ask"}).json()["enqueued"]

        reordered = c.patch(
            f"/api/sessions/{sid}/queue/reorder",
            json={"queue_ids": [q_c["queue_id"], q_b["queue_id"], q_a["queue_id"]]},
        ).json()
        assert [i["queue_id"] for i in reordered["items"]] == [q_c["queue_id"], q_b["queue_id"], q_a["queue_id"]]

        after_cancel = c.delete(f"/api/sessions/{sid}/queue/{q_b['queue_id']}").json()
        assert [i["queue_id"] for i in after_cancel["items"]] == [q_c["queue_id"], q_a["queue_id"]]

        turn_script.extend(
            [
                Response(
                    model="v04-model",
                    content="完成队列任务 C",
                    finish_reason="stop",
                    usage={"prompt_tokens": 300, "completion_tokens": 50, "total_tokens": 350},
                ),
                Response(
                    model="v04-model",
                    content="完成队列任务 A",
                    finish_reason="stop",
                    usage={"prompt_tokens": 320, "completion_tokens": 60, "total_tokens": 380},
                ),
            ]
        )

        # 批准后，补充要求应在下一轮模型请求中出现且只出现一次。
        assert c.post(f"/api/approvals/{approvals[0]['approval_id']}", json={"approved": True}).status_code == 200
        res1 = job.result(timeout=5)
        assert res1.status_code == 200
        events1 = _parse_sse(res1.text)
        seqs1 = [ev["seq"] for ev in events1 if isinstance(ev.get("seq"), int)]
        assert seqs1 == sorted(set(seqs1))

        for _ in range(150):
            t_now = c.get(f"/api/sessions/{sid}/telemetry").json()
            if not t_now["running"] and not t_now["queue"]["items"]:
                break
            time.sleep(0.02)

        assert seen_model_calls[1].count("保留原接口") == 1
        all_user_texts = [t for call in seen_model_calls for t in call]
        assert "队列任务C_优先" in all_user_texts
        assert "队列任务A" in all_user_texts
        assert "队列任务B_取消" not in all_user_texts
        idx_c = next(i for i, call in enumerate(seen_model_calls) if "队列任务C_优先" in call)
        idx_a = next(i for i, call in enumerate(seen_model_calls) if "队列任务A" in call)
        assert idx_c < idx_a

        all_tasks = c.get(f"/api/tasks?session_id={sid}&include_all=true").json()
        assert len(all_tasks) >= 3
        task1_record = next(t for t in all_tasks if t["task_id"] == task1_id)
        assert task1_record["usage"]["main"]["input_tokens"] == 1000
        assert task1_record["usage"]["main"]["cache_hit_rate"] == pytest.approx(0.7, abs=1e-4)
        assert task1_record["usage"]["main"]["usage_status"] == "partial"
        assert task1_record["usage"]["main"]["missing_usage_calls"] == 1

        # 旧任务的游标不能沿用到新任务，服务端应要求重新同步。
        calls_before_resync = len(seen_model_calls)
        resync_resp = c.get(f"/api/sessions/{sid}/events?after_seq=1&task_id={task1_id}")
        assert resync_resp.status_code == 200
        resync_events = _parse_sse(resync_resp.text)
        assert len(resync_events) == 1
        assert resync_events[0]["type"] == "resync_required"
        assert resync_events[0]["data"]["reason"] == "task_changed"
        assert len(seen_model_calls) == calls_before_resync

        # 当前任务可以从上次收到的序号之后继续回放。
        latest_tele = c.get(f"/api/sessions/{sid}/telemetry").json()
        latest_tid = latest_tele["active_task_id"]
        latest_seq = latest_tele["event_seq"]
        replay_resp = c.get(f"/api/sessions/{sid}/events?after_seq={max(0, latest_seq - 2)}&task_id={latest_tid}")
        replay_events = _parse_sse(replay_resp.text)
        assert all(ev["seq"] > max(0, latest_seq - 2) for ev in replay_events)
        assert len({ev["seq"] for ev in replay_events}) == len(replay_events)

        # 任务在补充要求送达前中止，未送达的内容不得进入后续任务。
        turn_script.append(
            Response(
                model="v04-model",
                content="",
                finish_reason="tool_calls",
                tool_calls=[
                    ToolCall(
                        id="c10-abort-w1",
                        name="write_file",
                        args={"path": "temp_cancel.py", "content": "x = 1\n"},
                    )
                ],
            )
        )
        job_abort = pool.submit(
            c.post,
            "/api/chat/stream",
            json={"message": "写一个临时文件", "session_id": sid, "mode": "agent"},
        )
        approvals2 = _wait_for_approval(c, job_abort)
        assert len(approvals2) == 1

        undeliv = c.post(f"/api/sessions/{sid}/steer", json={"message": "先别写 temp_cancel"}).json()
        assert undeliv["status"] == "queued"
        q_paused = c.post(f"/api/sessions/{sid}/queue", json={"message": "后续等待确认的任务", "mode": "ask"}).json()
        assert len(q_paused["items"]) == 1

        abort_res = c.post(f"/api/chat/abort?session_id={sid}").json()
        assert abort_res["stopping"] is True
        job_abort.result(timeout=5)

        tele_after_abort = c.get(f"/api/sessions/{sid}/telemetry").json()
        assert tele_after_abort["progress"]["status"] == "aborted"
        assert any(
            s["steer_id"] == undeliv["steer_id"] and s["status"] == "undelivered"
            for s in tele_after_abort["steers"]
        )
        # 前项中止后队列应暂停，等待用户恢复。
        assert tele_after_abort["queue"]["paused"] is True
        assert len(tele_after_abort["queue"]["items"]) == 1
        assert "后续等待确认的任务" not in [t for call in seen_model_calls for t in call]

        cleared_q = c.post(f"/api/sessions/{sid}/queue/clear").json()
        assert cleared_q["paused"] is False and cleared_q["items"] == []

        # 手动压缩失败时保留旧缓存，成功时更新上下文和摘要用量。
        compaction_script.append(Response(model="v04-model", content="", finish_reason="stop"))
        fail_compact = c.post(f"/api/chat/compact?session_id={sid}", json={"instructions": "总结"}).json()
        assert fail_compact["compacted"] is False
        assert fail_compact["status"] == "not_compacted"
        assert fail_compact["reason"]

        compaction_script.append(
            Response(
                model="v04-model",
                content="<summary>已调整 auth.py 超时并保留原接口。</summary>",
                finish_reason="stop",
                usage={"prompt_tokens": 400, "completion_tokens": 80, "total_tokens": 480},
            )
        )
        ok_compact = c.post(f"/api/chat/compact?session_id={sid}", json={"instructions": "保留接口决策"}).json()
        assert ok_compact["compacted"] is True
        assert ok_compact["context"]["has_cache"] is True
        assert ok_compact["context"]["last_compaction"]["tokens_before"] is not None
        assert ok_compact["context"]["last_compaction"]["tokens_after"] is not None

        tele_final = c.get(f"/api/sessions/{sid}/telemetry").json()
        assert tele_final["session_usage"]["compaction_count"] >= 1
        assert tele_final["session_usage"]["summary"]["input_tokens"] == 400
        assert tele_final["session_usage"]["summary"]["output_tokens"] == 80


def test_c11_session_org_search_export_fork_and_rewind(
    project_pair: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证脱敏标题、会话检索与导出、分支独立性和回退下限。"""
    proj_a, proj_b = project_pair
    src_a = proj_a / "service.py"
    src_a.write_text("VALUE = 1\n", encoding="utf-8")
    (proj_b / "other.py").write_text("OTHER = 2\n", encoding="utf-8")

    turn_script: list[Response] = []
    compaction_script: list[Response] = []

    async def fake_stream(self, **kwargs):
        resp = turn_script.pop(0)
        yield StreamDoneEvent(resp.to_message())

    async def fake_achat(self, **kwargs):
        return compaction_script.pop(0)

    monkeypatch.setattr(LLM, "astream_events", fake_stream)
    monkeypatch.setattr(LLM, "achat", fake_achat)

    with _make_client(proj_a, proj_b, approval="auto") as c:
        _configure_model(c)

        # 在另一个项目中写入独有关键词，以检验搜索范围。
        info_b = c.post("/api/projects/inspect", json={"path": str(proj_b)}).json()
        open_b = c.post("/api/projects/open", json={"path": str(proj_b), "expected_id": info_b["id"]})
        assert open_b.status_code == 200
        pid_b = info_b["id"]

        turn_script.append(Response(model="v04-model", content="项目 B 独有关键字 BETA_ONLY_TOKEN", finish_reason="stop"))
        r_b = c.post(
            "/api/chat/stream",
            headers={"X-Project-Id": pid_b},
            json={"message": "检查项目 B 独有配置", "draft": True, "mode": "ask"},
        )
        assert r_b.status_code == 200

        # 首条消息同时包含凭据和附件正文，两者都不能进入自动标题。
        turn_script.extend(
            [
                Response(
                    model="v04-model",
                    content="",
                    reasoning_content="内部推理链 SECRET_REASONING_TEXT",
                    finish_reason="tool_calls",
                    tool_calls=[ToolCall(id="r1", name="read_file", args={"path": "service.py"})],
                ),
                Response(
                    model="v04-model",
                    content="已读取 service.py，当前 VALUE = 1。关键词 ALPHA_MATCH_KEY。",
                    reasoning_content="总结推理链",
                    finish_reason="stop",
                ),
            ]
        )
        first_msg = (
            f"排查登录异常使用密钥 {SECRET} 请分析\n\n"
            "附件 secret_dump.txt\nATTACHMENT_BODY_MUST_NOT_APPEAR"
        )
        r_a1 = c.post("/api/chat/stream", json={"message": first_msg, "draft": True, "mode": "ask"})
        assert r_a1.status_code == 200

        sessions_a = c.get("/api/sessions").json()
        assert len(sessions_a) == 1
        sid_a = sessions_a[0]["id"]
        auto_title = sessions_a[0]["name"] or ""
        assert SECRET not in auto_title
        assert "ATTACHMENT_BODY_MUST_NOT_APPEAR" not in auto_title
        assert "[已脱敏]" in auto_title
        assert sessions_a[0]["manual_title"] is False

        updated = c.patch(f"/api/sessions/{sid_a}", json={"name": "登录超时排查", "pinned": True}).json()
        assert updated["name"] == "登录超时排查"
        assert updated["pinned"] is True
        assert updated["manual_title"] is True

        # 默认导出应排除推理、原始工具结果和附件正文，并遮蔽凭据。
        exp_default = c.post(f"/api/sessions/{sid_a}/export", json={}).json()
        md_default = exp_default["markdown"]
        assert "SECRET_REASONING_TEXT" not in md_default
        assert "ATTACHMENT_BODY_MUST_NOT_APPEAR" not in md_default
        assert "VALUE = 1\n" not in md_default
        assert SECRET not in md_default
        assert exp_default["excluded_counts"]["reasoning"] >= 1
        assert exp_default["excluded_counts"]["tool_outputs"] >= 1
        assert exp_default["excluded_counts"]["attachments"] >= 1

        exp_full = c.post(
            f"/api/sessions/{sid_a}/export",
            json={"include_reasoning": True, "include_tool_outputs": True, "include_attachments": True},
        ).json()
        assert "SECRET_REASONING_TEXT" in exp_full["markdown"]
        assert "ATTACHMENT_BODY_MUST_NOT_APPEAR" in exp_full["markdown"]
        assert "VALUE = 1" in exp_full["markdown"]
        assert SECRET not in exp_full["markdown"]  # 即使打开可选内容，凭据也必须脱敏。

        hist1 = c.get(f"/api/sessions/{sid_a}/messages").json()
        assert len(hist1["messages"]) >= 3
        assistant_tool_msg = next(m for m in hist1["messages"] if m["tool_calls"])
        final_msg = hist1["messages"][-1]
        assert assistant_tool_msg["can_branch"] is True
        # 助手消息之后尚缺工具结果，不能在此处分叉。
        assert assistant_tool_msg["entry_id"] != assistant_tool_msg["branch_entry_id"]
        bad_fork = c.post(
            f"/api/sessions/{sid_a}/fork",
            json={"entry_id": assistant_tool_msg["entry_id"]},
        )
        assert bad_fork.status_code == 409

        # 在最后一条配对结果之后分叉，原会话和工作区文件应保持不变。
        good_fork = c.post(
            f"/api/sessions/{sid_a}/fork",
            json={"entry_id": final_msg["branch_entry_id"], "name": "实验分支"},
        )
        assert good_fork.status_code == 200
        fork_sid = good_fork.json()["session"]["id"]
        assert fork_sid != sid_a
        assert src_a.read_text(encoding="utf-8") == "VALUE = 1\n"

        # 先创建压缩下限，再追加两轮消息以提供可回退的节点。
        turn_script.append(Response(model="v04-model", content="第二轮回复", finish_reason="stop"))
        assert c.post("/api/chat/stream", json={"message": "继续分析第二轮", "session_id": sid_a, "mode": "ask"}).status_code == 200
        early_entry_id = c.get(f"/api/sessions/{sid_a}/messages").json()["messages"][0]["branch_entry_id"]

        compaction_script.append(Response(model="v04-model", content="<summary>前两轮摘要</summary>", finish_reason="stop"))
        comp_res = c.post(f"/api/chat/compact?session_id={sid_a}", json={}).json()
        assert comp_res["compacted"] is True
        floor_id = comp_res["context"]["compaction_floor"]
        assert floor_id is not None

        turn_script.extend(
            [
                Response(model="v04-model", content="压缩后第1轮回复", finish_reason="stop"),
                Response(model="v04-model", content="压缩后第2轮回复", finish_reason="stop"),
            ]
        )
        assert c.post("/api/chat/stream", json={"message": "压缩后提问1", "session_id": sid_a, "mode": "ask"}).status_code == 200
        after_floor_entry = c.get(f"/api/sessions/{sid_a}/messages").json()["messages"][-1]["branch_entry_id"]
        assert c.post("/api/chat/stream", json={"message": "压缩后提问2", "session_id": sid_a, "mode": "ask"}).status_code == 200

        # 预览和实际回退都应拒绝跨越压缩下限。
        prev_bad = c.post(f"/api/sessions/{sid_a}/rewind/preview", json={"entry_id": early_entry_id}).json()
        assert prev_bad["allowed"] is False
        assert "磁盘" in prev_bad["disk_notice"]
        assert c.post(f"/api/sessions/{sid_a}/rewind", json={"entry_id": early_entry_id}).status_code == 409

        # 合法回退应保留旧分支和工作区文件。
        prev_ok = c.post(f"/api/sessions/{sid_a}/rewind/preview", json={"entry_id": after_floor_entry}).json()
        assert prev_ok["allowed"] is True
        assert prev_ok["entries_hidden_count"] >= 2
        rewound = c.post(f"/api/sessions/{sid_a}/rewind", json={"entry_id": after_floor_entry})
        assert rewound.status_code == 200
        rewound_data = rewound.json()
        assert rewound_data["messages"][-1]["content"] == "压缩后第1轮回复"
        assert len(rewound_data["branches"]) >= 2
        assert src_a.read_text(encoding="utf-8") == "VALUE = 1\n"

        # 归档后只能在当前项目的归档范围内找到该分支。
        c.patch(f"/api/sessions/{fork_sid}", json={"archived": True})
        s_active = c.get("/api/sessions/search?q=ALPHA_MATCH_KEY&scope=active").json()
        assert any(h["session_id"] == sid_a and h["entry_id"] for h in s_active["hits"])
        assert not any(h["session_id"] == fork_sid for h in s_active["hits"])

        s_archived = c.get("/api/sessions/search?q=ALPHA_MATCH_KEY&scope=archived").json()
        assert len(s_archived["hits"]) == 1
        assert s_archived["hits"][0]["session_id"] == fork_sid
        assert s_archived["hits"][0]["archived"] is True

        s_cross = c.get("/api/sessions/search?q=BETA_ONLY_TOKEN&scope=all").json()
        assert s_cross["hits"] == []


def test_v04_plan_progress_queue_resume_resync_and_subagent_usage(
    project_pair: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证计划进度、队列恢复、游标重置、子代理用量和手动标题保护。"""
    proj_a, _ = project_pair
    (proj_a / "demo.py").write_text("X = 1\n", encoding="utf-8")

    turn_script: list[Response] = []

    async def fake_stream(self, **kwargs):
        resp = turn_script.pop(0)
        yield StreamDoneEvent(resp.to_message())

    monkeypatch.setattr(LLM, "astream_events", fake_stream)

    with _make_client(proj_a, approval="ask") as c, ThreadPoolExecutor(2) as pool:
        _configure_model(c)

        # 计划确认后，执行进度应包含已确认的步骤总数。
        turn_script.append(
            Response(
                model="v04-model",
                content="# 目标\n更新 demo\n# 涉及文件\n- `demo.py`\n# 步骤\n1. 读取 demo.py\n2. 修改 X 为 2",
                finish_reason="stop",
                usage={"prompt_tokens": 200, "completion_tokens": 50, "total_tokens": 250},
            )
        )
        r_plan = c.post("/api/chat/stream", json={"message": "先出两步计划", "draft": True, "mode": "plan"})
        assert r_plan.status_code == 200
        sid = c.get("/api/sessions/current/messages").json()["session_id"]
        plan = c.get(f"/api/plans?session_id={sid}").json()[0]
        assert len(plan["steps"]) == 2

        turn_script.extend(
            [
                Response(
                    model="v04-model",
                    content="",
                    finish_reason="tool_calls",
                    tool_calls=[
                        ToolCall(
                            id="plan-e1",
                            name="edit_file",
                            args={"path": "demo.py", "old_text": "X = 1", "new_text": "X = 2"},
                        )
                    ],
                ),
                Response(model="v04-model", content="计划执行完成", finish_reason="stop"),
            ]
        )
        job = pool.submit(
            c.post,
            "/api/chat/stream",
            json={
                "message": "按计划执行",
                "session_id": sid,
                "mode": "agent",
                "plan_id": plan["plan_id"],
                "plan_version": plan["version"],
            },
        )
        approvals = _wait_for_approval(c, job)
        assert len(approvals) == 1
        tele = c.get(f"/api/sessions/{sid}/telemetry").json()
        assert tele["progress"]["plan_steps_total"] == 2
        assert len(tele["progress"]["plan_steps"]) == 2

        # 中止后追加的任务应等待队列恢复。
        c.post(f"/api/sessions/{sid}/queue", json={"message": "恢复后执行的排队任务", "mode": "ask"})
        c.post(f"/api/chat/abort?session_id={sid}")
        job.result(timeout=5)
        assert c.get(f"/api/sessions/{sid}/queue").json()["paused"] is True

        turn_script.clear()
        turn_script.append(
            Response(
                model="v04-model",
                content="排队任务已恢复并完成",
                finish_reason="stop",
                usage={"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150},
            )
        )
        resumed = c.post(f"/api/sessions/{sid}/queue/resume")
        assert resumed.status_code == 200
        for _ in range(120):
            t = c.get(f"/api/sessions/{sid}/telemetry").json()
            if not t["running"] and not t["queue"]["items"]:
                break
            time.sleep(0.02)
        hist = c.get(f"/api/sessions/{sid}/messages").json()
        assert any("排队任务已恢复并完成" in m["content"] for m in hist["messages"])

        # 客户端游标超过服务端最新序号时，需要重新同步。
        resync = c.get(f"/api/sessions/{sid}/events?after_seq=999999")
        evs = _parse_sse(resync.text)
        assert len(evs) == 1 and evs[0]["type"] == "resync_required"
        assert evs[0]["data"]["reason"] == "seq_reset"

        # 子代理用量应单独汇总。
        from core.session import Session

        sub_dir = proj_a / ".agent-lab" / "sessions" / "subagents"
        sub_dir.mkdir(parents=True, exist_ok=True)
        sub_sess = Session(
            path=sub_dir / "agent-explorer-sub1.jsonl",
            workspace=proj_a,
            metadata={"parent_session_id": sid, "agent_type": "explorer"},
        )
        sub_sess.add_message(
            "assistant",
            "子代理调研完成",
            usage={"prompt_tokens": 500, "completion_tokens": 100, "total_tokens": 600, "cache_read_tokens": 250},
        )
        tele_sub = c.get(f"/api/sessions/{sid}/telemetry").json()
        assert tele_sub["session_usage"]["subagent"]["input_tokens"] == 500
        assert tele_sub["session_usage"]["subagent"]["output_tokens"] == 100
        assert tele_sub["session_usage"]["subagent"]["cache_hit_rate"] == pytest.approx(0.5, abs=1e-4)



def test_clear_steering_preserves_followups() -> None:
    from core.message_queue import MessageQueue

    queue = MessageQueue()
    queue.add_steering("old")
    queue.add_followup("keep")
    queue.add_steering("old too")
    queue.clear_steering()
    assert not queue.has_steering()
    assert [m.content for m in queue.get_followup_messages()] == ["keep"]


def test_undelivered_steer_does_not_reach_next_task(project_pair, monkeypatch) -> None:
    ready, resume = Event(), Event()
    calls = []

    async def fake_stream(self, **kwargs):
        calls.append([m.text_content for m in kwargs["messages"] if m.role == "user"])
        if len(calls) == 1:
            ready.set()
            await asyncio.to_thread(resume.wait, 5)
        yield StreamDoneEvent(Response(model="v04-model", content="ok", finish_reason="stop").to_message())

    monkeypatch.setattr(LLM, "astream_events", fake_stream)
    with _make_client(project_pair[0], max_turns=2) as c, ThreadPoolExecutor(1) as pool:
        _configure_model(c)
        url = "/api/chat/stream"
        job = pool.submit(c.post, url, json={"message": "first", "draft": True, "mode": "agent"})
        try:
            assert ready.wait(5)
            sid = c.get("/api/sessions/current/messages").json()["session_id"]
            for msg in ("extra1", "extra2"):
                assert c.post(f"/api/sessions/{sid}/steer", json={"message": msg}).status_code == 200
        finally:
            resume.set()
        assert job.result(timeout=5).status_code == 200
        steers = c.get(f"/api/sessions/{sid}/telemetry").json()["steers"]
        assert [s["status"] for s in steers] == ["delivered", "undelivered"]
        assert c.post(url, json={"message": "second", "session_id": sid, "mode": "agent"}).status_code == 200
        assert calls == [["first"], ["first", "extra1"], ["first", "extra1", "second"]]


def test_confirmed_plan_is_scoped_to_one_task(project_pair, monkeypatch) -> None:
    prompts = []

    async def fake_stream(self, **kwargs):
        prompts.append("".join(m.text_content for m in kwargs["messages"] if m.role == "system"))
        yield StreamDoneEvent(Response(model="v04-model", content="1. check demo.txt", finish_reason="stop").to_message())

    monkeypatch.setattr(LLM, "astream_events", fake_stream)
    with _make_client(project_pair[0]) as c:
        _configure_model(c)
        url = "/api/chat/stream"
        assert c.post(url, json={"message": "plan", "draft": True, "mode": "plan"}).status_code == 200
        sid = c.get("/api/sessions/current/messages").json()["session_id"]
        plan = c.get(f"/api/plans?session_id={sid}").json()[0]
        args = {"session_id": sid, "mode": "agent"}
        execution = dict(args, message="execute", plan_id=plan["plan_id"], plan_version=plan["version"])
        assert c.post(url, json=execution).status_code == 200
        assert c.post(url, json=dict(args, message="different task")).status_code == 200
        assert ["Executing Confirmed Plan" in prompt for prompt in prompts] == [False, True, False]
