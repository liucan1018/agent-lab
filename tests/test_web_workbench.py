"""v0.2 C01–C04. Exercise the HTTP boundary without external services."""

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from agent_lab.app import CodingAssistantConfig
from agent_lab.web import vault
from agent_lab.web.server import create_app
from core.session import SessionStore
from llm.client import LLM
from llm.events import StreamDoneEvent, StreamErrorEvent
from llm.models import Message, Response, ToolCall

SECRET = "marker-credentials-for-tests"
FORM = dict(provider="deepseek", model="alpha", name="A", api_key=SECRET, source="memory")


@pytest.fixture
def projects(tmp_path, monkeypatch):
    for prefix in ("OPENAI", "DEEPSEEK"):
        for var in ("API_KEY", "BASE_URL", "MODEL"):
            monkeypatch.delenv(prefix + "_" + var, raising=False)
    a, b = [tmp_path / parent / "repo" for parent in ("first", "second")]
    a.mkdir(parents=True)
    b.mkdir(parents=True)
    return a, b


def make_app(a, b, **kwargs):
    return create_app(
        config=CodingAssistantConfig(workspace=a, approval="ask", **kwargs),
        allowed_roots=[b.parent],
        data_dir=a.parent / "settings",
    )


def open_project(client, path, **kwargs):
    info = client.post("/api/projects/inspect", json={"path": str(path)})
    assert info.status_code == 200, info.text
    return client.post("/api/projects/open", json=dict(path=str(path), expected_id=info.json()["id"], **kwargs))


def profile(c, **updates):
    response = c.post("/api/models", json={**FORM, **updates})
    assert response.status_code == 200, response.text
    assert SECRET not in response.text
    return next(p for p in response.json()["profiles"] if p["id"] == response.json()["selected"])


def url(p, suffix=""):
    return f"/api/models/{p['id']}{suffix}?version={p['version']}"


def test_unconfigured_probe_and_redaction(projects, monkeypatch, caplog):
    a, b = projects
    sent = []
    results = [401, 408, 429, 200]

    async def fake_post(self, url, **kwargs):
        sent.append((url, kwargs["json"]))
        status = results.pop(0)
        if status == 408:
            raise httpx.ReadTimeout(SECRET)
        return httpx.Response(
            status, request=httpx.Request("POST", url), json={"choices": [{"message": {"content": SECRET}}]}
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)
    with TestClient(make_app(a, b)) as c:
        schema = c.get("/openapi.json").json()
        assert schema["info"]["version"] == "0.2.0"
        assert "/api/models" in schema["paths"] and "/api/projects/open" in schema["paths"]
        assert not c.get("/api/health").json()["model_configured"]
        assert c.post("/api/chat/stream", json={"message": "no"}).status_code == 409
        assert c.post("/api/chat/compact").status_code == 409
        assert not c.get("/api/sessions").json()
        assert SECRET not in c.post("/api/models", json={**FORM, "bad": SECRET}).text
        p = profile(c)
        assert sent == []
        for expected in ("鉴权失败", "连接超时", "请求受限", "测试成功"):
            resp = c.post(url(p, "/test"))
            assert SECRET not in resp.text
            assert expected in resp.json()["profiles"][0]["result"]["message"]
            assert c.get("/api/health").json()["status"] == "ok"
        assert (
            sent
            == [
                (
                    "https://api.deepseek.com/chat/completions",
                    {
                        "model": "alpha",
                        "messages": [{"role": "user", "content": "Hi"}],
                        "max_tokens": 1,
                    },
                )
            ]
            * 4
        )
        new = profile(c, id=p["id"], version=p["version"], model="new", api_key=None)
        assert not new["result"] and c.post(url(p, "/test")).status_code == 409
        assert SECRET not in c.get("/api/health").text
    assert SECRET not in caplog.text
    assert SECRET not in next(a.parent.rglob("models.json")).read_text(encoding="utf-8")
    with TestClient(make_app(a, b)) as c:
        assert not c.get("/api/health").json()["model_configured"]


def test_credential_binding_and_persistence(projects, monkeypatch):
    a, b = projects
    monkeypatch.setenv("DEEPSEEK_API_KEY", SECRET)
    with TestClient(make_app(a, b)) as c:
        p = profile(c, source="environment", api_key=None)
        foreign = dict(**FORM, id=p["id"], version=p["version"], base_url="https://other.invalid/v1")
        assert c.post("/api/models", json=foreign).status_code == 422
        foreign.update(confirmed_host="other.invalid", api_key=None)
        for source in ("environment", "memory"):
            assert c.post("/api/models", json={**foreign, "source": source}).status_code == 422
        if vault.AVAILABLE:
            profile(c, source="system")
    with TestClient(make_app(a, b)) as c:
        assert c.get("/api/health").json()["model_configured"]
        assert SECRET not in c.get("/api/models").text
        if vault.AVAILABLE:
            assert vault.recover(vault.protect(SecretStr(SECRET), "one"), "one") == SecretStr(SECRET)
            with pytest.raises(OSError):
                vault.recover(vault.protect(SecretStr(SECRET), "one"), "two")


def test_alias_removal_old_history_and_lost_directory(projects):
    a, b = projects
    (b / "src").mkdir()
    legacy = SessionStore(root=".my_agent_core/sessions", workspace=b).create()
    legacy.set_name("legacy")
    with TestClient(make_app(a, b)) as c:
        assert c.post("/api/projects/inspect", json={"path": str(a.parent)}).status_code == 403
        assert c.post("/api/projects/inspect", json={"path": str(a / "..")}).status_code == 403
        data = open_project(c, b / "src" / "..").json()
        assert data["sessions"][0]["name"] == "legacy"
        pid = data["health"]["project_id"]
        headers = {"X-Project-Id": pid}
        assert c.post(f"/api/sessions/{legacy.id}/resume", headers=headers).status_code == 200
        assert c.post(f"/api/sessions/{legacy.id}/resume").status_code == 404
        assert open_project(c, b).json()["health"]["project_id"] == pid
        assert len(c.get("/api/projects").json()["projects"]) == 2
        assert c.patch("/api/projects/" + pid, json={"pinned": True}).json()["projects"][0]["pinned"]
        assert c.delete("/api/projects/" + pid).status_code == 200
        assert legacy.path.exists()
        assert open_project(c, b).json()["history"]["session_id"] == legacy.id
        moved = b.rename(b.parent / "moved")
        assert c.get("/api/health", headers=headers).status_code == 404
        assert c.get("/api/health").json()["workspace"] == str(a)
        assert open_project(c, moved, replace_id=pid).json()["sessions"][0]["name"] == "legacy"
        assert c.get("/api/health", headers=headers).status_code == 404


def test_model_snapshot_parallel_projects_and_approval_routing(projects, monkeypatch):
    a, b = projects
    calls = []

    async def stream(self, **kwargs):
        calls.append(self.model)
        if len(calls) == 1:
            msg = Response(
                model=self.model,
                content="",
                finish_reason="tool_calls",
                tool_calls=[ToolCall(id="write", name="write_file", args={"path": "test.txt", "content": "only A"})],
            )
        else:
            msg = Response(model=self.model, content=self.model, finish_reason="stop")
        yield StreamDoneEvent(msg.to_message())

    monkeypatch.setattr(LLM, "astream_events", stream)
    with TestClient(make_app(a, b)) as c, ThreadPoolExecutor(1) as pool:
        first = profile(c)
        job = pool.submit(c.post, "/api/chat/stream", json={"message": "write", "draft": True})
        approvals = []
        for _ in range(100):
            approvals = c.get("/api/approvals").json()
            if approvals or job.done():
                break
            time.sleep(0.02)
        assert approvals, job.result(timeout=1).text
        action = "/api/approvals/" + approvals[0]["approval_id"]
        try:
            assert c.post("/api/chat/stream", json={"message": "conflict", "draft": True}).status_code == 409
            second = profile(c, model="beta", name="B")
            assert c.delete(url(first)).status_code == 409
            h = open_project(c, b).json()["health"]
            headers = {"X-Project-Id": h["project_id"]}
            assert not h["pending_approvals"]
            assert c.post(action, headers=headers, json={"approved": True}).status_code == 404
            response = c.post("/api/chat/stream", headers=headers, json={"message": "B", "draft": True})
            assert "beta" in response.text
            assert c.get("/api/sessions/current/messages", headers=headers).json()["messages"][-1]["model"] == "beta"
            assert c.get("/api/health").json()["profile"]["version"] == second["version"]
        finally:
            c.post(action, json={"approved": True})
        assert "agent_end" in job.result(timeout=5).text
        assert calls == ["alpha", "beta", "alpha"]
        assert (a / "test.txt").read_text() == "only A"
        assert not (b / "test.txt").exists()
        assert c.delete(url(first)).status_code == 200
        assert c.get("/api/sessions/current/messages").json()["messages"][-1]["model"] == "alpha"


def test_readonly_and_provider_error(projects, monkeypatch):
    a, b = projects

    async def fail(self, **kwargs):
        yield StreamErrorEvent(Message(role="assistant", content=SECRET), exc=ValueError(SECRET))

    monkeypatch.setattr(LLM, "astream_events", fail)
    with TestClient(make_app(a, b, read_only=True)) as c:
        profile(c)
        assert {t["name"] for t in c.get("/api/tools").json()} == {"ls", "find", "grep", "read_file"}
        assert SECRET not in c.post("/api/chat/stream", json={"message": "hello"}).text
        assert SECRET not in c.get("/api/sessions/current/messages").text
        assert SECRET not in next(a.rglob("*.jsonl")).read_text(encoding="utf-8")


def test_cancel_and_late_probe_cannot_validate_new_model(projects, monkeypatch):
    a, b = projects

    async def delayed(self, url, **kwargs):
        await asyncio.sleep(5)
        return httpx.Response(200, request=httpx.Request("POST", url), json={"choices": [{"message": {}}]})

    monkeypatch.setattr(httpx.AsyncClient, "post", delayed)
    with TestClient(make_app(a, b)) as c, ThreadPoolExecutor(1) as pool:
        p = profile(c)
        for change in (False, True):
            task = pool.submit(c.post, url(p, "/test"))
            for _ in range(100):
                if c.get("/api/models").json()["profiles"][0]["testing"]:
                    break
                time.sleep(0.01)
            if change:
                updated = profile(c, id=p["id"], version=p["version"], model="beta")
                assert updated["version"] != p["version"]
            else:
                assert c.delete(url(p, "/test")).status_code == 200
            assert task.result(timeout=1).status_code == 200
            current = c.get("/api/models").json()["profiles"][0]
            assert not current["testing"] and not current["result"]


def test_unwritable_session_store_and_web_token(projects, monkeypatch):
    from agent_lab.web import projects as workspace

    a, b = projects
    monkeypatch.setattr(workspace, "writable", lambda path: False)
    app = create_app(config=CodingAssistantConfig(workspace=a), data_dir=b, auth_token="access-only")
    with TestClient(app, headers={"X-API-Token": "access-only"}) as c:
        response = c.post("/api/models", json={**FORM, "api_key": "access-only"})
        assert response.status_code == 422 and "access-only" not in response.text
        profile(c)
        assert c.get("/api/sessions").json() == []
        assert not c.get("/api/health").json()["session_writable"]
        assert c.post("/api/sessions").status_code == 403
        assert c.post("/api/chat/stream", json={"message": "hello"}).status_code == 403
        assert not (a / ".agent-lab").exists()
