import asyncio
import json
import os
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from unittest.mock import Mock, patch

import httpx
import openai
import pytest

if int(openai.__version__.split(".")[0]) >= 3:
    import httpx2 as sdk_http
else:
    import httpx as sdk_http

from llm.auth import (AntigravityAuthResolver, AntigravityCredentials, ApiKeyCredential,
                      AuthManager, AuthStoreError, OAuthCredential, retrieve_user_quota_summary)
from llm.config import Config
from llm.credentials import CredentialError, CredentialManager
from llm.models import Message
from llm.providers.deepseek import DeepSeekProvider
from llm.providers.openai import OpenAIProvider


def response(data, status=200):
    result = Mock(status_code=status)
    result.json.return_value = data
    return result


def test_profiles_persistence_redaction_and_removal(tmp_path):
    path = tmp_path / "auth.json"
    manager = AuthManager(path)
    assert manager.load_store().providers == {}
    assert not path.exists()
    manager.set_api_key("OpenAI", "first-key")
    manager.set_api_key("openai", "second-key", profile="work", base_url="https://example.test",
                        env={"AUTH_HEADER": "environment-secret"})
    assert manager.list_profiles("openai") == ["default", "work"]
    assert manager.get_valid_token_sync("openai") == "first-key"
    manager.set_active_profile("openai", "work")
    assert AuthManager(path).get_valid_token_sync("openai") == "second-key"
    store = manager.load_store()
    assert "second-key" not in repr(store)
    assert "second-key" not in store.model_dump_json()
    assert "environment-secret" not in store.model_dump_json()
    assert json.loads(path.read_text(encoding="utf-8"))["providers"]["openai"]["work"]["key"] == "second-key"
    assert manager.get_credential("openai").env["AUTH_HEADER"] == "environment-secret"
    if os.name != "nt":
        assert path.stat().st_mode & 0o777 == 0o600
    assert manager.remove_credential("openai", "work")
    assert manager.get_valid_token_sync("openai") == "first-key"
    assert manager.remove_credential("openai")
    assert not manager.remove_credential("openai")
    with pytest.raises(KeyError):
        manager.set_active_profile("openai", "missing")


def test_invalid_file_is_not_overwritten(tmp_path):
    path = tmp_path / "auth.json"
    for content in ('{broken', '{"unrelated": "data"}', '{"providers": []}'):
        path.write_text(content, encoding="utf-8")
        manager = AuthManager(path)
        with pytest.raises(AuthStoreError):
            manager.set_api_key("openai", "key")
        assert path.read_text(encoding="utf-8") == content
    malformed = '{"providers":{"openai":{"default":{"type":"api_key","key":"secret-value","base_url":3}}}}'
    path.write_text(malformed, encoding="utf-8")
    try:
        AuthManager(path).load_store()
    except AuthStoreError as exc:
        assert "secret-value" not in "".join(traceback.format_exception(exc))
    else:
        pytest.fail("Malformed credential should be rejected")


def test_api_key_sources_and_command_opt_in(tmp_path, monkeypatch):
    manager = AuthManager(tmp_path / "auth.json")
    monkeypatch.setenv("EXAMPLE_API_KEY", "env-secret")
    manager.set_api_key("deepseek", "${EXAMPLE_API_KEY}")
    assert manager.get_valid_token_sync("deepseek") == "env-secret"
    monkeypatch.delenv("EXAMPLE_API_KEY")
    with pytest.raises(ValueError, match="empty"):
        manager.get_valid_token_sync("deepseek")
    args = [sys.executable, "-c", "print('command-secret')"]
    command = subprocess.list2cmdline(args) if os.name == "nt" else __import__("shlex").join(args)
    manager.set_api_key("deepseek", "!" + command)
    with pytest.raises(ValueError, match="allow_command"):
        manager.get_valid_token_sync("deepseek")
    assert AuthManager(manager.auth_path, allow_command=True).get_valid_token_sync("deepseek") == "command-secret"


def test_flat_legacy_store(tmp_path):
    path = tmp_path / "auth.json"
    path.write_text(json.dumps({"deepseek": {"type": "api_key", "key": "legacy"}}), encoding="utf-8")
    assert AuthManager(path).get_valid_token_sync("deepseek") == "legacy"


def test_mixed_store_preserves_legacy_antigravity_credentials(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTIGRAVITY_ACCESS_TOKEN", raising=False)
    monkeypatch.delenv("ANTIGRAVITY_API_KEY", raising=False)
    path = tmp_path / "auth.json"
    original = {
        "providers": {"openai": {"default": {"type": "api_key", "key": "openai-key"}}},
        "active_profiles": {"openai": "default"},
        "antigravity": {"access_token": "access", "refresh_token": "refresh",
                        "expires_at": 0, "projectId": "project", "email": "example@test.invalid"},
    }
    path.write_text(json.dumps(original), encoding="utf-8")
    manager = AuthManager(path)
    resolver = AntigravityAuthResolver(pi_auth_path=tmp_path / "missing", auth_manager=manager)
    assert resolver.get_valid_credentials().project_id == "project"
    manager.set_api_key("deepseek", "new-key")
    assert manager.get_valid_token_sync("openai") == "openai-key"
    assert manager.get_valid_token_sync("antigravity") == "access"
    migrated = manager.get_credential("antigravity")
    assert migrated.refresh.get_secret_value() == "refresh"
    assert migrated.email == "example@test.invalid"
    assert resolver.get_valid_credentials().project_id == "project"


def test_unknown_and_conflicting_store_fields_never_overwrite_original(tmp_path):
    path = tmp_path / "auth.json"
    cases = [
        {"providers": {}, "unknown": {"arbitrary": "data"}},
        {"providers": {"openai": {"default": {"type": "api_key", "key": "x", "unknown": "value"}}}},
        {"providers": {"antigravity": {"default": {"type": "api_key", "key": "x"}}},
         "antigravity": {"type": "oauth", "access": "a", "refresh": "r"}},
        {"antigravity": {"access": "a", "access_token": "different", "refresh": "r"}},
    ]
    for value in cases:
        original = json.dumps(value)
        path.write_text(original, encoding="utf-8")
        with pytest.raises(AuthStoreError):
            AuthManager(path).set_api_key("deepseek", "key")
        assert path.read_text(encoding="utf-8") == original


def test_save_store_rejects_invalid_mutated_snapshot(tmp_path):
    manager = AuthManager(tmp_path / "auth.json")
    manager.set_api_key("openai", "original")
    original = manager.auth_path.read_text(encoding="utf-8")
    snapshot = manager.load_store()
    snapshot.active_profiles["openai"] = "missing"
    with pytest.raises(AuthStoreError):
        manager.save_store(snapshot)
    assert manager.auth_path.read_text(encoding="utf-8") == original


def test_store_retries_a_transient_windows_replace_failure(tmp_path):
    manager = AuthManager(tmp_path / "auth.json")
    manager.set_api_key("openai", "original")
    original = manager.auth_path.read_text(encoding="utf-8")
    replace = os.replace
    busy = PermissionError("destination is busy")
    busy.winerror = 5

    def fail_once(source, destination):
        assert destination.read_text(encoding="utf-8") == original
        if replace_mock.call_count == 1:
            raise busy
        replace(source, destination)

    with patch("llm.auth._storage.os.replace", side_effect=fail_once) as replace_mock:
        manager.set_api_key("openai", "updated")

    assert replace_mock.call_count == 2
    assert manager.get_valid_token_sync("openai") == "updated"


def test_oauth_refresh_rotation_and_failure(tmp_path):
    manager = AuthManager(tmp_path / "auth.json")
    manager.set_oauth("antigravity", "old-token", "old-refresh", 1,
                      client_id="test-client", client_secret="test-secret")
    with patch("llm.auth.oauth.httpx.post", return_value=response({
        "access_token": "new-token", "refresh_token": "new-refresh", "expires_in": 3600,
    })) as post:
        assert manager.get_valid_token_sync("antigravity") == "new-token"
        assert manager.get_valid_token_sync("antigravity") == "new-token"
        post.assert_called_once()
    stored = manager.get_credential("antigravity")
    assert isinstance(stored, OAuthCredential)
    assert stored.refresh.get_secret_value() == "new-refresh"
    assert "new-token" not in repr(stored)
    assert stored.expires > int(time.time() * 1000) + 3_000_000

    manager.set_oauth("bad", "old-token", "refresh", 1, client_id="id", client_secret="secret")
    with patch("llm.auth.oauth.httpx.post", return_value=response({}, 400)):
        with pytest.raises(RuntimeError, match="HTTP 400") as exc:
            manager.get_valid_token_sync("bad")
        assert "secret" not in str(exc.value)
    assert manager.get_credential("bad").access.get_secret_value() == "old-token"


def test_concurrent_refresh_is_deduplicated(tmp_path):
    manager = AuthManager(tmp_path / "auth.json")
    manager.set_oauth("antigravity", "old", "refresh", 1, client_id="id", client_secret="secret")
    def refresh(*args, **kwargs):
        time.sleep(0.05)
        return response({"access_token": "new", "expires_in": 3600})
    with patch("llm.auth.oauth.httpx.post", side_effect=refresh) as post:
        with ThreadPoolExecutor(max_workers=3) as pool:
            tokens = list(pool.map(lambda _: manager.get_valid_token_sync("antigravity"), range(3)))
        assert tokens == ["new"] * 3
        assert post.call_count == 1


def test_concurrent_process_writes_preserve_profiles(tmp_path):
    path = tmp_path / "auth.json"
    script = ("import sys; from llm.auth import AuthManager; "
              "m=AuthManager(sys.argv[1]); "
              "[m.set_api_key('openai', 'key', profile=sys.argv[2] + str(i)) for i in range(5)]")
    children = [subprocess.Popen([sys.executable, "-c", script, str(path), name]) for name in ("a", "b")]
    try:
        for child in children:
            assert child.wait(timeout=20) == 0
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
                child.wait()
    assert len(AuthManager(path).list_profiles("openai")) == 10


def test_antigravity_resolver_and_refresh(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTIGRAVITY_ACCESS_TOKEN", raising=False)
    monkeypatch.delenv("ANTIGRAVITY_API_KEY", raising=False)
    manager = AuthManager(tmp_path / "own.json")
    manager.set_oauth("google-antigravity", "old", "refresh", 1, client_id="id", client_secret="secret")
    resolver = AntigravityAuthResolver(pi_auth_path=tmp_path / "missing", auth_manager=manager)
    assert resolver.resolve_credentials().provider == "google-antigravity"
    with patch("llm.auth.oauth.httpx.post", return_value=response({"access_token": "new", "expires_in": 3600})):
        creds = resolver.get_valid_credentials()
    assert creds.access_token == "new"
    assert "new" not in repr(creds)
    assert manager.get_valid_token_sync("google-antigravity") == "new"
    monkeypatch.setenv("ANTIGRAVITY_ACCESS_TOKEN", "env-token")
    assert resolver.resolve_credentials().access_token == "env-token"


def test_antigravity_legacy_file_refresh(tmp_path, monkeypatch):
    for key in ("ANTIGRAVITY_ACCESS_TOKEN", "ANTIGRAVITY_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps({"google-antigravity": {"access": "old", "refresh": "r", "expires": 1,
                                                       "client_id": "id", "client_secret": "secret"}}), encoding="utf-8")
    resolver = AntigravityAuthResolver(pi_auth_path=path, auth_manager=AuthManager(tmp_path / "missing.json"))
    with patch("llm.auth.oauth.httpx.post", return_value=response({"access_token": "new", "refresh_token": "new-r", "expires_in": 3600})):
        assert resolver.get_valid_credentials().access_token == "new"
    saved = json.loads(path.read_text(encoding="utf-8"))["google-antigravity"]
    assert saved["access"] == "new" and saved["refresh"] == "new-r"


def test_concurrent_legacy_refresh_returns_the_rotated_record_to_both_readers(tmp_path, monkeypatch):
    for key in ("ANTIGRAVITY_ACCESS_TOKEN", "ANTIGRAVITY_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps({"google-antigravity": {
        "access_token": "old", "refresh_token": "old-r", "expires_at": 1,
        "client_id": "id", "client_secret": "secret", "email": "work@example.invalid",
    }}), encoding="utf-8")
    resolver = AntigravityAuthResolver(pi_auth_path=path, auth_manager=AuthManager(tmp_path / "own.json"))
    read = resolver.resolve_credentials
    barrier = Barrier(2)

    def concurrent_read():
        credentials = read()
        barrier.wait(timeout=5)
        return credentials

    with patch.object(resolver, "resolve_credentials", side_effect=concurrent_read), patch(
        "llm.auth.oauth.httpx.post", return_value=response({
            "access_token": "new", "refresh_token": "new-r", "expires_in": 3600,
        })
    ) as refresh:
        with ThreadPoolExecutor(max_workers=2) as pool:
            first, second = pool.map(lambda _: resolver.get_valid_credentials(), range(2))
    refresh.assert_called_once()
    assert first == second == read()
    assert (first.access_token, first.refresh_token, first.provider) == ("new", "new-r", "google-antigravity")

    data = json.loads(path.read_text(encoding="utf-8"))
    data["google-antigravity"]["email"] = "other@example.invalid"
    path.write_text(json.dumps(data), encoding="utf-8")
    with patch("llm.auth.oauth.httpx.post") as refresh, pytest.raises(AuthStoreError, match="account changed"):
        resolver.refresh(first)
    refresh.assert_not_called()


def test_antigravity_quota_and_errors():
    creds = AntigravityCredentials(access_token="token", project_id="project")
    res = response({"groups": [{"buckets": [{"bucketId": "x", "displayName": "model", "remainingFraction": 0.42}]}]})
    with patch("llm.auth.quota.httpx.post", return_value=res) as post:
        buckets = retrieve_user_quota_summary(creds)
        assert buckets[0].remaining_percent == 42
        assert post.call_args.kwargs["headers"]["x-goog-user-project"] == "project"
    with patch("llm.auth.quota.httpx.post", side_effect=httpx.ConnectError("failed")):
        with pytest.raises(RuntimeError, match="quota request failed"):
            retrieve_user_quota_summary(creds)


def test_provider_uses_active_profile_dynamically(tmp_path, monkeypatch):
    store = AuthManager(tmp_path / "auth.json")
    gateway = "https://gateway.example.invalid/v1"
    store.set_api_key("deepseek", "key-one", base_url=gateway)
    store.set_api_key("deepseek", "key-two", profile="work", base_url=gateway + "/")
    store.set_api_key("deepseek", "key-three", profile="other", base_url=gateway + "/other")
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "Authorization: Bearer unrelated\nX-OpenAI-Trace: example")
    monkeypatch.setenv("OPENAI_ORG_ID", "example-org")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "example-project")
    credentials = CredentialManager(auth_manager=store)
    headers = []
    def handler(request):
        headers.append(request.headers["authorization"])
        assert str(request.url) == gateway + "/chat/completions"
        assert all(header not in request.headers for header in ("X-OpenAI-Trace", "OpenAI-Organization", "OpenAI-Project"))
        return sdk_http.Response(200, json={"id": "x", "object": "chat.completion", "created": 1, "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}]})
    def factory(**kwargs):
        return openai.OpenAI(http_client=sdk_http.Client(transport=sdk_http.MockTransport(handler)), **kwargs)
    with patch("llm.providers.openai.OpenAI", side_effect=factory):
        provider = DeepSeekProvider(Config(base_url=gateway), credentials=credentials)
        try:
            provider.chat([Message(role="user", content="hi")], model="m")
            store.set_active_profile("deepseek", "work")
            provider.chat([Message(role="user", content="hi")], model="m")
            store.set_active_profile("deepseek", "other")
            with pytest.raises(CredentialError, match="base_url"):
                provider.chat([Message(role="user", content="hi")], model="m")
        finally:
            provider.close()
    assert headers == ["Bearer key-one", "Bearer key-two"]
    assert CredentialManager(auth_manager=store, profiles={"deepseek": "default"}).require("deepseek").get_secret_value() == "key-one"


def test_persistent_credential_precedence_and_missing_profile(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "environment")
    store = AuthManager(tmp_path / "auth.json")
    store.set_api_key("deepseek", "stored")
    credentials = CredentialManager(auth_manager=store)
    assert credentials.require("deepseek").get_secret_value() == "stored"
    credentials.set("deepseek", "runtime")
    assert credentials.require("deepseek").get_secret_value() == "runtime"
    assert credentials.require("deepseek", api_key="explicit").get_secret_value() == "explicit"
    credentials.remove("deepseek")
    store.remove_credential("deepseek")
    assert credentials.require("deepseek").get_secret_value() == "environment"
    pinned = CredentialManager(auth_manager=store, profiles={"deepseek": "work"})
    with pytest.raises(CredentialError, match="profile"):
        pinned.require("deepseek")


def test_async_provider_uses_persistent_credentials(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "authorization: Bearer unrelated\nX-OpenAI-Trace: example")
    async def run():
        store = AuthManager(tmp_path / "auth.json")
        store.set_api_key("deepseek", "async-key")
        headers = []

        def handler(request):
            headers.append(request.headers["authorization"])
            assert "X-OpenAI-Trace" not in request.headers
            assert request.headers["X-Request-Tag"] == "explicit"
            return sdk_http.Response(200, json={"id": "x", "object": "chat.completion", "created": 1, "model": "m",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}]})

        def factory(**kwargs):
            return openai.AsyncOpenAI(http_client=sdk_http.AsyncClient(transport=sdk_http.MockTransport(handler)), **kwargs)

        with patch("llm.providers.openai.AsyncOpenAI", side_effect=factory):
            provider = DeepSeekProvider(Config(), credentials=CredentialManager(auth_manager=store))
            try:
                result = await provider.achat([Message(role="user", content="hi")], model="m",
                                              extra_headers={"X-Request-Tag": "explicit"})
                assert result.content == "ok"
                store.set_api_key("deepseek", "other", profile="other", base_url="https://gateway.example.invalid")
                store.set_active_profile("deepseek", "other")
                with pytest.raises(CredentialError, match="base_url"):
                    await provider.achat([Message(role="user", content="hi")], model="m")
            finally:
                await provider.aclose()
        assert headers == ["Bearer async-key"]

    asyncio.run(run())


def test_provider_refreshes_oauth_before_request(tmp_path):
    store = AuthManager(tmp_path / "auth.json")
    gateway = "https://gateway.example.invalid/v1"
    store.set_oauth("deepseek", "expired", "refresh", 1, client_id="id", client_secret="secret", base_url=gateway)
    headers = []

    def handler(request):
        assert str(request.url) == gateway + "/chat/completions"
        headers.append(request.headers["authorization"])
        return sdk_http.Response(200, json={"id": "x", "object": "chat.completion", "created": 1, "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}]})

    def factory(**kwargs):
        return openai.OpenAI(http_client=sdk_http.Client(transport=sdk_http.MockTransport(handler)), **kwargs)

    with patch("llm.providers.openai.OpenAI", side_effect=factory), patch(
        "llm.auth.oauth.httpx.post", return_value=response({"access_token": "refreshed", "expires_in": 3600})
    ) as refresh:
        provider = DeepSeekProvider(Config(base_url=gateway), credentials=CredentialManager(auth_manager=store))
        try:
            provider.chat([Message(role="user", content="hi")], model="m")
        finally:
            provider.close()
    assert headers == ["Bearer refreshed"]
    refresh.assert_called_once()


@pytest.mark.parametrize(("provider_name", "base_url", "bound_url"), [
    ("deepseek", None, None),
    ("deepseek", None, "https://api.deepseek.com"),
    ("openai", "https://api.openai.com/v1", "https://api.openai.com/v1"),
    ("deepseek", "https://gateway.example.invalid", None),
    ("openai", "https://gateway.example.invalid", "https://other.example.invalid"),
])
def test_oauth_target_is_checked_before_refresh_or_transport(tmp_path, provider_name, base_url, bound_url):
    store = AuthManager(tmp_path / "auth.json")
    store.set_oauth(provider_name, "expired", "refresh", 1, client_id="id", client_secret="secret", base_url=bound_url)
    transport = Mock()

    def factory(**kwargs):
        return openai.OpenAI(http_client=sdk_http.Client(transport=sdk_http.MockTransport(transport)), **kwargs)

    cls = DeepSeekProvider if provider_name == "deepseek" else OpenAIProvider
    provider = cls(Config(base_url=base_url), credentials=CredentialManager(auth_manager=store))
    with patch("llm.providers.openai.OpenAI", side_effect=factory), patch("llm.auth.oauth.httpx.post") as refresh:
        try:
            with pytest.raises(CredentialError, match="base_url"):
                provider.chat([Message(role="user", content="hi")], model="m")
        finally:
            provider.close()
    refresh.assert_not_called()
    transport.assert_not_called()


def test_async_get_valid_token(tmp_path):
    manager = AuthManager(tmp_path / "auth.json")
    manager.set_api_key("deepseek", "token")
    assert asyncio.run(manager.get_valid_token("deepseek")) == "token"
