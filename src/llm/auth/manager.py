"""本地凭据库、多 profile 与 Google OAuth 刷新。"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import httpx
from filelock import FileLock
from pydantic import SecretStr, ValidationError

from ..errors import CredentialError
from .oauth import refresh_google_token
from .schema import ApiKeyCredential, AuthStore, OAuthCredential
from ._storage import atomic_write_text


class AuthStoreError(RuntimeError):
    """凭据文件不可读取、损坏或不符合格式。"""


def _name(value: str, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value.strip()


def _endpoint(url: str) -> httpx.URL:
    try:
        endpoint = httpx.URL(url)
    except httpx.InvalidURL:
        raise CredentialError("Invalid credential base_url") from None
    if endpoint.scheme not in {"https", "http"} or not endpoint.host:
        raise CredentialError("Credential base_url must be an absolute HTTP(S) URL")
    path, separator, query = endpoint.raw_path.partition(b"?")
    if not path.endswith(b"/"):
        endpoint = endpoint.copy_with(raw_path=path + b"/" + separator + query)
    return endpoint


def _check_endpoint(credential: ApiKeyCredential | OAuthCredential, base_url: str) -> None:
    target = _endpoint(base_url)
    if isinstance(credential, OAuthCredential):
        host = target.host.rstrip(".").lower()
        if (credential.base_url is None or host in {"api.openai.com", "api.deepseek.com"}
                or host.endswith(".api.openai.com") or host.endswith(".api.deepseek.com")):
            raise CredentialError("Google OAuth requires a profile bound to a custom gateway base_url")
    if credential.base_url is not None and _endpoint(credential.base_url) != target:
        raise CredentialError("Credential profile base_url does not match the provider base_url")


def _normalize_legacy_credential(value: dict) -> dict:
    """将旧版 Antigravity 字段转为统一格式；冲突时拒绝覆盖。"""
    entry = dict(value)
    if "type" not in entry and ("access" in entry or "access_token" in entry):
        entry["type"] = "oauth"
    if entry.get("type") == "oauth":
        for old, new in (("access_token", "access"), ("refresh_token", "refresh"),
                         ("expires_at", "expires"), ("projectId", "project_id")):
            if old in entry:
                if new in entry and entry[new] != entry[old]:
                    raise AuthStoreError("Conflicting legacy credential fields")
                entry[new] = entry.pop(old)
    return entry


def _validate_store(data: dict) -> AuthStore:
    try:
        store = AuthStore.model_validate(data)
    except ValidationError:
        # Validation errors may contain credential input values.
        raise AuthStoreError("Invalid credential store format") from None
    if store.version != 1:
        raise AuthStoreError("Unsupported credential store version")
    if any(profile not in store.providers.get(provider, {})
           for provider, profile in store.active_profiles.items()):
        raise AuthStoreError("Active credential profile does not exist")
    return store


class AuthManager:
    """显式持久化凭据；读写和刷新使用跨进程文件锁。"""

    def __init__(self, auth_path: Path | str | None = None, *, lock_timeout: float = 30.0,
                 allow_command: bool = False) -> None:
        if auth_path is None:
            directory = Path(os.environ.get("AGENT_LAB_HOME") or Path.home() / ".agent-lab")
            auth_path = directory / "auth.json"
        self.auth_path = Path(auth_path).expanduser().resolve()
        self.lock_path = self.auth_path.with_name(self.auth_path.name + ".lock")
        self.lock_timeout = lock_timeout
        self.allow_command = allow_command

    def _lock(self) -> FileLock:
        self.auth_path.parent.mkdir(parents=True, exist_ok=True)
        return FileLock(str(self.lock_path), timeout=self.lock_timeout)

    def load_store(self) -> AuthStore:
        try:
            data = json.loads(self.auth_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return AuthStore()
        except (OSError, UnicodeError, json.JSONDecodeError):
            raise AuthStoreError("Unable to read or parse the credential store") from None
        if not isinstance(data, dict):
            raise AuthStoreError("Invalid credential store format")
        providers = data.get("providers", {})
        if not isinstance(providers, dict):
            raise AuthStoreError("Invalid credential store format")
        providers = dict(providers)
        for name, entry in data.items():
            if name in {"providers", "version", "active_profiles"}:
                continue
            if not isinstance(entry, dict) or not (
                "type" in entry or (name in {"antigravity", "google-antigravity"} and
                                    ("access" in entry or "access_token" in entry))
            ):
                raise AuthStoreError("Unrecognized credential store field; refusing to overwrite")
            profiles = providers.get(name, {})
            if not isinstance(profiles, dict) or "default" in profiles:
                raise AuthStoreError("Conflicting credential profiles")
            providers[name] = {**profiles, "default": _normalize_legacy_credential(entry)}
        return _validate_store({
            "version": data.get("version", 1),
            "active_profiles": data.get("active_profiles", {}),
            "providers": providers,
        })

    def _save_locked(self, store: AuthStore) -> None:
        data = store.model_dump(mode="python", context={"persist_secrets": True})
        payload = _validate_store(data).model_dump_json(indent=2, context={"persist_secrets": True})
        atomic_write_text(self.auth_path, payload)

    def save_store(self, store: AuthStore) -> None:
        with self._lock():
            self._save_locked(store)

    def _set(self, provider: str, profile: str, credential: ApiKeyCredential | OAuthCredential) -> None:
        provider, profile = _name(provider, "provider").lower(), _name(profile, "profile")
        with self._lock():
            store = self.load_store()
            store.providers.setdefault(provider, {})[profile] = credential
            store.active_profiles.setdefault(provider, profile)
            self._save_locked(store)

    def set_api_key(self, provider: str, key: str | SecretStr, profile: str = "default",
                    base_url: str | None = None, env: dict[str, str] | None = None) -> None:
        secret = key.get_secret_value() if isinstance(key, SecretStr) else key
        if not isinstance(secret, str) or not secret.strip():
            raise ValueError("API key must not be empty")
        self._set(provider, profile, ApiKeyCredential(key=secret, base_url=base_url, env=env or {}))

    def set_oauth(self, provider: str, access: str | SecretStr, refresh: str | SecretStr,
                  expires: int, profile: str = "default", project_id: str = "aicode-consumers",
                  email: str | None = None, client_id: str | None = None,
                  client_secret: str | SecretStr | None = None, base_url: str | None = None) -> None:
        for value in (access, refresh):
            raw = value.get_secret_value() if isinstance(value, SecretStr) else value
            if not isinstance(raw, str) or not raw.strip():
                raise ValueError("OAuth access and refresh tokens must not be empty")
        self._set(provider, profile, OAuthCredential(access=access, refresh=refresh, expires=expires,
                  project_id=project_id, email=email, client_id=client_id, client_secret=client_secret,
                  base_url=base_url))

    def get_credential(self, provider: str, profile: str | None = None) -> ApiKeyCredential | OAuthCredential | None:
        provider = _name(provider, "provider").lower()
        store = self.load_store()
        profile_name = _name(profile, "profile") if profile is not None else store.active_profiles.get(provider, "default")
        return store.providers.get(provider, {}).get(profile_name)

    def set_active_profile(self, provider: str, profile: str) -> None:
        provider, profile = _name(provider, "provider").lower(), _name(profile, "profile")
        with self._lock():
            store = self.load_store()
            if profile not in store.providers.get(provider, {}):
                raise KeyError("Credential profile does not exist")
            store.active_profiles[provider] = profile
            self._save_locked(store)

    def list_profiles(self, provider: str) -> list[str]:
        return sorted(self.load_store().providers.get(_name(provider, "provider").lower(), {}))

    def remove_credential(self, provider: str, profile: str | None = None) -> bool:
        provider = _name(provider, "provider").lower()
        with self._lock():
            store = self.load_store()
            profiles = store.providers.get(provider, {})
            if profile is None:
                removed = provider in store.providers or provider in store.active_profiles
                store.providers.pop(provider, None)
                store.active_profiles.pop(provider, None)
            else:
                profile = _name(profile, "profile")
                removed = profiles.pop(profile, None) is not None
                if removed and not profiles:
                    store.providers.pop(provider, None)
                if removed and store.active_profiles.get(provider) == profile:
                    if profiles:
                        store.active_profiles[provider] = sorted(profiles)[0]
                    else:
                        store.active_profiles.pop(provider, None)
            if removed:
                self._save_locked(store)
            return removed

    def refresh_oauth(self, provider: str, profile: str | None = None, *, expected_access: str | None = None) -> OAuthCredential:
        provider = _name(provider, "provider").lower()
        with self._lock():
            store = self.load_store()
            profile_name = _name(profile, "profile") if profile is not None else store.active_profiles.get(provider, "default")
            credential = store.providers.get(provider, {}).get(profile_name)
            if not isinstance(credential, OAuthCredential):
                raise KeyError("OAuth credential profile does not exist")
            if expected_access is not None and credential.access.get_secret_value() != expected_access:
                if not credential.is_expired():
                    return credential
                raise AuthStoreError("OAuth credential changed during refresh; resolve it again")
            updated = refresh_google_token(credential)
            store.providers[provider][profile_name] = updated
            self._save_locked(store)
            return updated

    def resolve_token(self, provider: str, profile: str | None = None, *, base_url: str | None = None) -> str | None:
        """从同一份 profile 校验请求端点并解析 token，缺少记录时返回 None。"""
        provider = _name(provider, "provider").lower()
        if profile is not None:
            profile = _name(profile, "profile")

        def read_profile() -> tuple[AuthStore, str, ApiKeyCredential | OAuthCredential | None]:
            store = self.load_store()
            profile_name = profile or store.active_profiles.get(provider, "default")
            credential = store.providers.get(provider, {}).get(profile_name)
            if base_url is not None and credential is not None:
                _check_endpoint(credential, base_url)
            return store, profile_name, credential

        _, _, credential = read_profile()
        if isinstance(credential, OAuthCredential) and credential.is_expired():
            # Re-read under the refresh lock in case the profile changed or
            # another caller has already rotated this token.
            with self._lock():
                store, profile_name, credential = read_profile()
                if isinstance(credential, OAuthCredential) and credential.is_expired():
                    credential = refresh_google_token(credential)
                    store.providers[provider][profile_name] = credential
                    self._save_locked(store)

        if credential is None:
            return None
        if isinstance(credential, ApiKeyCredential):
            return credential.resolve_key(allow_command=self.allow_command)
        access = credential.access.get_secret_value()
        if not access.strip():
            raise ValueError("OAuth access token is empty")
        return access

    def get_valid_token_sync(
        self, provider: str, profile: str | None = None, *, base_url: str | None = None
    ) -> str:
        token = self.resolve_token(provider, profile, base_url=base_url)
        if token is None:
            raise KeyError(f"No credentials for provider {provider!r} and profile {profile!r}")
        return token

    async def get_valid_token(
        self, provider: str, profile: str | None = None, *, base_url: str | None = None
    ) -> str:
        return await asyncio.to_thread(self.get_valid_token_sync, provider, profile, base_url=base_url)
