"""Antigravity 凭据发现和 Google OAuth 刷新。"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

from filelock import FileLock
from .manager import AuthManager, AuthStoreError
from .oauth import refresh_google_token
from .schema import ApiKeyCredential, OAuthCredential
from ._storage import atomic_write_text

DEFAULT_ANTIGRAVITY_ENDPOINT = "https://cloudcode-pa.googleapis.com"
ANTIGRAVITY_USER_AGENT = "antigravity/cli/1.1.23 (aidev_client; os_type=windows; arch=amd64; auth_method=consumer)"


@dataclass
class AntigravityCredentials:
    access_token: str = field(repr=False)
    refresh_token: str | None = field(default=None, repr=False)
    expires_at: int = 0
    project_id: str = "aicode-consumers"
    email: str | None = None
    auth_file_path: Path | None = None
    client_id: str | None = None
    client_secret: str | None = field(default=None, repr=False)
    profile: str | None = None
    provider: str = "antigravity"


def _from_oauth(credential: OAuthCredential, path: Path | None, profile: str | None = None,
                provider: str = "antigravity") -> AntigravityCredentials:
    return AntigravityCredentials(
        access_token=credential.access.get_secret_value(), refresh_token=credential.refresh.get_secret_value(),
        expires_at=credential.expires, project_id=credential.project_id, email=credential.email,
        auth_file_path=path, client_id=credential.client_id,
        client_secret=credential.client_secret.get_secret_value() if credential.client_secret else None,
        profile=profile, provider=provider,
    )


def _to_oauth(credentials: AntigravityCredentials) -> OAuthCredential:
    if not credentials.refresh_token:
        raise RuntimeError("Antigravity refresh token is missing")
    return OAuthCredential(
        access=credentials.access_token, refresh=credentials.refresh_token, expires=credentials.expires_at,
        project_id=credentials.project_id, email=credentials.email,
        client_id=credentials.client_id, client_secret=credentials.client_secret,
    )


def _legacy_credentials(data: dict, path: Path, provider: str) -> AntigravityCredentials | None:
    entry = data.get(provider)
    if not isinstance(entry, dict):
        return None
    access = entry.get("access") or entry.get("access_token")
    if not isinstance(access, str) or not access.strip():
        return None
    try:
        expires = int(entry.get("expires") or entry.get("expires_at") or 0)
    except (ValueError, TypeError) as exc:
        raise AuthStoreError("Invalid Antigravity expiration") from exc
    return AntigravityCredentials(
        access_token=access, refresh_token=entry.get("refresh") or entry.get("refresh_token"),
        expires_at=expires, project_id=entry.get("projectId") or entry.get("project_id") or "aicode-consumers",
        email=entry.get("email"), auth_file_path=path, provider=provider,
        client_id=entry.get("client_id"), client_secret=entry.get("client_secret"),
    )


class AntigravityAuthResolver:
    """读取环境变量、本项目凭据库或 Pi 兼容凭据文件。"""

    def __init__(self, pi_auth_path: Path | None = None, credentials_path: Path | None = None,
                 workspace: Path | None = None, *, auth_manager: AuthManager | None = None) -> None:
        self.auth_manager = auth_manager or AuthManager()
        self.pi_auth_path = Path(pi_auth_path).expanduser().resolve() if pi_auth_path is not None else Path.home() / ".pi" / "agent" / "auth.json"
        self.workspace_auth_path = Path(workspace).resolve() / ".my-pi-agent" / "auth.json" if workspace else None
        self.credentials_path = Path(credentials_path).expanduser().resolve() if credentials_path is not None else Path.home() / ".my-pi-agent" / "credentials.json"

    def resolve_credentials(self) -> AntigravityCredentials | None:
        token = os.environ.get("ANTIGRAVITY_ACCESS_TOKEN") or os.environ.get("ANTIGRAVITY_API_KEY")
        if token:
            return AntigravityCredentials(access_token=token, project_id=os.environ.get("ANTIGRAVITY_PROJECT_ID", "aicode-consumers"))

        store = self.auth_manager.load_store()
        for name in ("antigravity", "google-antigravity"):
            profile = store.active_profiles.get(name, "default")
            credential = store.providers.get(name, {}).get(profile)
            if isinstance(credential, OAuthCredential):
                return _from_oauth(credential, self.auth_manager.auth_path, profile, name)
            if isinstance(credential, ApiKeyCredential):
                return AntigravityCredentials(access_token=credential.resolve_key(allow_command=self.auth_manager.allow_command),
                                               auth_file_path=self.auth_manager.auth_path, profile=profile, provider=name)

        for path in (self.pi_auth_path, self.workspace_auth_path, self.credentials_path):
            if path is None or not path.exists():
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError) as exc:
                raise AuthStoreError("Unable to read Antigravity credential file") from exc
            if not isinstance(data, dict):
                raise AuthStoreError("Invalid Antigravity credential file")
            for provider in ("antigravity", "google-antigravity"):
                candidate = _legacy_credentials(data, path, provider)
                if candidate is not None:
                    return candidate
        return None

    def is_expired(self, credentials: AntigravityCredentials | None) -> bool:
        return credentials is None or (credentials.expires_at > 0 and credentials.expires_at <= int(time.time() * 1000) + 300_000)

    def refresh(self, credentials: AntigravityCredentials) -> AntigravityCredentials:
        path = credentials.auth_file_path
        if path == self.auth_manager.auth_path and credentials.profile is not None:
            updated = self.auth_manager.refresh_oauth(credentials.provider, credentials.profile,
                                                      expected_access=credentials.access_token)
            return _from_oauth(updated, path, credentials.profile, credentials.provider)

        if path is None:
            return _from_oauth(refresh_google_token(_to_oauth(credentials)), path, provider=credentials.provider)
        # Lock external file while refreshing to avoid using a rotated token twice.
        with FileLock(str(path.with_name(path.name + ".lock")), timeout=30):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    raise AuthStoreError("Invalid Antigravity credential file")
                provider = credentials.provider
                if provider == "antigravity" and provider not in data:
                    provider = "google-antigravity"
                current = _legacy_credentials(data, path, provider)
                if current is None or (current.email, current.project_id, current.client_id) != (
                    credentials.email, credentials.project_id, credentials.client_id
                ):
                    raise AuthStoreError("Antigravity account changed during refresh; resolve it again")
                token_changed = (current.access_token, current.refresh_token, current.expires_at) != (
                    credentials.access_token, credentials.refresh_token, credentials.expires_at
                )
                if token_changed and not self.is_expired(current):
                    return current
                updated = refresh_google_token(_to_oauth(current))
                entry = data[current.provider]
                if "access" in entry or "access_token" not in entry:
                    entry["access"] = updated.access.get_secret_value()
                if "access_token" in entry:
                    entry["access_token"] = updated.access.get_secret_value()
                refresh_value = updated.refresh.get_secret_value()
                if "refresh" in entry or "refresh_token" not in entry:
                    entry["refresh"] = refresh_value
                if "refresh_token" in entry:
                    entry["refresh_token"] = refresh_value
                entry["expires"] = updated.expires
                if "expires_at" in entry:
                    entry["expires_at"] = updated.expires
                atomic_write_text(path, json.dumps(data, ensure_ascii=False, indent=2))
                return _from_oauth(updated, path, provider=current.provider)
            except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError) as exc:
                raise AuthStoreError("Unable to update Antigravity credential file") from exc

    def get_valid_credentials(self) -> AntigravityCredentials:
        credentials = self.resolve_credentials()
        if credentials is None:
            raise RuntimeError("No Antigravity credentials found")
        if (self.is_expired(credentials) and credentials.auth_file_path == self.auth_manager.auth_path
                and credentials.profile is not None):
            self.auth_manager.get_valid_token_sync(credentials.provider, credentials.profile)
            updated = self.auth_manager.get_credential(credentials.provider, credentials.profile)
            if not isinstance(updated, OAuthCredential):
                raise AuthStoreError("Antigravity OAuth profile no longer exists")
            return _from_oauth(updated, self.auth_manager.auth_path, credentials.profile, credentials.provider)
        return self.refresh(credentials) if self.is_expired(credentials) else credentials
