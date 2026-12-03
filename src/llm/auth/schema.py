"""可持久化的 API Key 与 Google OAuth 凭据模型。"""

from __future__ import annotations

import time
from enum import Enum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_serializer

from ._key_sources import resolve_api_key


class CredentialType(str, Enum):
    API_KEY = "api_key"
    OAUTH = "oauth"


class ApiKeyCredential(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["api_key"] = "api_key"
    key: SecretStr
    base_url: str | None = None
    env: dict[str, str] = Field(default_factory=dict, repr=False)

    @field_serializer("key")
    def _serialize_key(self, value: SecretStr, info):
        return value.get_secret_value() if (info.context or {}).get("persist_secrets") else "**********"

    @field_serializer("env")
    def _serialize_env(self, value: dict[str, str], info):
        if (info.context or {}).get("persist_secrets"):
            return value
        return {key: "**********" for key in value}

    def resolve_key(self, *, allow_command: bool = False, timeout: float = 10.0) -> str:
        return resolve_api_key(self.key.get_secret_value(), allow_command=allow_command, timeout=timeout)


class OAuthCredential(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["oauth"] = "oauth"
    access: SecretStr
    refresh: SecretStr
    expires: int = 0  # Unix milliseconds; <= 0 means expiration is not tracked.
    project_id: str = "aicode-consumers"
    email: str | None = None
    client_id: str | None = None
    client_secret: SecretStr | None = None
    base_url: str | None = None

    @field_serializer("access", "refresh", "client_secret")
    def _serialize_secret(self, value: SecretStr | None, info):
        if value is None:
            return None
        return value.get_secret_value() if (info.context or {}).get("persist_secrets") else "**********"

    def is_expired(self, buffer_ms: int = 300_000) -> bool:
        return self.expires > 0 and self.expires <= int(time.time() * 1000) + buffer_ms


Credential = Annotated[ApiKeyCredential | OAuthCredential, Field(discriminator="type")]


class AuthStore(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: int = 1
    active_profiles: dict[str, str] = Field(default_factory=dict)
    providers: dict[str, dict[str, Credential]] = Field(default_factory=dict)
