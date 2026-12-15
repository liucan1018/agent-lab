"""模型服务凭据：运行时、可选本地凭据库与环境变量解析。"""

from __future__ import annotations

import asyncio
import os
import threading
from collections.abc import Mapping
from typing import TYPE_CHECKING

from pydantic import SecretStr

from .errors import CredentialError

if TYPE_CHECKING:
    from .auth.manager import AuthManager


def _provider_name(provider: str) -> str:
    if not isinstance(provider, str) or not provider.strip():
        raise ValueError("Provider name must be a non-empty string")
    return provider.strip().lower()


def _secret(value: str | SecretStr) -> SecretStr:
    if isinstance(value, SecretStr):
        secret = value
    elif isinstance(value, str):
        secret = SecretStr(value)
    else:
        raise CredentialError("API key must be a string or SecretStr")
    if not secret.get_secret_value().strip():
        raise CredentialError("API key must not be empty")
    return secret


class CredentialManager:
    """按供应商解析运行时密钥、可选本地库和环境变量。"""

    def __init__(self, *, env_vars: Mapping[str, str] | None = None,
                 auth_manager: AuthManager | None = None,
                 profiles: Mapping[str, str] | None = None) -> None:
        self._env_vars = {"openai": "OPENAI_API_KEY", "deepseek": "DEEPSEEK_API_KEY"}
        if env_vars is not None:
            for provider, name in env_vars.items():
                if not isinstance(name, str) or not name.strip():
                    raise ValueError("Environment variable name must be a non-empty string")
                self._env_vars[_provider_name(provider)] = name
        self._keys: dict[str, SecretStr] = {}
        self._lock = threading.RLock()
        self._auth_manager = auth_manager
        self._profiles: dict[str, str] = {}
        if profiles and auth_manager is None:
            raise ValueError("profiles requires an auth_manager")
        if profiles:
            for provider, profile in profiles.items():
                if not isinstance(profile, str) or not profile.strip():
                    raise ValueError("Profile name must be a non-empty string")
                self._profiles[_provider_name(provider)] = profile.strip()

    @property
    def has_persistent_store(self) -> bool:
        return self._auth_manager is not None

    def set(self, provider: str, api_key: str | SecretStr) -> None:
        """设置或替换当前管理器中的运行时密钥。"""
        with self._lock:
            self._keys[_provider_name(provider)] = _secret(api_key)

    def remove(self, provider: str) -> bool:
        """移除当前管理器中的运行时密钥，保留环境变量。"""
        with self._lock:
            return self._keys.pop(_provider_name(provider), None) is not None

    def clear(self) -> None:
        """清空运行时密钥，保留环境变量。"""
        with self._lock:
            self._keys.clear()

    def resolve(self, provider: str, *, api_key: str | SecretStr | None = None,
                base_url: str | None = None) -> SecretStr | None:
        """按显式密钥、运行时密钥、本地库、环境变量的顺序解析。"""
        name = _provider_name(provider)
        if api_key is not None:
            return _secret(api_key)
        with self._lock:
            if name in self._keys:
                return self._keys[name]
        if self._auth_manager is not None:
            profile = self._profiles.get(name)
            token = self._auth_manager.resolve_token(name, profile, base_url=base_url)
            if token is not None:
                return _secret(token)
            if profile is not None:
                raise CredentialError(f"Credential profile {profile!r} not found for {name}")
        env_name = self._env_vars.get(name)
        value = os.environ.get(env_name) if env_name is not None else None
        return _secret(value) if value is not None else None

    def require(self, provider: str, *, api_key: str | SecretStr | None = None,
                base_url: str | None = None) -> SecretStr:
        """解析密钥，缺失时抛出不含密钥值的异常。"""
        name = _provider_name(provider)
        secret = self.resolve(name, api_key=api_key, base_url=base_url)
        if secret is None:
            env_name = self._env_vars.get(name)
            hint = f" or {env_name}" if env_name else ""
            raise CredentialError(f"Set Config.api_key, a runtime key{hint} for {name}")
        return secret

    async def arequire(self, provider: str, *, api_key: str | SecretStr | None = None,
                       base_url: str | None = None) -> SecretStr:
        """异步解析，避免本地文件、命令或 OAuth 刷新阻塞事件循环。"""
        return await asyncio.to_thread(self.require, provider, api_key=api_key, base_url=base_url)
