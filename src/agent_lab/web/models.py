"""Web 模型目录。任务通过上下文绑定固定版本，切换选择不影响正在运行的 Agent。"""

from __future__ import annotations

import asyncio
import json
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import httpx
from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from core.retry import is_retryable_error
from llm.auth._storage import atomic_write_text
from llm.client import LLM
from llm.config import Config
from llm.events import StreamDoneEvent, StreamErrorEvent, StreamEvent
from llm.models import Message

from ..app import DEFAULT_MODELS, CodingAssistantConfig
from . import vault

ENDPOINTS = {"deepseek": "https://api.deepseek.com", "openai": "https://api.openai.com/v1"}


class ModelForm(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    name: str = Field(min_length=1, max_length=80)
    provider: Literal["deepseek", "openai"]
    model: str = Field(min_length=1, max_length=160)
    base_url: str = Field(default="", max_length=512)
    source: Literal["environment", "memory", "system"]
    api_key: SecretStr | None = Field(default=None, exclude=True)
    confirmed_host: str = ""
    id: str | None = None
    version: str | None = None


class Profile(BaseModel):
    id: str
    version: str
    name: str
    provider: str
    model: str
    base_url: str
    source: str
    encrypted: str = Field(default="", repr=False)
    key: SecretStr | None = Field(default=None, exclude=True)
    result: dict[str, Any] | None = Field(default=None, exclude=True)

    @property
    def binding(self) -> str:
        return f"{self.id}|{self.provider}|{self.base_url}"

    def public(self) -> dict[str, Any]:
        return {
            **self.model_dump(exclude={"encrypted"}),
            "configured": bool(self.key),
            "masked": "••••••••" if self.key else "",
            "result": self.result,
        }


def endpoint(raw: str) -> str:
    try:
        url = httpx.URL(raw)
    except (httpx.InvalidURL, ValueError):
        raise HTTPException(422, "端点地址无效") from None
    if (
        not url.host
        or url.userinfo
        or url.query
        or url.fragment
        or "\\" in raw
        or (url.scheme != "https" and not (url.scheme == "http" and url.host in {"127.0.0.1", "localhost", "::1"}))
    ):
        raise HTTPException(422, "请使用 HTTPS 端点或本机 HTTP 地址，不含账号、查询参数和片段")
    return str(url).rstrip("/")


def failure(exc: Exception | None) -> str:
    status = getattr(exc, "status_code", None)
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
    if status in (401, 403):
        return "鉴权失败，请检查密钥来源、目标主机与模型权限"
    if status == 429:
        return "请求受限，请稍后重试或检查可用额度"
    if isinstance(exc, (TimeoutError, httpx.TimeoutException)):
        return "连接超时，请检查网络后重试"
    if status in (400, 404, 422):
        return "请检查模型名、端点路径和请求格式"
    return "模型请求失败，请检查服务状态、网络和端点地址"


class WebModels:
    supports_retry_override = True

    def __init__(self, cfg: CodingAssistantConfig, path: Path):
        self.path = path
        self.temperature, self.max_tokens = cfg.temperature, cfg.max_tokens
        self.keys: dict[str, SecretStr | None] = {}
        self.profiles: dict[str, Profile] = {}
        self.selected: str | None = None
        self.refs: dict[str, set[str]] = {}
        self.probes: dict[str, asyncio.Task[None]] = {}
        self.client: ContextVar[LLM] = ContextVar("web_model")
        self.defaults = {}
        for provider, default in ENDPOINTS.items():
            preferred = provider == cfg.provider
            raw = (cfg.api_key if preferred else None) or os.getenv(provider.upper() + "_API_KEY")
            self.keys[provider] = SecretStr(raw.strip()) if raw and raw.strip() else None
            url = (cfg.base_url if preferred else None) or os.getenv(provider.upper() + "_BASE_URL") or default
            model = (
                (cfg.model if preferred else None) or os.getenv(provider.upper() + "_MODEL") or DEFAULT_MODELS[provider]
            )
            try:
                resolved = endpoint(url)
            except HTTPException as exc:
                raise ValueError(f"{provider} 端点无效，请检查 --base-url 或环境变量") from exc
            self.defaults[provider] = {"model": model, "base_url": resolved, "available": bool(self.keys[provider])}
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            for record in data["profiles"]:
                p = Profile.model_validate(record)
                if p.source == "environment" and p.base_url == self.defaults[p.provider]["base_url"]:
                    p.key = self.keys[p.provider]
                elif p.source == "system":
                    try:
                        p.key = vault.recover(p.encrypted, p.binding)
                    except (OSError, ValueError):
                        p.key = None
                self.profiles[p.id] = p
            self.selected = data["selected"]
        elif self.keys[cfg.provider]:
            default = self.defaults[cfg.provider]
            p = Profile(
                id=uuid4().hex,
                version=uuid4().hex,
                name=default["model"],
                provider=cfg.provider,
                model=default["model"],
                base_url=default["base_url"],
                source="environment",
                key=self.keys[cfg.provider],
            )
            self.profiles[p.id] = p
            self.selected = p.id

    @property
    def current(self) -> Profile | None:
        return self.profiles.get(self.selected or "")

    def get(self, mid: str, version: str | None) -> Profile:
        p = self.profiles.get(mid)
        if not p or p.version != version:
            raise HTTPException(409, "配置已变更，请重新打开模型设置")
        return p

    def catalog(self) -> dict[str, Any]:
        return {
            "selected": self.selected,
            "system": vault.AVAILABLE,
            "defaults": self.defaults,
            "profiles": [
                {**p.public(), "references": sorted(self.refs.get(p.id, set())), "testing": p.id in self.probes}
                for p in self.profiles.values()
            ],
        }

    def commit(self, profiles: dict[str, Profile], selected: str | None) -> None:
        data = {"profiles": [p.model_dump() for p in profiles.values()], "selected": selected}
        try:
            atomic_write_text(self.path, json.dumps(data, ensure_ascii=False))
        except OSError:
            raise HTTPException(503, "无法保存配置，请检查设置目录的权限和剩余空间") from None
        self.profiles, self.selected = profiles, selected

    def save(self, form: ModelForm) -> None:
        old = self.get(form.id, form.version) if form.id else None
        provider = form.provider
        url = endpoint(form.base_url or self.defaults[provider]["base_url"])
        same = old and old.base_url == url and old.provider == provider and old.source == form.source
        host = httpx.URL(url).netloc.decode()
        if (not same and url != ENDPOINTS[provider] or old and old.base_url != url) and form.confirmed_host != host:
            raise HTTPException(422, "请重新选择凭据并确认目标主机")
        p = Profile(
            **form.model_dump(exclude={"id", "version", "confirmed_host", "base_url"}),
            id=old.id if old else uuid4().hex,
            version=uuid4().hex,
            base_url=url,
        )
        if form.source == "environment":
            if url != self.defaults[provider]["base_url"]:
                raise HTTPException(422, "环境凭据仅限服务启动时绑定的端点，请改用新密钥")
            p.key = self.keys[provider]
        elif form.api_key and form.api_key.get_secret_value().strip():
            p.key = SecretStr(form.api_key.get_secret_value().strip())
        elif same and old:
            p.key = old.key
        if not p.key:
            raise HTTPException(422, "没有可用凭据，请配置环境变量或重新输入密钥")
        if p.source == "system":
            try:
                p.encrypted = vault.protect(p.key, p.binding)
            except OSError:
                raise HTTPException(503, "系统凭据保护不可用，请选择环境变量或仅本次服务使用") from None
        if old and same and old.model == p.model and old.key == p.key:
            p.result = old.result
        self.commit({**self.profiles, p.id: p}, p.id)
        self.cancel(p.id)

    def delete(self, mid: str, version: str) -> None:
        self.get(mid, version)
        if self.refs.get(mid):
            raise HTTPException(409, "有任务仍在使用此模型，结束后再删除")
        self.commit(
            {k: v for k, v in self.profiles.items() if k != mid}, None if mid == self.selected else self.selected
        )
        self.cancel(mid)

    def cancel(self, mid: str) -> None:
        task = self.probes.pop(mid, None)
        if task:
            task.cancel()

    async def test(self, p: Profile) -> None:
        if not p.key:
            raise HTTPException(409, "请先设置密钥")
        if p.id in self.probes:
            raise HTTPException(409, "此配置正在测试中")
        key = p.key

        async def probe() -> None:
            started = time.monotonic()
            try:
                async with asyncio.timeout(15), httpx.AsyncClient(timeout=15, follow_redirects=False) as client:
                    limit = "max_tokens" if p.provider == "deepseek" else "max_completion_tokens"
                    response = await client.post(
                        p.base_url + "/chat/completions",
                        headers={"Authorization": "Bearer " + key.get_secret_value()},
                        json={"model": p.model, "messages": [{"role": "user", "content": "Hi"}], limit: 1},
                    )
                    response.raise_for_status()
                    if not isinstance(response.json()["choices"][0]["message"], dict):
                        raise ValueError
                ok, message = True, "测试成功"
            except Exception as exc:
                ok, message = False, failure(exc)
            p.result = {
                "ok": ok,
                "message": message,
                "at": time.time(),
                "ms": round((time.monotonic() - started) * 1000),
            }

        task = self.probes[p.id] = asyncio.create_task(probe())
        try:
            await task
        except asyncio.CancelledError:
            if self.probes.get(p.id) is task:
                raise
        finally:
            if self.probes.get(p.id) is task:
                del self.probes[p.id]

    def capture(self, reference: str) -> Profile:
        p = self.current
        if not p or not p.key:
            raise HTTPException(409, "尚未配置模型，请先设置密钥")
        self.refs.setdefault(p.id, set()).add(reference)
        return p

    @asynccontextmanager
    async def bind(self, p: Profile, reference: str) -> AsyncIterator[None]:
        try:
            config = Config(
                provider=p.provider,
                model=p.model,
                base_url=p.base_url,
                api_key=p.key,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            async with LLM(config) as client:
                token = self.client.set(client)
                try:
                    yield
                finally:
                    self.client.reset(token)
        finally:
            self.refs[p.id].discard(reference)

    async def achat(self, **kwargs: Any) -> Any:
        try:
            return await self.client.get().achat(**kwargs)
        except Exception as exc:
            raise RuntimeError(failure(exc)) from None

    async def astream_events(self, **kwargs: Any) -> AsyncIterator[StreamEvent]:
        client = self.client.get()
        async for event in client.astream_events(**kwargs):
            if isinstance(event, StreamDoneEvent):
                event.message.metadata = {**(event.message.metadata or {}), "model": client.model}
            elif isinstance(event, StreamErrorEvent) and event.stop_reason != "cancelled":
                message = failure(event.exc)
                retry = (
                    RuntimeError("Network error · " + message) if event.exc and is_retryable_error(event.exc) else None
                )
                yield StreamErrorEvent(
                    Message(
                        role="assistant",
                        content=message,
                        metadata={"stop_reason": "provider_error", "model": client.model},
                    ),
                    exc=retry,
                )
                return
            yield event
