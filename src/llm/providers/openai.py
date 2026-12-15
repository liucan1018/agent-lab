"""OpenAI Chat Completions 适配器。"""

from __future__ import annotations

import asyncio
import contextlib
import os
from collections.abc import AsyncIterator, Iterator, Mapping
from typing import Any, TypeVar

from openai import AsyncOpenAI, OpenAI

from ..config import Config
from ..credentials import CredentialManager
from ..models import Message, Response, StreamChunk, ToolCall, ToolCallDelta
from ..provider import Provider
from ._chat_completions import message_to_wire as _message_to_wire

_Client = TypeVar("_Client", OpenAI, AsyncOpenAI)


def _reject_legacy_function_call(message: Any, finish_reason: str | None) -> None:
    if getattr(message, "function_call", None) is not None or finish_reason == "function_call":
        raise ValueError("Received a legacy function_call response; use tools and tool_calls")


def _to_mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if hasattr(value, "__dict__"):
        return vars(value)
    return {}


def _usage(value: Any) -> dict[str, int] | None:
    if value is None:
        return None
    # 缓存命中量已包含在 prompt_tokens 中，保留供应商返回的输入总量。
    data = _to_mapping(value)
    result = {key: val for key, val in data.items() if type(val) is int}
    details = data.get("prompt_tokens_details")
    if details is not None and not isinstance(details, dict):
        details = _to_mapping(details)
    cached = details.get("cached_tokens") if isinstance(details, dict) else None
    if type(cached) is not int:
        cached = data.get("prompt_cache_hit_tokens")
    if type(cached) is int:
        result["cache_read_tokens"] = cached
    return result


def _response(completion: Any) -> Response:
    if len(completion.choices) != 1:
        raise ValueError("Expected exactly one chat completion choice")
    choice = completion.choices[0]
    message = choice.message
    _reject_legacy_function_call(message, choice.finish_reason)
    calls = [ToolCall.model_validate(call.model_dump()) for call in (message.tool_calls or [])]
    return Response(
        content=message.content,
        model=completion.model,
        tool_calls=calls or None,
        reasoning_content=getattr(message, "reasoning_content", None),
        refusal=getattr(message, "refusal", None),
        usage=_usage(completion.usage),
        finish_reason=choice.finish_reason,
    )


def _stream_chunk(chunk: Any) -> StreamChunk:
    """逐帧转换 SDK 数据，保留仅含用量的帧以及尚未拼完的工具参数。"""
    usage = _usage(chunk.usage)
    if not chunk.choices:
        return StreamChunk(content="", model=chunk.model, usage=usage)
    if len(chunk.choices) != 1 or chunk.choices[0].index not in (0, None):
        raise ValueError("Expected exactly one chat completion choice")
    choice = chunk.choices[0]
    delta = choice.delta
    _reject_legacy_function_call(delta, choice.finish_reason)
    metadata = {}
    for field in ("reasoning_content", "refusal"):
        value = getattr(delta, field, None)
        if value is not None:
            metadata[field] = value
    calls = [
        ToolCallDelta(
            index=item.index,
            id=item.id,
            name=item.function.name if item.function else None,
            arguments=item.function.arguments if item.function else None,
        )
        for item in delta.tool_calls or []
    ]
    return StreamChunk(
        content=delta.content or "",
        model=chunk.model,
        metadata=metadata or None,
        tool_call_deltas=calls or None,
        finish_reason=choice.finish_reason,
        usage=usage,
    )


class OpenAIProvider(Provider):
    """每次请求只支持一个候选回复。

    未注入的客户端按需创建。close 和 aclose 也会关闭调用方注入的对应客户端。
    """

    _message_to_wire = staticmethod(_message_to_wire)
    _credential_provider = "openai"
    _require_api_key = False
    _inherit_openai_headers = True
    supports_retry_override = True

    def __init__(self, config: Config, *, client: OpenAI | None = None,
                 async_client: AsyncOpenAI | None = None,
                 credentials: CredentialManager | None = None):
        self.config = config
        self._credentials = credentials if credentials is not None else CredentialManager()
        self._strict_credentials = credentials is not None
        options: dict[str, Any] = {"timeout": config.timeout, "max_retries": config.max_retries}
        if config.base_url is not None:
            options["base_url"] = config.base_url
        self._client_options = options
        self._sync_client = client
        self._async_client = async_client

    def _params(self, messages: list[Message], model: str, tools: list[dict] | None, kwargs: dict[str, Any], *, stream: bool) -> dict[str, Any]:
        if kwargs.get("n", 1) != 1:
            raise ValueError("OpenAIProvider supports only n=1")
        if "stream" in kwargs or "messages" in kwargs:
            raise ValueError("stream and messages are controlled by the provider")
        legacy = {"functions", "function_call"}
        extra_body = kwargs.get("extra_body")
        if legacy.intersection(kwargs) or (isinstance(extra_body, Mapping) and legacy.intersection(extra_body)):
            raise ValueError("Legacy functions and function_call parameters are unsupported; use tools and tool_choice")
        params: dict[str, Any] = {"model": model, "messages": [self._message_to_wire(m) for m in messages]}
        if self.config.max_tokens is not None and "max_tokens" not in kwargs and "max_completion_tokens" not in kwargs:
            params["max_completion_tokens"] = self.config.max_tokens
        if tools is not None:
            params["tools"] = tools
        params.update(kwargs)
        temperature = params.pop("temperature", self.config.temperature)
        if temperature is not None:
            params["temperature"] = temperature
        if stream:
            params["stream"] = True
            if "stream_options" not in params:
                params["stream_options"] = {"include_usage": True}
        return params

    def _client_kwargs(self, *, async_client: bool = False) -> dict[str, Any]:
        options = self._client_options.copy()
        if self._credentials.has_persistent_store and self.config.api_key is None:
            # 固定请求端点，确保逐次解析凭据时校验的地址与 SDK 实际访问的地址一致。
            endpoint = options.get("base_url")
            if endpoint is None:
                endpoint = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
            options["base_url"] = endpoint
            if async_client:
                async def resolve_async_key() -> str:
                    secret = await self._credentials.arequire(self._credential_provider, base_url=endpoint)
                    return secret.get_secret_value()
                options["api_key"] = resolve_async_key
            else:
                def resolve_sync_key() -> str:
                    secret = self._credentials.require(self._credential_provider, base_url=endpoint)
                    return secret.get_secret_value()
                options["api_key"] = resolve_sync_key
            return options
        # 显式注入凭据管理器时由它决定密钥来源，避免 SDK 另行读取环境变量。
        if self._require_api_key or self._strict_credentials:
            api_key = self._credentials.require(self._credential_provider, api_key=self.config.api_key)
        else:
            api_key = self._credentials.resolve(self._credential_provider, api_key=self.config.api_key)
        if api_key is not None:
            options["api_key"] = api_key.get_secret_value()
        return options

    def _new_client(self, factory: type[_Client], *, async_client: bool = False) -> _Client:
        client = factory(**self._client_kwargs(async_client=async_client))
        if not self._inherit_openai_headers:
            # SDK 即使收到显式端点和密钥也会合并环境变量中的请求头，切换供应商时需清除。
            client._custom_headers = {}
            client.organization = None
            client.project = None
        return client

    def _sync(self) -> OpenAI:
        if self._sync_client is None:
            self._sync_client = self._new_client(OpenAI)
        return self._sync_client

    def _async(self) -> AsyncOpenAI:
        if self._async_client is None:
            self._async_client = self._new_client(AsyncOpenAI, async_client=True)
        return self._async_client

    @staticmethod
    def _has_disk_image_assets(messages: list[Message]) -> bool:
        for msg in messages:
            if isinstance(msg.content, list):
                for part in msg.content:
                    if part["type"] == "image" and not part.get("data") and part.get("asset_path"):
                        return True
        return False

    async def _aparams(
        self, messages: list[Message], model: str, tools: list[dict] | None,
        kwargs: dict[str, Any], *, stream: bool
    ) -> dict[str, Any]:
        if self._has_disk_image_assets(messages):
            return await asyncio.to_thread(self._params, messages, model, tools, kwargs, stream=stream)
        return self._params(messages, model, tools, kwargs, stream=stream)

    @staticmethod
    def _pop_max_retries(kwargs: dict[str, Any]) -> tuple[int | None, dict[str, Any]]:
        if "max_retries" not in kwargs:
            return None, kwargs
        remaining = dict(kwargs)
        value = remaining.pop("max_retries")
        if value is None:
            return None, remaining
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError("max_retries must be a non-negative integer")
        return value, remaining

    @staticmethod
    def _client_with_retries(client: Any, max_retries: int | None) -> Any:
        if max_retries is None:
            return client
        with_options = getattr(client, "with_options", None)
        if callable(with_options):
            return with_options(max_retries=max_retries)
        return client

    def chat(self, messages: list[Message], *, model: str, tools: list[dict] | None = None, **kwargs: Any) -> Response:
        max_retries, req_kwargs = self._pop_max_retries(kwargs)
        params = self._params(messages, model, tools, req_kwargs, stream=False)
        client = self._client_with_retries(self._sync(), max_retries)
        result = client.chat.completions.create(**params)
        return _response(result)

    async def achat(self, messages: list[Message], *, model: str, tools: list[dict] | None = None, **kwargs: Any) -> Response:
        max_retries, req_kwargs = self._pop_max_retries(kwargs)
        params = await self._aparams(messages, model, tools, req_kwargs, stream=False)
        client = self._client_with_retries(self._async(), max_retries)
        result = await client.chat.completions.create(**params)
        return _response(result)

    def stream(self, messages: list[Message], *, model: str, tools: list[dict] | None = None, **kwargs: Any) -> Iterator[StreamChunk]:
        max_retries, req_kwargs = self._pop_max_retries(kwargs)
        params = self._params(messages, model, tools, req_kwargs, stream=True)
        client = self._client_with_retries(self._sync(), max_retries)
        stream = client.chat.completions.create(**params)
        try:
            for chunk in stream:
                yield _stream_chunk(chunk)
        finally:
            with contextlib.suppress(Exception):
                stream.close()

    async def achat_stream(self, messages: list[Message], *, model: str, tools: list[dict] | None = None, **kwargs: Any) -> AsyncIterator[StreamChunk]:
        max_retries, req_kwargs = self._pop_max_retries(kwargs)
        params = await self._aparams(messages, model, tools, req_kwargs, stream=True)
        client = self._client_with_retries(self._async(), max_retries)
        stream = await client.chat.completions.create(**params)
        try:
            async for chunk in stream:
                yield _stream_chunk(chunk)
        finally:
            with contextlib.suppress(Exception):
                await stream.close()

    def close(self) -> None:
        if self._sync_client is not None:
            self._sync_client.close()
            self._sync_client = None

    async def aclose(self) -> None:
        if self._async_client is not None:
            await self._async_client.close()
            self._async_client = None
