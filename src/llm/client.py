from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from typing import Any

from .config import Config
from .credentials import CredentialManager
from .events import StreamEvent
from .models import (
    Message,
    Response,
    StreamChunk,
)
from .provider import Provider, _aclose_async_iterator
from .providers.registry import PROVIDER_REGISTRY


class LLM:
    """根据配置选择模型供应商，对外提供统一的对话和流式接口。"""

    def __init__(
        self,
        config: Config,
        *,
        credentials: CredentialManager | None = None,
    ) -> None:
        """未注入凭据管理器时，调用方必须在配置中显式提供密钥。"""
        if not isinstance(config, Config):  # pyright: ignore[reportUnreachable]
            raise TypeError(
                f"LLM expects a Config instance, got {type(config).__name__}"
            )  # pyright: ignore[reportUnreachable]
        if config.provider not in PROVIDER_REGISTRY:
            raise ValueError(
                f"Unknown provider '{config.provider}'. Available: {', '.join(sorted(PROVIDER_REGISTRY))}"
            )
        if credentials is None and (
            not config.api_key or not config.api_key.get_secret_value().strip()
        ):
            raise ValueError(f"No API key for provider: {config.provider}")
        provider_cls = PROVIDER_REGISTRY[config.provider]
        if credentials is not None:
            self._provider: Provider = provider_cls(config, credentials=credentials)
        else:
            self._provider = provider_cls(config)
        self.config = config

    def close(self) -> None:
        self._provider.close()

    async def aclose(self) -> None:
        await self._provider.aclose()

    def __enter__(self) -> LLM:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    async def __aenter__(self) -> LLM:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.aclose()

    @property
    def supports_retry_override(self) -> bool:
        """是否支持逐次覆盖传输层重试次数，供上层接管重试。"""
        return bool(getattr(self._provider, "supports_retry_override", False))

    @property
    def model(self) -> str:
        if not self.config.model:
            raise ValueError("No model specified. Pass model=... or set Config.model.")
        return self.config.model

    def chat(
        self,
        messages: list[Message],
        *,
        tools: list[dict] | None = None,
        model: str | None = None,
        **kwargs: Any,
    ) -> Response:
        return self._provider.chat(
            messages, model=model or self.model, tools=tools, **kwargs
        )

    def stream(
        self,
        messages: list[Message],
        *,
        tools: list[dict] | None = None,
        model: str | None = None,
        **kwargs: Any,
    ) -> Iterator[StreamChunk]:
        return self._provider.stream(
            messages, model=model or self.model, tools=tools, **kwargs
        )

    async def achat(
        self,
        messages: list[Message],
        *,
        tools: list[dict] | None = None,
        model: str | None = None,
        **kwargs: Any,
    ) -> Response:
        return await self._provider.achat(
            messages, model=model or self.model, tools=tools, **kwargs
        )

    async def achat_stream(
        self,
        messages: list[Message],
        *,
        tools: list[dict] | None = None,
        model: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamChunk]:
        """直接用 async for 迭代返回的异步流，无需先调用 await。"""
        inner = self._provider.achat_stream(
            messages, model=model or self.model, tools=tools, **kwargs
        )
        try:
            async for chunk in inner:
                yield chunk
        finally:
            await _aclose_async_iterator(inner)

    async def astream_events(
        self,
        messages: list[Message],
        *,
        tools: list[dict] | None = None,
        model: str | None = None,
        signal: Any | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        """依次返回流式事件，以完成或错误事件结束。"""
        inner = self._provider.astream_events(
            messages, model=model or self.model, tools=tools, signal=signal, **kwargs
        )
        try:
            async for ev in inner:
                yield ev
        finally:
            await _aclose_async_iterator(inner)
