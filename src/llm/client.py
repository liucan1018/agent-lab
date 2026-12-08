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
    """统一 LLM 客户端门面：严格接收强类型 Config 配置，多态路由至具体 Provider。"""

    def __init__(
        self,
        config: Config,
        *,
        credentials: CredentialManager | None = None,
    ) -> None:
        """标准工程构造：严格接收 Config 实例，可选注入 CredentialManager。"""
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
        """释放底层 Provider 同步连接池资源。"""
        self._provider.close()

    async def aclose(self) -> None:
        """释放底层 Provider 异步连接池资源。"""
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
        """底层 Provider 是否支持按次覆盖传输层 max_retries（供上层重试策略单点接管）。"""
        return bool(getattr(self._provider, "supports_retry_override", False))

    @property
    def model(self) -> str:
        """当前配置的模型名。"""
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
        """同步对话：完整历史 + 可选工具。"""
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
        """同步流式。"""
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
        """异步对话。"""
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
        """异步流式。调用方直接 `async for chunk in llm.achat_stream(...)` 迭代，不 await。"""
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
        """异步高阶流式事件流：直接产出 StreamStartEvent/TextDeltaEvent/StreamDoneEvent/StreamErrorEvent。"""
        inner = self._provider.astream_events(
            messages, model=model or self.model, tools=tools, signal=signal, **kwargs
        )
        try:
            async for ev in inner:
                yield ev
        finally:
            await _aclose_async_iterator(inner)
