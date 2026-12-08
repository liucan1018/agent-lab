"""Provider 抽象基类：统一接口，翻译全在子类内部。"""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Iterator
from typing import TYPE_CHECKING, Any

from .config import Config
from .events import StreamEvent
from .models import (
    Message,
    Response,
    StreamChunk,
)

if TYPE_CHECKING:
    from .credentials import CredentialManager


async def _aclose_async_iterator(iterator: AsyncIterator[Any]) -> None:
    """安全关闭底层异步生成器（兼容未实现 aclose 的普通 AsyncIterator）。"""
    close = getattr(iterator, "aclose", None)
    if callable(close):
        result = close()
        if inspect.isawaitable(result):
            await result


class Provider(ABC):
    """各 provider 的统一接口。"""

    def close(self) -> None:
        """释放同步资源；无资源的实现可使用默认行为。"""

    async def aclose(self) -> None:
        """释放异步资源；无资源的实现可使用默认行为。"""

    def __enter__(self) -> Provider:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    async def __aenter__(self) -> Provider:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.aclose()

    @abstractmethod
    def __init__(
        self,
        config: Config,
        *,
        credentials: CredentialManager | None = None,
    ):
        """统一构造契约：所有 provider 都收 Config，可选注入 CredentialManager。"""

    @abstractmethod
    def chat(
        self,
        messages: list[Message],
        *,
        model: str,
        tools: list[dict] | None = None,
        **kwargs,
    ) -> Response:
        """同步对话。"""

    @abstractmethod
    def stream(
        self,
        messages: list[Message],
        *,
        model: str,
        tools: list[dict] | None = None,
        **kwargs,
    ) -> Iterator[StreamChunk]:
        """同步流式。"""

    @abstractmethod
    async def achat(
        self,
        messages: list[Message],
        *,
        model: str,
        tools: list[dict] | None = None,
        **kwargs,
    ) -> Response:
        """异步对话。"""

    @abstractmethod
    async def achat_stream(
        self,
        messages: list[Message],
        *,
        model: str,
        tools: list[dict] | None = None,
        **kwargs,
    ) -> AsyncIterator[StreamChunk]:
        """异步流式。"""
        yield StreamChunk(
            content=""
        )  # 抽象标记：子类必须实现为异步生成器（基类永不执行）

    async def astream_events(
        self,
        messages: list[Message],
        *,
        model: str,
        tools: list[dict] | None = None,
        signal: Any | None = None,
        **kwargs,
    ) -> AsyncIterator[StreamEvent]:
        """异步高阶流式事件流（对标 Tau stream_response）。

        默认实现：使用 StreamAccumulator 包装底层 achat_stream 原始流。
        """
        from .stream import StreamAccumulator

        acc = StreamAccumulator()
        events = acc.stream(
            self.achat_stream(messages, model=model, tools=tools, **kwargs),
            signal=signal,
        )
        try:
            async for ev in events:
                yield ev
        finally:
            await _aclose_async_iterator(events)
