"""定义模型供应商的公共接口，由各适配器负责协议转换。"""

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
    """提供同步与异步对话接口，支持通过上下文管理器关闭客户端。"""

    def close(self) -> None:
        """释放同步资源，默认无需清理。"""

    async def aclose(self) -> None:
        """释放异步资源，默认无需清理。"""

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
        """从模型配置构建适配器，可注入凭据管理器。"""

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
        """逐块返回统一增量，迭代结束后由 StreamAccumulator 组装完整响应。"""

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
        """返回异步增量流。finish_reason 之后仍可能收到 usage。"""
        yield StreamChunk(
            content=""
        )  # 保留 yield，使抽象方法与子类具有相同的异步生成器签名。

    async def astream_events(
        self,
        messages: list[Message],
        *,
        model: str,
        tools: list[dict] | None = None,
        signal: Any | None = None,
        **kwargs,
    ) -> AsyncIterator[StreamEvent]:
        """将原始响应流聚合为消息事件，退出迭代时关闭事件流。"""
        from .stream import StreamAccumulator

        acc = StreamAccumulator(model=model)
        events = acc.stream(
            self.achat_stream(messages, model=model, tools=tools, **kwargs),
            signal=signal,
        )
        try:
            async for ev in events:
                yield ev
        finally:
            await _aclose_async_iterator(events)
