"""运行时依赖的模型客户端和上下文管理接口。"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any, Protocol, runtime_checkable

from llm.models import Message, Response, StreamChunk


@runtime_checkable
class LLMProtocol(Protocol):
    """模型客户端需支持异步流式请求和单次请求。"""

    async def achat(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> Response: ...

    def achat_stream(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamChunk]: ...

    def astream_events(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> Any: ...


@runtime_checkable
class ContextManagerProtocol(Protocol):
    """上下文压缩与视图管理协议。"""

    pending_compaction: Any

    async def prepare(self, messages: list[Message]) -> list[Message]: ...

    def record_usage(self, usage: dict[str, Any]) -> None: ...


__all__ = [
    "LLMProtocol",
    "ContextManagerProtocol",
]
