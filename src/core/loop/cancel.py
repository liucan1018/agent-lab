"""协作式取消令牌，供宿主在流式或批处理过程中安全请求中断。"""

from __future__ import annotations

import contextlib
from collections.abc import Callable


class CancellationToken:
    """协作式取消令牌，供宿主在流式过程中从外部主动请求安全中断。"""

    def __init__(self) -> None:
        self._cancelled: bool = False
        self._callbacks: list[Callable[[], None]] = []

    def is_cancelled(self) -> bool:
        """检查是否已请求取消。"""
        return self._cancelled

    def cancel(self) -> None:
        """触发协作式取消。"""
        self._cancelled = True
        for cb in list(self._callbacks):
            with contextlib.suppress(Exception):
                cb()

    def add_callback(self, cb: Callable[[], None]) -> None:
        """注册取消时的回调函数。若已处于取消态，立即同步执行。"""
        if self._cancelled:
            with contextlib.suppress(Exception):
                cb()
        else:
            self._callbacks.append(cb)

    @property
    def cancelled(self) -> bool:
        """取消状态属性访问捷径。"""
        return self._cancelled


__all__ = ["CancellationToken"]
