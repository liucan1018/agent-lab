"""模型请求和工具调用共用的协作式取消信号。"""

from __future__ import annotations

import contextlib
from collections.abc import Callable


class CancellationToken:
    """记录取消状态，并通知已注册的回调。"""

    def __init__(self) -> None:
        self._cancelled: bool = False
        self._callbacks: list[Callable[[], None]] = []

    def is_cancelled(self) -> bool:
        return self._cancelled

    def cancel(self) -> None:
        self._cancelled = True
        for cb in list(self._callbacks):
            with contextlib.suppress(Exception):
                cb()

    def add_callback(self, cb: Callable[[], None]) -> None:
        """若已取消，注册时立即执行回调。"""
        if self._cancelled:
            with contextlib.suppress(Exception):
                cb()
        else:
            self._callbacks.append(cb)

    @property
    def cancelled(self) -> bool:
        return self._cancelled


__all__ = ["CancellationToken"]
