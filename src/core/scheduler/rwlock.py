"""同一事件循环内按入队顺序分配工具注册表的读写权限。"""

import asyncio
from collections import deque
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager


class AsyncRWLock:
    def __init__(self, limit: int):
        if not isinstance(limit, int) or limit < 1:
            raise ValueError("max_concurrency must be a positive integer")
        self.limit = limit
        self._readers = 0
        self._writer = False
        self._queue: deque[asyncio.Event] = deque()

    def _wake_head(self) -> None:
        if self._queue:
            self._queue[0].set()

    @asynccontextmanager
    async def hold(
        self, shared: bool, cancelled: Callable[[], bool] | None = None
    ) -> AsyncIterator[bool]:
        # 只有队首可以进入，排队的写请求不会被后来的读请求抢先。
        ticket = asyncio.Event()
        self._queue.append(ticket)
        acquired = False
        try:
            while not (cancelled and cancelled()):
                if self._queue[0] is ticket and not self._writer:
                    if shared and self._readers < self.limit:
                        self._readers += 1
                        acquired = True
                        break
                    if not shared and not self._readers:
                        self._writer = acquired = True
                        break
                ticket.clear()
                if cancelled is None:
                    await ticket.wait()
                else:
                    try:
                        async with asyncio.timeout(0.05):
                            await ticket.wait()
                    except TimeoutError:
                        pass
        finally:
            self._queue.remove(ticket)
            self._wake_head()

        try:
            yield acquired
        finally:
            if acquired:
                if shared:
                    self._readers -= 1
                else:
                    self._writer = False
                self._wake_head()
