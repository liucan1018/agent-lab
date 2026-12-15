"""同一进程内，按工作区协调不同事件循环中的工具调用。"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from concurrent.futures import Future
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from weakref import WeakValueDictionary


@dataclass(frozen=True)
class Access:
    shared: bool
    path: Path | None = None

    def conflicts(self, other: Access) -> bool:
        if self.shared and other.shared:
            return False
        a, b = self.path, other.path
        return a is None or b is None or a.is_relative_to(b) or b.is_relative_to(a)


@dataclass(eq=False)
class Lease:
    access: Access
    name: str
    worker: Future[None] | None = None

    def detach(self, worker: Future[None]) -> None:
        self.worker = worker


_pool: WeakValueDictionary[Path, WorkspaceLockManager] = WeakValueDictionary()
_pool_guard = Lock()


class WorkspaceLockManager:
    @classmethod
    def for_workspace(cls, root: str | Path) -> WorkspaceLockManager:
        key = Path(root).resolve()
        with _pool_guard:
            manager = _pool.get(key)
            if manager is None:
                manager = cls()
                _pool[key] = manager
            return manager

    def __init__(self):
        self._guard = Lock()
        self._queue: dict[Lease, None] = {}
        self._unfinished_writes: set[Lease] = set()
        self._unfinished_reads: set[Lease] = set()
        self._changed: Future[None] = Future()

    def _blocked(self, ticket: Lease) -> bool:
        # 只排在有冲突的请求之后，访问无关路径的请求可以先执行。
        for earlier in self._queue:
            if earlier is ticket:
                return False
            if earlier.access.conflicts(ticket.access):
                return True
        raise RuntimeError("Missing workspace lease")

    def _finish(self, ticket: Lease) -> None:
        worker = ticket.worker
        pending = self._unfinished_reads if ticket.access.shared else self._unfinished_writes
        with self._guard:
            del self._queue[ticket]
            if worker is not None:
                # 协程退出时同步线程可能仍在读写，线程结束前需拒绝冲突的调用。
                pending.add(ticket)
            changed, self._changed = self._changed, Future()
        if worker is not None:
            # 已完成的任务会同步触发回调，必须在锁外注册，避免重复获取同一把锁。
            def release(_: Future[None]) -> None:
                with self._guard:
                    pending.discard(ticket)

            worker.add_done_callback(release)
        changed.set_result(None)

    @asynccontextmanager
    async def hold(
        self, access: Access, name: str, cancelled: Callable[[], bool] | None
    ) -> AsyncIterator[Lease | str]:
        ticket = Lease(access, name)
        with self._guard:
            self._queue[ticket] = None
        try:
            while True:
                if cancelled and cancelled():
                    yield "Tool call interrupted by user"
                    return
                with self._guard:
                    blocker = next(
                        (t for t in self._unfinished_writes | self._unfinished_reads
                         if t.worker is not None and not t.worker.done()
                         and t.access.conflicts(access)), None
                    )
                    if blocker or not self._blocked(ticket):
                        break
                    changed = self._changed
                wake = asyncio.wrap_future(changed)
                while not wake.done():
                    if cancelled and cancelled():
                        yield "Tool call interrupted by user"
                        return
                    await asyncio.wait([wake], timeout=0.05 if cancelled else None)
            yield f"Tool '{blocker.name}' is still running" if blocker else ticket
        finally:
            self._finish(ticket)
