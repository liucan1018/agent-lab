"""单个会话的 SSE 回放窗口。发布与订阅均在同一 asyncio 事件循环中运行。"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from typing import Any

MAX_EVENT_HISTORY = 2000
Event = dict[str, Any]


@dataclass(eq=False)
class _Reader:
    ready: asyncio.Event = field(default_factory=asyncio.Event)
    end_seq: int | None = None


class SessionEventStream:
    """共享有界历史。订阅者仅保存游标与唤醒信号，不积压独立的事件副本。"""

    def __init__(self, capacity: int = MAX_EVENT_HISTORY) -> None:
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self._history: deque[Event] = deque(maxlen=capacity)
        self._readers: set[_Reader] = set()
        self.seq = 0
        self.run_start_seq = 0
        self._persisted_seq = 0

    @property
    def has_subscribers(self) -> bool:
        return bool(self._readers)

    @property
    def _oldest_cursor(self) -> int:
        return self.seq - len(self._history)

    @property
    def snapshot_cursor(self) -> int:
        # 快照中的消息已持久化。若其后的增量已被淘汰，从尚可回放的窗口起点续订。
        return max(self._persisted_seq, self._oldest_cursor)

    def publish(self, event: Event, *, project_id: str, session_id: str, task_id: str | None) -> Event:
        self.seq += 1
        if event.get("type") == "message_end":
            self._persisted_seq = self.seq
        enriched = {**event, "project_id": project_id, "session_id": session_id, "seq": self.seq}
        if task_id:
            enriched.setdefault("task_id", task_id)
        self._history.append(enriched)
        for reader in self._readers:
            reader.ready.set()
        return enriched

    def close_run(self) -> None:
        # 固定结束位置，让慢订阅者读完本轮尾部，避免混入下一项排队任务。
        for reader in self._readers:
            reader.end_seq = self.seq
            reader.ready.set()
        self._readers.clear()

    async def subscribe(
        self,
        *,
        project_id: str,
        session_id: str,
        task_id: str | None,
        running: bool,
        after_seq: int = 0,
        expected_task_id: str | None = None,
    ) -> AsyncGenerator[Event]:
        def resync(reason: str) -> Event:
            return {
                "type": "resync_required",
                "timestamp": time.time(),
                "project_id": project_id,
                "session_id": session_id,
                "task_id": task_id,
                "data": {
                    "reason": reason,
                    "current_task_id": task_id,
                    "current_seq": self.seq,
                    "earliest_seq": self._oldest_cursor + 1,
                    "running": reader.end_seq is None,
                },
            }

        reader = _Reader(end_seq=None if running else self.seq)
        if expected_task_id and task_id and expected_task_id != task_id:
            yield resync("task_changed")
            return
        if after_seq > self.seq:
            yield resync("seq_reset")
            return

        cursor = after_seq
        if after_seq == 0 and expected_task_id is None:
            cursor = self.run_start_seq
        if running:
            self._readers.add(reader)
        try:
            while reader.end_seq is None or cursor < reader.end_seq:
                if cursor < self._oldest_cursor:
                    yield resync("window_exceeded")
                    return
                if cursor < self.seq:
                    event = self._history[cursor - self._oldest_cursor]
                    cursor += 1
                    yield event
                else:
                    # 检查游标和清除信号之间没有 await，不会丢失唤醒。
                    reader.ready.clear()
                    await reader.ready.wait()
        finally:
            self._readers.discard(reader)
