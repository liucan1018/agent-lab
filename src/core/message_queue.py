"""转向消息在轮次之间送达，追问在当前任务结束后送达。"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Literal

from llm import MessageContent


class MessageType(str, Enum):
    STEERING = "steering"
    FOLLOWUP = "followup"


@dataclass
class QueuedMessage:
    content: MessageContent
    type: MessageType
    created_at: float = field(default_factory=time.time)


class MessageQueue:
    """两类消息独立消费，各自可配置为每次取一条或全部取出。"""

    def __init__(
        self,
        steering_mode: Literal["one-at-a-time", "all"] = "one-at-a-time",
        followup_mode: Literal["one-at-a-time", "all"] = "one-at-a-time",
    ) -> None:
        self.queue: list[QueuedMessage] = []
        self.steering_mode = steering_mode
        self.followup_mode = followup_mode

    def add_steering(self, message: MessageContent) -> None:
        safe_content = copy.deepcopy(message) if isinstance(message, list) else message
        self.queue.append(
            QueuedMessage(content=safe_content, type=MessageType.STEERING)
        )

    def add_followup(self, message: MessageContent) -> None:
        safe_content = copy.deepcopy(message) if isinstance(message, list) else message
        self.queue.append(
            QueuedMessage(content=safe_content, type=MessageType.FOLLOWUP)
        )

    def get_steering_messages(self) -> list[QueuedMessage]:
        """按配置取出并移除转向消息。"""
        steering = [m for m in self.queue if m.type == MessageType.STEERING]
        if not steering:
            return []

        if self.steering_mode == "one-at-a-time":
            first = steering[0]
            self.queue.remove(first)
            return [first]

        self.clear_steering()
        return steering

    def clear_steering(self) -> None:
        """仅清空转向消息，保留排队的追问。"""
        self.queue = [m for m in self.queue if m.type != MessageType.STEERING]

    def get_followup_messages(self) -> list[QueuedMessage]:
        """按配置取出并移除追问。"""
        followup = [m for m in self.queue if m.type == MessageType.FOLLOWUP]
        if not followup:
            return []

        if self.followup_mode == "one-at-a-time":
            first = followup[0]
            self.queue.remove(first)
            return [first]

        self.queue = [m for m in self.queue if m.type != MessageType.FOLLOWUP]
        return followup

    def has_steering(self) -> bool:
        return any(m.type == MessageType.STEERING for m in self.queue)

    def has_followup(self) -> bool:
        return any(m.type == MessageType.FOLLOWUP for m in self.queue)

    def peek(self) -> QueuedMessage | None:
        """查看队首消息但不弹出。"""
        return self.queue[0] if self.queue else None

    def clear(self) -> list[QueuedMessage]:
        """清空队列并返回被清除的消息列表。"""
        cleared = list(self.queue)
        self.queue.clear()
        return cleared

    def get_status(self) -> str:
        if not self.queue:
            return "Queue empty"
        steering_count = sum(1 for m in self.queue if m.type == MessageType.STEERING)
        followup_count = sum(1 for m in self.queue if m.type == MessageType.FOLLOWUP)
        parts = []
        if steering_count:
            parts.append(f"{steering_count} steering")
        if followup_count:
            parts.append(f"{followup_count} follow-up")
        return f"Queued: {', '.join(parts)}"

    def __len__(self) -> int:
        return len(self.queue)

    def __bool__(self) -> bool:
        return len(self.queue) > 0
