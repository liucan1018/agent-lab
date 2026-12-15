"""沿指定分支依次应用会话条目，在内存中重建运行时状态。"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from llm.models import Message

from .entries import (
    CompactionEntry,
    LabelEntry,
    LeafEntry,
    MessageEntry,
    ModelChangeEntry,
    SessionEntry,
    ThinkingLevelChangeEntry,
)
from .tree import path_to_entry


def _apply_compaction(
    items: list[tuple[str, Message]],
    entry: CompactionEntry,
) -> list[tuple[str, Message]]:
    """用一条用户角色的摘要消息替换指定条目。"""
    summary_text = entry.summary
    prefix = "Previous conversation summary:\n"
    if summary_text.startswith(prefix):
        content = summary_text
    else:
        content = f"{prefix}{summary_text}"

    summary_msg = Message(role="user", content=content)
    replaces_set = set(entry.replaces_entry_ids)

    if not replaces_set:
        return [*items, (entry.id, summary_msg)]

    new_items: list[tuple[str, Message]] = []
    inserted = False
    for eid, msg in items:
        if eid in replaces_set:
            if not inserted:
                new_items.append((entry.id, summary_msg))
                inserted = True
        else:
            new_items.append((eid, msg))

    if not inserted:
        new_items.append((entry.id, summary_msg))

    return new_items


@dataclass(frozen=True, slots=True)
class SessionState:
    """会话在指定分支上的状态快照。"""

    messages: tuple[Message, ...] = ()
    model: str | None = None
    provider: str | None = None
    thinking_level: str | None = None
    label: str | None = None
    active_leaf_id: str | None = None

    @classmethod
    def from_entries(
        cls,
        entries: Sequence[SessionEntry],
        leaf_id: str | None = None,
    ) -> SessionState:
        """按根到叶的顺序应用模型切换、标签和摘要等变更。"""
        if not entries:
            return cls()

        if leaf_id is not None:
            target_leaf_id = leaf_id
        else:
            # 未指定目标时，优先使用最后一次分支切换记录。
            target_leaf_id = None
            for entry in reversed(entries):
                if isinstance(entry, LeafEntry):
                    target_leaf_id = entry.leaf_id
                    break
            if target_leaf_id is None:
                target_leaf_id = entries[-1].id

        path = path_to_entry(entries, target_leaf_id)

        items: list[tuple[str, Message]] = []
        model: str | None = None
        provider: str | None = None
        thinking_level: str | None = None
        label: str | None = None
        active_leaf_id: str | None = target_leaf_id

        for entry in path:
            if isinstance(entry, MessageEntry):
                items.append((entry.id, entry.message))
            elif isinstance(entry, CompactionEntry):
                items = _apply_compaction(items, entry)
            elif isinstance(entry, ModelChangeEntry):
                model = entry.model
                if entry.provider is not None:
                    provider = entry.provider
            elif isinstance(entry, ThinkingLevelChangeEntry):
                thinking_level = entry.thinking_level
            elif isinstance(entry, LabelEntry):
                label = entry.label
            elif isinstance(entry, LeafEntry):
                active_leaf_id = entry.leaf_id

        return cls(
            messages=tuple(msg for _, msg in items),
            model=model,
            provider=provider,
            thinking_level=thinking_level,
            label=label,
            active_leaf_id=active_leaf_id,
        )


__all__ = [
    "SessionState",
]
