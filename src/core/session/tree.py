"""在内存中建立会话索引、检查循环引用并提取分支路径。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from .entries import SessionEntry


class SessionTreeError(ValueError):
    """会话树存在重复标识、缺失节点或循环引用。"""


def entries_by_id(entries: Sequence[SessionEntry]) -> dict[str, SessionEntry]:
    """按条目 ID 建立索引，遇到重复 ID 时抛出 SessionTreeError。"""
    by_id: dict[str, SessionEntry] = {}
    for entry in entries:
        if entry.id in by_id:
            raise SessionTreeError(f"Duplicate entry id: {entry.id}")
        by_id[entry.id] = entry
    return by_id


def path_to_entry(
    entries: Sequence[SessionEntry] | Mapping[str, SessionEntry],
    leaf_id: str,
) -> list[SessionEntry]:
    """从叶节点沿父指针回溯，按根到叶的顺序返回路径。节点缺失或成环时抛出 SessionTreeError。"""
    if isinstance(entries, Mapping):
        by_id = entries
    else:
        by_id = entries_by_id(entries)

    if leaf_id not in by_id:
        raise SessionTreeError(f"Entry {leaf_id} not found")

    path: list[SessionEntry] = []
    seen: set[str] = set()
    curr_id: str | None = leaf_id

    while curr_id is not None:
        if curr_id in seen:
            raise SessionTreeError(f"Cycle detected at entry {curr_id}")
        seen.add(curr_id)

        entry = by_id.get(curr_id)
        if entry is None:
            raise SessionTreeError(f"Missing parent entry: {curr_id}")

        path.append(entry)
        curr_id = entry.parent_id

    path.reverse()
    return path


def lowest_common_ancestor(
    entries: Sequence[SessionEntry] | Mapping[str, SessionEntry],
    id1: str,
    id2: str,
) -> str | None:
    """计算两个节点的最近公共祖先 (LCA) ID。若无公共祖先则返回 None。"""
    path1 = [e.id for e in path_to_entry(entries, id1)]
    path2 = [e.id for e in path_to_entry(entries, id2)]
    ancestor: str | None = None
    for a, b in zip(path1, path2, strict=False):
        if a == b:
            ancestor = a
        else:
            break
    return ancestor


__all__ = [
    "SessionTreeError",
    "entries_by_id",
    "path_to_entry",
    "lowest_common_ancestor",
]
