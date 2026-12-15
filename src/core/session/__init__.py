# pyright: reportAttributeAccessIssue=false
"""会话条目、分支树、状态快照和存储接口。"""

from __future__ import annotations

from .entries import (
    BaseSessionEntry,
    BranchSummaryEntry,
    CompactionEntry,
    CustomEntry,
    CustomMessageEntry,
    LabelEntry,
    LeafEntry,
    MessageEntry,
    ModelChangeEntry,
    SessionEntry,
    SessionHeaderEntry,
    SessionInfoEntry,
    ThinkingLevelChangeEntry,
)
from .jsonl import (
    SessionJsonlError,
    entry_from_json_line,
    entry_to_json_line,
)
from .state import (
    SessionState,
)
from .session import (
    Session,
    SessionConflictError,
    SessionTree,
)
from .storage import (
    InMemorySessionStorage,
    JsonlSessionStorage,
    SessionStorage,
)
from .store import (
    SessionMeta,
    SessionStore,
)
from .tree import (
    SessionTreeError,
    entries_by_id,
    lowest_common_ancestor,
    path_to_entry,
)

__all__ = [
    # 会话与分支管理
    "Session",
    "SessionConflictError",
    "SessionTree",
    "SessionStore",
    "SessionMeta",
    # 会话条目
    "BaseSessionEntry",
    "SessionInfoEntry",
    "MessageEntry",
    "ModelChangeEntry",
    "ThinkingLevelChangeEntry",
    "CompactionEntry",
    "BranchSummaryEntry",
    "LabelEntry",
    "LeafEntry",
    "CustomEntry",
    "CustomMessageEntry",
    "SessionHeaderEntry",
    "SessionEntry",
    # 树的索引和路径查询
    "SessionTreeError",
    "entries_by_id",
    "path_to_entry",
    "lowest_common_ancestor",
    # 内存状态快照
    "SessionState",
    # 存储接口与实现
    "SessionStorage",
    "InMemorySessionStorage",
    "JsonlSessionStorage",
    "SessionJsonlError",
    "entry_to_json_line",
    "entry_from_json_line",
]
