"""按 type 区分会话条目，兼容驼峰和下划线字段名，拒绝未知字段。"""

from __future__ import annotations

import time
from typing import Annotated, Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel

from llm.models import Message, MessageContent


class BaseSessionEntry(BaseModel):
    """条目默认使用随机 UUID，parent_id 指向父节点，时间戳以秒为单位。"""

    model_config = ConfigDict(
        extra="forbid",
        alias_generator=to_camel,
        populate_by_name=True,
    )

    id: str = Field(default_factory=lambda: uuid4().hex)
    parent_id: str | None = None
    timestamp: float = Field(default_factory=time.time)


class SessionInfoEntry(BaseSessionEntry):
    """记录会话元数据（工作目录、标题、创建时间），通常作为流首项。"""

    type: Literal["session_info", "sessionInfo"] = "session_info"
    cwd: str | None = None
    title: str | None = Field(default=None, alias="name")
    created_at: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def name(self) -> str | None:
        return self.title


class MessageEntry(BaseSessionEntry):
    """保存用户、助手或工具的一条消息。"""

    type: Literal["message"] = "message"
    message: Message

    @property
    def role(self) -> str:
        return self.message.role

    @property
    def content(self) -> MessageContent:
        return self.message.content

    @property
    def metadata(self) -> dict[str, Any]:
        return self.message.metadata or {}


class ModelChangeEntry(BaseSessionEntry):
    """记录模型切换。"""

    type: Literal["model_change", "modelChange"] = "model_change"
    model: str = Field(default="", alias="modelId")
    provider: str | None = None

    @property
    def model_id(self) -> str:
        return self.model


class ThinkingLevelChangeEntry(BaseSessionEntry):
    """记录推理强度的调整。"""

    type: Literal["thinking_level_change", "thinkingLevelChange"] = (
        "thinking_level_change"
    )
    thinking_level: str


class CompactionEntry(BaseSessionEntry):
    """记录摘要及其覆盖的条目，供恢复上下文时使用。"""

    type: Literal["compaction"] = "compaction"
    summary: str
    first_kept_entry_id: str | None = Field(default=None, alias="firstKeptEntryId")
    tokens_before: int | None = Field(default=None, alias="tokensBefore")
    replaces_entry_ids: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class BranchSummaryEntry(BaseSessionEntry):
    """记录分支折叠探索摘要。"""

    type: Literal["branch_summary", "branchSummary"] = "branch_summary"
    summary: str
    details: dict[str, Any] = Field(default_factory=dict)


class LabelEntry(BaseSessionEntry):
    """用户书签/检查点。"""

    type: Literal["label"] = "label"
    label: str
    target_id: str | None = None


class LeafEntry(BaseSessionEntry):
    """追加此条目即可切换活动分支，原有节点全部保留。"""

    type: Literal["leaf"] = "leaf"
    leaf_id: str


class CustomEntry(BaseSessionEntry):
    """按命名空间保存扩展或遥测数据。"""

    type: Literal["custom"] = "custom"
    namespace: str | None = None
    custom_type: str | None = Field(default=None, alias="customType")
    data: dict[str, Any] = Field(default_factory=dict)


class CustomMessageEntry(BaseSessionEntry):
    """记录扩展注入上下文的消息及其展示选项。"""

    type: Literal["custom_message", "customMessage"] = "custom_message"
    custom_type: str = Field(default="custom", alias="customType")
    content: str | list[Any] = ""
    display: bool = True
    details: dict[str, Any] = Field(default_factory=dict)


class SessionHeaderEntry(BaseSessionEntry):
    """兼容 Pi 会话文件中的版本和父会话信息。"""

    type: Literal["session"] = "session"
    version: int = 3
    cwd: str = ""
    parent_session: str | None = Field(default=None, alias="parentSession")


SessionEntry = Annotated[
    SessionInfoEntry
    | SessionHeaderEntry
    | MessageEntry
    | ModelChangeEntry
    | ThinkingLevelChangeEntry
    | CompactionEntry
    | BranchSummaryEntry
    | LabelEntry
    | LeafEntry
    | CustomEntry
    | CustomMessageEntry,
    Field(discriminator="type"),
]

__all__ = [
    "BaseSessionEntry",
    "SessionInfoEntry",
    "SessionHeaderEntry",
    "MessageEntry",
    "ModelChangeEntry",
    "ThinkingLevelChangeEntry",
    "CompactionEntry",
    "BranchSummaryEntry",
    "LabelEntry",
    "LeafEntry",
    "CustomEntry",
    "CustomMessageEntry",
    "SessionEntry",
]
