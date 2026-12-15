from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Any, Literal

from typing_extensions import NotRequired, TypedDict
from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from enum import Enum

import json
import math


def _validate_json_value(value: Any, active: set[int] | None = None) -> None:
    """拒绝无法无损表示为 JSON 的值。"""
    if value is None or type(value) in (str, bool, int):
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("JSON numbers must be finite")
        return
    if type(value) not in (dict, list):
        raise ValueError(f"Unsupported JSON value: {type(value).__name__}")
    if active is None:
        active = set()
    if id(value) in active:
        raise ValueError("JSON values cannot contain cycles")
    active.add(id(value))
    try:
        if isinstance(value, dict):
            for key, item in value.items():
                if not isinstance(key, str):
                    raise ValueError("JSON object keys must be strings")
                _validate_json_value(item, active)
        else:
            for item in value:
                _validate_json_value(item, active)
    finally:
        active.remove(id(value))


class TextContent(TypedDict):
    type: Literal["text"]
    text: str


class ImageContent(TypedDict):
    type: Literal["image"]
    mime_type: Literal["image/png", "image/jpeg", "image/gif", "image/webp"]
    data: NotRequired[str]
    asset_path: NotRequired[str]
    sha256: NotRequired[str]
    width: NotRequired[int]
    height: NotRequired[int]
    size_bytes: NotRequired[int]


def normalize_image(value: Any) -> Any:
    """校验前统一图片媒体类型，移除仅含空白的图片数据和路径。"""
    if not isinstance(value, Mapping):
        return value

    image = dict(value)  # 不直接修改调用方传入的字典

    mime = image.get("mime_type", "image/png")
    if isinstance(mime, str):
        mime = mime.strip().lower()
        image["mime_type"] = "image/jpeg" if mime == "image/jpg" else mime

    for key in ("data", "asset_path"):
        raw = image.get(key)
        if isinstance(raw, str):
            raw = raw.strip()
            if raw:
                image[key] = raw
            else:
                image.pop(key)

    return image


def validate_image(image: ImageContent) -> ImageContent:
    """图片必须提供内联数据或资源路径。"""
    if not image.get("data") and not image.get("asset_path"):
        raise ValueError("Image block must contain non-empty 'data' or 'asset_path'")
    return image


ImageBlock = Annotated[
    ImageContent,
    BeforeValidator(normalize_image),
    AfterValidator(validate_image),
]

ContentBlock = Annotated[
    TextContent | ImageBlock,
    Field(discriminator="type"),
]

MessageRole = Literal["system", "developer", "user", "assistant", "tool"]
MessageContent = str | list[ContentBlock]


class Message(BaseModel):
    role: MessageRole
    content: MessageContent
    metadata: dict[str, Any] | None = None

    @property
    def text_content(self) -> str:
        """按原顺序提取文本，忽略图片。"""
        if isinstance(self.content, str):
            return self.content

        return "".join(part["text"] for part in self.content if part["type"] == "text")


class ToolCall(BaseModel):
    """内部使用参数字典，协议中的 function.arguments 则是 JSON 字符串。

    解析失败时保留原始参数和错误信息，以便回放调用并返回配对的错误结果。
    """

    id: str
    name: str
    args: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    raw_arguments: Any = None

    @field_validator("id", "name")
    @classmethod
    def _nonempty_identifier(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be empty")
        return value

    @field_validator("args")
    @classmethod
    def _valid_json_args(cls, value: dict[str, Any]) -> dict[str, Any]:
        _validate_json_value(value)
        return value

    @staticmethod
    def _parse_arguments(raw: Any) -> tuple[dict[str, Any], str | None]:
        """解析工具参数。失败时返回空字典和错误原因，调用方需检查错误后再执行。"""

        if isinstance(raw, dict):
            try:
                _validate_json_value(raw)
            except ValueError as exc:
                return {}, f"Invalid JSON arguments: {exc}"
            return raw, None

        if not isinstance(raw, str):
            return {}, (
                "Tool arguments must be a JSON string or dict, "
                f"got {type(raw).__name__}"
            )

        if not raw.strip():
            return {}, "Malformed JSON arguments: empty string"

        try:
            parsed = json.loads(raw)
        except ValueError as exc:
            return {}, f"Malformed JSON arguments: {exc}"

        if not isinstance(parsed, dict):
            return {}, (
                "Tool arguments must be a dict, " f"got {type(parsed).__name__}"
            )

        try:
            _validate_json_value(parsed)
        except ValueError as exc:
            return {}, f"Invalid JSON arguments: {exc}"
        return parsed, None

    @model_validator(mode="before")
    @classmethod
    def _normalize_wire_dict(cls, data: Any) -> Any:
        """兼容协议字典和 SDK 对象，内部格式直接交给字段校验器。"""
        if not (isinstance(data, dict) and "function" in data and "name" not in data):
            return data

        fn = data["function"]

        if isinstance(fn, dict):
            name = fn.get("name", "")
            raw_args = fn.get("arguments")
        else:
            name = getattr(fn, "name", "")
            raw_args = getattr(fn, "arguments", None)

        args, error = cls._parse_arguments(raw_args)

        return {
            "id": data.get("id", ""),
            "name": name,
            "args": args,
            "error": error,
            "raw_arguments": raw_args if error else None,
        }

    def to_wire_dict(self) -> dict[str, Any]:
        """转换为带有 JSON 字符串参数的外部工具调用格式。"""
        if self.error is not None:
            raise ValueError(f"Cannot serialize invalid tool call: {self.error}")
        _validate_json_value(self.args)  # args 是可变对象，序列化前重新检查。
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": json.dumps(
                    self.args,
                    ensure_ascii=False,
                    allow_nan=False,
                ),
            },
        }

    def to_history_wire_dict(self) -> dict[str, Any]:
        """回放历史调用时保留原始参数，即使该调用未通过执行校验。"""
        if self.error is None:
            return self.to_wire_dict()
        if not isinstance(self.raw_arguments, str):
            raise ValueError("Cannot replay invalid tool call without original string arguments")
        return {
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": self.raw_arguments},
        }


class TurnOutcome(str, Enum):
    """不同模型供应商共用的单轮终止原因。"""

    COMPLETED = "completed"
    REFUSAL = "refusal"
    TOOL_CALLS = "tool_calls"
    LENGTH = "length"
    CONTENT_FILTER = "content_filter"
    ABORTED = "aborted"
    PROVIDER_ERROR = "provider_error"
    UNKNOWN = "unknown"


_COMPLETED_REASONS = {
    "stop",
    "end_turn",
    "complete",
    "completed",
    "stop_sequence",
    "natural",
    "success",
    "done",
}
_TOOL_REASONS = {"tool_calls", "tool_use", "function_call", "function_calls"}
_LENGTH_REASONS = {
    "length",
    "max_tokens",
    "max_output_tokens",
    "model_length",
    "token_limit",
}
_FILTER_REASONS = {"content_filter", "safety", "blocked", "recitation", "prohibited"}
_ABORT_REASONS = {"aborted", "cancelled", "canceled", "interrupt", "interrupted"}
_ERROR_REASONS = {"error", "failed", "failure", "provider_error", "insufficient_system_resource"}


def normalize_finish_reason(
    reason: str | None, has_tool_calls: bool = False, *, has_refusal: bool = False
) -> TurnOutcome:
    """结合结束标记、工具调用和拒答内容判定本轮终态。"""
    if reason is None:
        return TurnOutcome.UNKNOWN
    norm = reason.strip().lower().rsplit(".", maxsplit=1)[-1]
    # 有拒答内容时，即使供应商同时返回工具调用，也不能派发执行。
    if norm == "refusal" or (has_refusal and (norm in _COMPLETED_REASONS or norm in _TOOL_REASONS)):
        return TurnOutcome.REFUSAL
    if norm in _COMPLETED_REASONS:
        return TurnOutcome.TOOL_CALLS if has_tool_calls else TurnOutcome.COMPLETED
    if norm in _TOOL_REASONS:
        return TurnOutcome.TOOL_CALLS
    if norm in _LENGTH_REASONS:
        return TurnOutcome.LENGTH
    if norm in _FILTER_REASONS:
        return TurnOutcome.CONTENT_FILTER
    if norm in _ABORT_REASONS:
        return TurnOutcome.ABORTED
    if norm in _ERROR_REASONS:
        return TurnOutcome.PROVIDER_ERROR
    return TurnOutcome.UNKNOWN


class Response(BaseModel):
    """模型的一次完整响应，包含正文、工具调用、推理内容和用量。"""

    model_config = ConfigDict(extra="forbid")

    content: str
    model: str
    tool_calls: list[ToolCall] | None = None
    reasoning_content: str | None = None
    refusal: str | None = None
    usage: dict[str, int] | None = None
    finish_reason: str | None = None

    @field_validator("content", mode="before")
    @classmethod
    def _normalize_null_content(cls, value: Any) -> Any:
        return "" if value is None else value

    @property
    def outcome(self) -> TurnOutcome:
        return normalize_finish_reason(self.finish_reason, bool(self.tool_calls), has_refusal=bool(self.refusal))

    def to_message(
        self,
        role: MessageRole = "assistant",
        stop_reason: str | None = None,
    ) -> Message:
        """转换为会话消息，同时保留原始结束标记和供调度层判断的终态。"""
        meta: dict[str, Any] = {}
        meta["model"] = self.model
        if self.finish_reason is not None:
            meta["finish_reason"] = self.finish_reason
        if self.tool_calls:
            meta["tool_calls"] = [tc.model_dump() for tc in self.tool_calls]
        if self.usage:
            meta["usage"] = self.usage
        if self.reasoning_content is not None:
            meta["reasoning_content"] = self.reasoning_content
        if self.refusal is not None:
            meta["refusal"] = self.refusal
        meta["stop_reason"] = stop_reason or self.outcome.value
        return Message(role=role, content=self.content, metadata=meta)


class ToolCallDelta(BaseModel):
    """一次工具调用的增量，arguments 可能只是 JSON 字符串的一部分。"""

    index: int = Field(ge=0)
    id: str | None = None
    name: str | None = None
    arguments: str | None = None


class StreamChunk(BaseModel):
    """统一的流式增量。tool_calls 和 response 兼容已聚合的输入。"""

    content: str
    model: str | None = None
    tool_call_deltas: list[ToolCallDelta] | None = None
    finish_reason: str | None = None
    tool_calls: list[ToolCall] | None = None
    usage: dict[str, int] | None = None
    metadata: dict[str, Any] | None = None
    response: Response | None = None

    @property
    def outcome(self) -> TurnOutcome | None:
        """仅依据当前块推断，整轮终态以聚合结果为准。"""
        if self.response is not None:
            return self.response.outcome
        if self.finish_reason is None and not self.tool_calls:
            return None
        return normalize_finish_reason(
            self.finish_reason, bool(self.tool_calls or self.tool_call_deltas),
            has_refusal=bool((self.metadata or {}).get("refusal"))
        )
