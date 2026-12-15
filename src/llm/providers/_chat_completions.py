"""各供应商共用的 Chat Completions 消息序列化逻辑。"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

from ..models import Message, ToolCall


def message_to_wire(
    message: Message, *, image_roles: tuple[str, ...] = ("user",)
) -> dict[str, Any]:
    """将内部消息转换为请求字典，默认仅允许用户消息携带图片。

    图片角色、拒答字段或工具调用 ID 不合法时抛出 ValueError。
    缺少内联图片且无法读取资源文件时抛出 FileNotFoundError。
    """
    content: Any = message.content
    if isinstance(content, list):
        parts = []
        for part in content:
            if part["type"] == "text":
                parts.append({"type": "text", "text": part["text"]})
            else:
                if message.role not in image_roles:
                    roles = " or ".join(image_roles)
                    raise ValueError(f"Images are only supported in {roles} messages")
                # 历史消息可能只保留资源路径，此时才读取图片并编码。
                data = part.get("data")
                if not data:
                    asset_path = Path(part["asset_path"])
                    try:
                        raw_bytes = asset_path.read_bytes()
                    except OSError as exc:
                        raise FileNotFoundError(
                            f"Failed to read image asset at {asset_path}: {exc}"
                        ) from exc
                    data = base64.b64encode(raw_bytes).decode("ascii")
                url = data if data.startswith("data:") else f"data:{part['mime_type']};base64,{data}"
                parts.append({"type": "image_url", "image_url": {"url": url}})
        content = parts

    result: dict[str, Any] = {"role": message.role, "content": content}
    metadata = message.metadata or {}

    if message.role == "assistant" and metadata.get("refusal") is not None:
        if not isinstance(metadata["refusal"], str):
            raise ValueError("refusal must be a string")
        result["refusal"] = metadata["refusal"]

    # 回放历史时保留解析失败的原始调用，以便与错误结果配对。
    if message.role == "assistant" and metadata.get("tool_calls"):
        result["tool_calls"] = [
            (call if isinstance(call, ToolCall) else ToolCall.model_validate(call)).to_history_wire_dict()
            for call in metadata["tool_calls"]
        ]

    if message.role == "tool":
        call_id = metadata.get("tool_call_id")
        if not isinstance(call_id, str) or not call_id.strip():
            raise ValueError("Tool messages require metadata['tool_call_id']")
        result["tool_call_id"] = call_id

    return result
