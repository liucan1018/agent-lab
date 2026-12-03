"""Message serialization shared by Chat Completions providers."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

from ..models import Message, ToolCall


def message_to_wire(
    message: Message, *, image_roles: tuple[str, ...] = ("user",)
) -> dict[str, Any]:
    """将内部 Message 对象序列化为 Chat Completions 协议的请求字典。

    Args:
        message: 待发送的内部消息对象（包含 role、content 与可选 metadata）。
        image_roles: 允许携带图片内容的角色白名单，默认仅允许 user。

    Returns:
        可直接放入 Chat Completions 请求 `messages` 列表中的字典。

    Raises:
        ValueError: 不支持的角色包含图片、refusal 非字符串，或 tool 消息缺少有效的 tool_call_id。
        FileNotFoundError: 图片未提供内联 data 且读取 asset_path 失败。
    """
    content: Any = message.content
    if isinstance(content, list):
        # 多模态消息：将内部文本/图片分片逐项转换为协议格式
        parts = []
        for part in content:
            if part["type"] == "text":
                parts.append({"type": "text", "text": part["text"]})
            else:
                # 校验当前角色是否允许携带图片
                if message.role not in image_roles:
                    roles = " or ".join(image_roles)
                    raise ValueError(f"Images are only supported in {roles} messages")
                # 优先使用内联数据；缺失时再延迟从本地 asset_path 读盘并做 Base64 编码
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
                # 若尚未带 data: 前缀，则按 mime_type 拼装为标准 Data URL
                url = data if data.startswith("data:") else f"data:{part['mime_type']};base64,{data}"
                parts.append({"type": "image_url", "image_url": {"url": url}})
        content = parts

    result: dict[str, Any] = {"role": message.role, "content": content}
    metadata = message.metadata or {}

    # assistant 拒答字段透传（仅接受字符串）
    if message.role == "assistant" and metadata.get("refusal") is not None:
        if not isinstance(metadata["refusal"], str):
            raise ValueError("refusal must be a string")
        result["refusal"] = metadata["refusal"]

    # assistant 工具调用历史：兼容 ToolCall 实例或原始字典，统一转为协议外部格式
    if message.role == "assistant" and metadata.get("tool_calls"):
        result["tool_calls"] = [
            (call if isinstance(call, ToolCall) else ToolCall.model_validate(call)).to_history_wire_dict()
            for call in metadata["tool_calls"]
        ]

    # tool 结果消息必须携带非空 tool_call_id，用于与前序 assistant 工具调用配对
    if message.role == "tool":
        call_id = metadata.get("tool_call_id")
        if not isinstance(call_id, str) or not call_id.strip():
            raise ValueError("Tool messages require metadata['tool_call_id']")
        result["tool_call_id"] = call_id

    return result
