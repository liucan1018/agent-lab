"""DeepSeek Chat Completions 适配器。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from openai import AsyncOpenAI, OpenAI

from ..config import Config
from ..credentials import CredentialManager
from ..models import Message
from ._chat_completions import message_to_wire
from .openai import OpenAIProvider


def _deepseek_message_to_wire(message: Message) -> dict[str, Any]:
    """转换角色和内容，并保留思考模式多轮对话所需的推理内容。"""
    result = message_to_wire(message, image_roles=("user", "tool"))
    if message.role in ("system", "developer", "assistant"):
        result["content"] = message.text_content
    if message.role == "developer":
        result["role"] = "system"

    if message.role == "assistant":
        # DeepSeek expects a refusal in assistant history to be plain text.
        refusal = result.pop("refusal", None)
        if refusal:
            result["content"] = f"{result['content']}\n{refusal}" if result["content"] else refusal
        reasoning = (message.metadata or {}).get("reasoning_content")
        if reasoning is not None:
            if not isinstance(reasoning, str):
                raise ValueError("reasoning_content must be a string")
            result["reasoning_content"] = reasoning
    return result


class DeepSeekProvider(OpenAIProvider):
    """DeepSeek 适配器；客户端生命周期与 OpenAIProvider 相同。

    API 密钥依次使用 Config.api_key、运行时凭据、可选本地库和 DEEPSEEK_API_KEY。
    显式指定 Config.base_url 可用于代理或 DeepSeek 的 beta 端点。
    """

    _message_to_wire = staticmethod(_deepseek_message_to_wire)
    _credential_provider = "deepseek"
    _require_api_key = True
    _inherit_openai_headers = False

    def __init__(self, config: Config, *, client: OpenAI | None = None,
                 async_client: AsyncOpenAI | None = None,
                 credentials: CredentialManager | None = None):
        super().__init__(config, client=client, async_client=async_client,
                         credentials=credentials)
        self._client_options["base_url"] = config.base_url or "https://api.deepseek.com"

    def _params(self, messages: list[Message], model: str, tools: list[dict] | None,
                kwargs: dict[str, Any], *, stream: bool) -> dict[str, Any]:
        if tools and any(
            isinstance(tool, Mapping) and tool.get("type") in {"deepseek_web_search", "deepseek_read_url"}
            for tool in tools
        ):
            raise ValueError("DeepSeek server-side web tools are not supported by this provider")
        if "max_tokens" in kwargs and "max_completion_tokens" in kwargs:
            raise ValueError("Specify only one of max_tokens and max_completion_tokens")
        params = super()._params(messages, model, tools, kwargs, stream=stream)
        if "max_completion_tokens" in params:
            params["max_tokens"] = params.pop("max_completion_tokens")
        return params
