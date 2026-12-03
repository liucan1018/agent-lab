from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from llm.client import LLM
from llm.config import Config
from llm.models import Message


@pytest.mark.parametrize(
    ("provider", "token_parameter"),
    [("openai", "max_completion_tokens"), ("deepseek", "max_tokens")],
)
def test_facade_preserves_provider_token_defaults_and_overrides(monkeypatch, provider, token_parameter):
    llm = LLM(Config(provider=provider, model="test", api_key="test", max_tokens=50))
    sdk = Mock()
    create = sdk.chat.completions.create
    create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="OK", tool_calls=None),
                finish_reason="stop",
            ),
        ],
        model="test",
        usage=None,
    )
    monkeypatch.setattr(llm._provider, "_sync", lambda: sdk)
    messages = [Message(role="user", content="Hello")]

    assert llm.chat(messages).content == "OK"
    default_params = create.call_args.kwargs
    assert {key: value for key, value in default_params.items() if key.endswith("_tokens")} == {
        token_parameter: 50,
    }
    assert llm.chat(messages, max_completion_tokens=20).content == "OK"
    explicit_params = create.call_args.kwargs
    assert {key: value for key, value in explicit_params.items() if key.endswith("_tokens")} == {
        token_parameter: 20,
    }
