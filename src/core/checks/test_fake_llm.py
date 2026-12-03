import pytest

from .fakes import FakeLLM, response
from llm import Message


@pytest.mark.anyio
async def test_fake_llm_returns_scripted_response():
    fake = FakeLLM([response("你好")])
    result = await fake.achat([Message(role="user", content="打招呼")])
    assert result.content == "你好"
    assert len(fake.calls) == 1
    assert fake.calls[0]["messages"][0].role == "user"
