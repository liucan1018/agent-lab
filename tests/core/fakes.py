from llm import Response, StreamChunk
from llm.stream import StreamAccumulator


class FakeLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def _next(self, messages, tools, model):
        self.calls.append({"messages": list(messages), "tools": tools, "model": model})
        if not self.responses:
            raise AssertionError("FakeLLM 响应已耗尽；请为测试补充 Response")
        return self.responses.pop(0)

    async def achat(self, messages, *, tools=None, model=None, **kwargs):
        return self._next(messages, tools, model)

    async def achat_stream(self, messages, *, tools=None, model=None, **kwargs):
        response = self._next(messages, tools, model)
        yield StreamChunk(
            content=response.content,
            tool_calls=response.tool_calls,
            usage=response.usage,
            finish_reason=response.finish_reason,
            response=response,
        )

    async def astream_events(
        self, messages, *, tools=None, model=None, signal=None, **kwargs
    ):
        accumulator = StreamAccumulator()
        source = self.achat_stream(messages, tools=tools, model=model)
        async for event in accumulator.stream(source, signal=signal):
            yield event


def response(content="", tool_calls=None, finish_reason=None):
    return Response(
        content=content,
        model="fake",
        tool_calls=tool_calls,
        finish_reason=finish_reason or ("tool_calls" if tool_calls else "stop"),
    )
