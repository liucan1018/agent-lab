import json
import os
import unittest
from unittest.mock import patch

import openai
from openai import AsyncOpenAI, OpenAI

if int(openai.__version__.split(".")[0]) >= 3:
    import httpx2 as httpx
else:
    import httpx

from llm.config import Config
from llm.events import StreamDoneEvent, ToolCallDeltaEvent, ToolCallDoneEvent
from llm.models import Message, Response, ToolCall, TurnOutcome
from llm.providers.deepseek import DeepSeekProvider
from llm.stream import StreamAccumulator


def completion():
    return {
        "id": "chat-1", "object": "chat.completion", "created": 1,
        "model": "deepseek-flash",
        "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": None, "reasoning_content": "think",
            "tool_calls": [{"id": "call-1", "type": "function", "function": {
                "name": "lookup", "arguments": '{"city":"北京"}'
            }}],
        }}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12,
                  "prompt_cache_hit_tokens": 6, "prompt_cache_miss_tokens": 4},
    }


def stream_data(reasoning="thinking "):
    def chunk(delta, finish=None, usage=None):
        return {"id": "chat-1", "object": "chat.completion.chunk", "created": 1,
                "model": "deepseek-flash", "choices": [{"index": 0, "delta": delta,
                "finish_reason": finish}], "usage": usage}
    chunks = [
        chunk({"reasoning_content": reasoning} if reasoning is not None else {}),
        chunk({"tool_calls": [{"index": 0, "id": "call-1", "type": "function",
                              "function": {"name": "lookup", "arguments": '{"city":'}}]}),
        chunk({"tool_calls": [{"index": 0, "function": {"arguments": '"北京"}'}}]}),
        chunk({}, "tool_calls", {"prompt_tokens": 10, "completion_tokens": 2,
                                  "total_tokens": 12, "prompt_cache_hit_tokens": 6}),
    ]
    return ("".join("data: " + json.dumps(item, ensure_ascii=False) + "\n\n" for item in chunks)
            + "data: [DONE]\n\n").encode()


class DeepSeekProviderTests(unittest.TestCase):
    def test_empty_and_absent_reasoning_round_trip_through_tool_history(self):
        for reasoning in ("", None):
            with self.subTest(reasoning=reasoning):
                replayed = []

                def handler(request):
                    body = json.loads(request.content)
                    if body.get("stream"):
                        return httpx.Response(200, content=stream_data(reasoning), headers={"content-type": "text/event-stream"})
                    if len(body["messages"]) > 1:
                        replayed.append(body["messages"][1])
                    result = completion()
                    message = result["choices"][0]["message"]
                    if reasoning is None:
                        message.pop("reasoning_content")
                    else:
                        message["reasoning_content"] = reasoning
                    return httpx.Response(200, json=result)

                with OpenAI(api_key="test", base_url="https://example.invalid",
                            http_client=httpx.Client(transport=httpx.MockTransport(handler))) as client:
                    provider = DeepSeekProvider(Config(), client=client)
                    messages = [Message(role="user", content="hi")]
                    ordinary = provider.chat(messages, model="m")
                    acc = StreamAccumulator(model="m")
                    for part in provider.stream(messages, model="m"):
                        acc.feed(part)
                    streamed = acc.finish_response()
                    for result in (ordinary, streamed):
                        history = messages + [result.to_message(), Message(
                            role="tool", content="ok", metadata={"tool_call_id": "call-1"})]
                        provider.chat(history, model="m", tools=[{"type": "function", "function": {"name": "lookup"}}])
                self.assertEqual(len(replayed), 2)
                for message in replayed:
                    if reasoning is None:
                        self.assertNotIn("reasoning_content", message)
                    else:
                        self.assertEqual(message["reasoning_content"], "")

    def test_configuration_and_key_isolation(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "openai-only"}, clear=True):
            provider = DeepSeekProvider(Config())
            with self.assertRaisesRegex(ValueError, "DEEPSEEK_API_KEY"):
                provider._sync()
            with self.assertRaisesRegex(ValueError, "DEEPSEEK_API_KEY"):
                provider._async()
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "env-key"}, clear=True):
            provider = DeepSeekProvider(Config(base_url="https://proxy.example/v1"))
            self.assertEqual(provider._client_kwargs()["api_key"], "env-key")
            self.assertEqual(provider._client_options["base_url"], "https://proxy.example/v1")
            provider = DeepSeekProvider(Config(api_key="explicit"))
            self.assertEqual(provider._client_kwargs()["api_key"], "explicit")
            self.assertEqual(provider._client_options["base_url"], "https://api.deepseek.com")

    def test_messages_and_max_tokens(self):
        provider = DeepSeekProvider(Config(max_tokens=12))
        answer = Response(content=None, model="deepseek-flash", reasoning_content="reasoning",
                          tool_calls=[ToolCall(id="1", name="f")], finish_reason="tool_calls")
        messages = [Message(role="developer", content=[{"type": "text", "text": "rules"}]),
                    answer.to_message(), Message(role="tool", metadata={"tool_call_id": "1"},
                    content=[{"type": "image", "data": "YWJj"}])]
        params = provider._params(messages, "deepseek-flash", [], {}, stream=True)
        self.assertEqual(params["max_tokens"], 12)
        self.assertNotIn("max_completion_tokens", params)
        self.assertEqual(params["messages"][0], {"role": "system", "content": "rules"})
        self.assertEqual(params["messages"][1]["reasoning_content"], "reasoning")
        self.assertEqual(params["messages"][1]["tool_calls"][0]["id"], "1")
        self.assertEqual(params["messages"][2]["tool_call_id"], "1")
        self.assertEqual(params["messages"][2]["content"][0]["image_url"]["url"],
                         "data:image/png;base64,YWJj")
        self.assertEqual(provider._params([], "m", None, {"max_completion_tokens": 4},
                                          stream=False)["max_tokens"], 4)
        with self.assertRaises(ValueError):
            provider._params([], "m", None, {"max_tokens": 1, "max_completion_tokens": 2}, stream=False)
        with self.assertRaisesRegex(ValueError, "server-side"):
            provider._params([], "m", [{"type": "deepseek_web_search"}], {}, stream=False)

    def test_image_roles_and_tool_identifiers(self):
        provider = DeepSeekProvider(Config())
        image = [{"type": "image", "data": "YWJj"}]
        for role in ("system", "developer", "assistant"):
            with self.subTest(role=role), self.assertRaisesRegex(ValueError, "Images"):
                provider._params([Message(role=role, content=image)], "m", None, {}, stream=False)
        with self.assertRaisesRegex(ValueError, "tool_call_id"):
            provider._params([Message(role="tool", content=image)], "m", None, {}, stream=False)
        original = Message(role="tool", content=image, metadata={"tool_call_id": "call-1"})
        wire = provider._params([original], "m", None, {}, stream=False)["messages"][0]
        self.assertEqual((wire["role"], wire["tool_call_id"]), ("tool", "call-1"))
        self.assertEqual(original.role, "tool")

    def test_sync_chat_and_stream_through_sdk(self):
        requests = []
        def handler(request):
            body = json.loads(request.content)
            requests.append((str(request.url), body))
            if body.get("stream"):
                return httpx.Response(200, content=stream_data(), headers={"content-type": "text/event-stream"})
            return httpx.Response(200, json=completion())
        client = OpenAI(api_key="test", base_url="https://api.deepseek.com",
                        http_client=httpx.Client(transport=httpx.MockTransport(handler)))
        provider = DeepSeekProvider(Config(max_tokens=8), client=client)
        messages = [Message(role="user", content="hello")]
        response = provider.chat(messages, model="deepseek-flash")
        self.assertEqual(response.reasoning_content, "think")
        self.assertEqual(response.tool_calls[0].args, {"city": "北京"})
        self.assertEqual(response.usage["cache_read_tokens"], 6)
        history = messages + [response.to_message(), Message(
            role="tool", content="sunny", metadata={"tool_call_id": "call-1"})]
        provider.chat(history, model="deepseek-flash", tools=[{
            "type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}
        }])
        self.assertEqual(requests[1][1]["messages"][1]["reasoning_content"], "think")
        self.assertEqual(requests[1][1]["messages"][2]["tool_call_id"], "call-1")
        chunks = list(provider.stream(messages, model="deepseek-flash"))
        self.assertEqual(chunks[0].metadata["reasoning_content"], "thinking ")
        self.assertEqual(chunks[1].tool_call_deltas[0].name, "lookup")
        self.assertEqual(chunks[2].tool_call_deltas[0].arguments, '"北京"}')
        self.assertIsNone(chunks[-1].response)
        self.assertEqual(chunks[-1].finish_reason, "tool_calls")
        self.assertEqual(chunks[-1].usage["cache_read_tokens"], 6)
        self.assertEqual(requests[0][0], "https://api.deepseek.com/chat/completions")
        self.assertEqual(requests[0][1]["max_tokens"], 8)
        self.assertNotIn("max_completion_tokens", requests[0][1])
        provider.close()

    def test_resource_exhaustion_outcome(self):
        self.assertEqual(Response(content="", model="m", finish_reason="insufficient_system_resource").outcome,
                         TurnOutcome.PROVIDER_ERROR)


class DeepSeekAsyncTests(unittest.IsolatedAsyncioTestCase):
    async def test_async_chat_and_stream_through_sdk(self):
        def handler(request):
            if json.loads(request.content).get("stream"):
                return httpx.Response(200, content=stream_data(), headers={"content-type": "text/event-stream"})
            return httpx.Response(200, json=completion())
        client = AsyncOpenAI(api_key="test", base_url="https://api.deepseek.com",
                             http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
        provider = DeepSeekProvider(Config(), async_client=client)
        messages = [Message(role="user", content="hello")]
        response = await provider.achat(messages, model="deepseek-flash")
        self.assertEqual(response.reasoning_content, "think")
        chunks = [chunk async for chunk in provider.achat_stream(messages, model="deepseek-flash")]
        self.assertEqual(chunks[1].tool_call_deltas[0].arguments, '{"city":')
        events = [event async for event in provider.astream_events(messages, model="deepseek-flash")]
        self.assertEqual([ev.delta for ev in events if isinstance(ev, ToolCallDeltaEvent)], ['{"city":', '"北京"}'])
        self.assertIsInstance(events[-2], ToolCallDoneEvent)
        self.assertEqual(events[-2].tool_call.args, {"city": "北京"})
        self.assertIsInstance(events[-1], StreamDoneEvent)
        self.assertEqual(events[-1].message.metadata["reasoning_content"], "thinking ")
        self.assertEqual(events[-1].usage["cache_read_tokens"], 6)
        await provider.aclose()
