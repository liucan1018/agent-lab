"""用本地模拟的 Chat Completions 响应流追踪工具调用全过程。"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import openai
from openai import AsyncOpenAI

from core.agent import Agent
from core.events import AgentEnd, MessageEnd, MessageUpdate, ToolExecutionEnd, ToolExecutionStart
from core.session import SessionStore
from core.tools import tool
from llm.client import LLM
from llm.config import Config

if int(openai.__version__.split(".")[0]) >= 3:
    import httpx2 as httpx
else:
    import httpx


MODEL = "trace-model"
CALL_ID = "call-multiply"
QUESTION = "37 乘以 19 等于多少？"


@tool(is_parallel_safe=True)
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b


def show(label, value):
    print(f"{label} {json.dumps(value, ensure_ascii=False)}")


def completion_stream(number, deltas, finish_reason, usage):
    frame = {
        "id": f"trace-completion-{number}",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": MODEL,
    }
    frames = [
        {**frame, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
        for delta in deltas
    ]
    frames.append({**frame, "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}]})
    frames.append({**frame, "choices": [], "usage": usage})
    for chunk in frames:
        show(f"SSE {number}", chunk)
    body = "".join(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n" for chunk in frames)
    return httpx.Response(
        200,
        content=(body + "data: [DONE]\n\n").encode("utf-8"),
        headers={"content-type": "text/event-stream"},
    )


async def trace(workspace: Path, *, plan: bool = False):
    request_number = 0

    def handle(request):
        nonlocal request_number
        request_number += 1
        payload = json.loads(request.content)
        show(f"HTTP request {request_number}", payload)

        if request_number == 1:
            if plan:
                assert any(t["function"]["name"] == "execute_plan" for t in payload["tools"])
                arguments = json.dumps({"tasks": [
                    {"id": "A", "tool": "multiply", "args": {"a": 37, "b": 1}},
                    {"id": "B", "tool": "multiply", "args": {"a": 19, "b": 1}},
                    {"id": "product", "tool": "multiply", "args": {
                        "a": {"$ref": "A.data"}, "b": {"$ref": "B.data"},
                    }},
                ]})
                return completion_stream(1, [
                    {"role": "assistant", "tool_calls": [{
                        "index": 0, "id": CALL_ID, "type": "function",
                        "function": {"name": "execute_plan", "arguments": arguments[:50]},
                    }]},
                    {"tool_calls": [{"index": 0, "function": {"arguments": arguments[50:]}}]},
                ], "tool_calls", {"prompt_tokens": 80, "completion_tokens": 120, "total_tokens": 200})
            return completion_stream(1, [
                {"role": "assistant", "tool_calls": [{
                    "index": 0, "id": CALL_ID, "type": "function",
                    "function": {"name": "multiply", "arguments": '{"a":37,'},
                }]},
                {"tool_calls": [{"index": 0, "function": {"arguments": '"b":19}'}}]},
            ], "tool_calls", {"prompt_tokens": 40, "completion_tokens": 10, "total_tokens": 50})
        if request_number == 2:
            observation = payload["messages"][-1]
            assert observation["role"] == "tool" and observation["tool_call_id"] == CALL_ID
            if plan:
                assert sum(m["role"] == "tool" for m in payload["messages"]) == 1
                result = str(json.loads(observation["content"])["product"]["data"])
            else:
                assert observation == {"role": "tool", "content": "703", "tool_call_id": CALL_ID}
                result = observation["content"]
            assert result == "703"
            return completion_stream(2, [
                {"role": "assistant", "content": "37 × 19 "},
                {"content": f"= {result}。"},
            ], "stop", {"prompt_tokens": 58, "completion_tokens": 8, "total_tokens": 66})
        raise AssertionError(f"Unexpected request {request_number}")

    config = Config(model=MODEL, max_tokens=512 if plan else 64, api_key="local-test-key", max_retries=0)
    session = SessionStore(workspace=workspace).create()
    async with AsyncOpenAI(
        api_key="local-test-key",
        base_url="https://trace.invalid/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle), trust_env=False),
        max_retries=0,
    ) as sdk:
        with patch("llm.providers.openai.AsyncOpenAI", return_value=sdk):
            agent = Agent(
                llm=LLM(config),
                tools=[multiply],
                session=session,
                system_prompt="你是计算助手。使用已注册的工具完成计算。",
                skill_dirs=[],
                subagent_dirs=[],
                plugin_dirs=[],
                memory_dir=False,
                task_store=False,
            )
            async for event in agent.prompt_stream(QUESTION):
                if isinstance(event, MessageEnd):
                    show("MessageEnd", event.message.model_dump(exclude_none=True))
                elif isinstance(event, MessageUpdate) and event.chunk is not None:
                    show("MessageUpdate", event.chunk.model_dump(exclude_none=True))
                elif isinstance(event, ToolExecutionStart):
                    show("ToolExecutionStart", {"tool_call_id": event.tool_call_id, "args": event.args})
                elif isinstance(event, ToolExecutionEnd):
                    show("ToolExecutionEnd", {
                        "tool_call_id": event.tool_call_id, "result": event.result, "is_error": event.is_error,
                    })
                elif isinstance(event, AgentEnd):
                    show("AgentEnd", {
                        "final_text": event.final_text, "iterations": event.iterations, "stop_reason": event.stop_reason,
                    })
                    assert event.final_text == "37 × 19 = 703。"
                    assert event.iterations == request_number == 2
                    assert event.stop_reason == "end_turn"

    for index, line in enumerate(session.path.read_text(encoding="utf-8").splitlines(), 1):
        show(f"JSONL line {index}", json.loads(line))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", action="store_true", help="Trace a three-node execute_plan call")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="agent-lab-trace-") as directory:
        asyncio.run(trace(Path(directory), plan=args.plan))
