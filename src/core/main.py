# pyright: reportUnusedCallResult=false
"""用三个独立会话演示流式输出和并发工具调用。运行命令为 uv run python -m core.main。"""

from __future__ import annotations

import asyncio
import contextlib
import os
import sys
from datetime import datetime
from typing import Any


from core.agent import Agent
from core.events import (
    AgentEnd,
    Event,
    MessageUpdate,
    ToolExecutionEnd,
    ToolExecutionStart,
    TurnStart,
)
from core.session import SessionStore
from core.tools import tool
from llm.client import LLM
from llm.config import Config

QUESTIONS = [
    "Use the multiply tool to calculate 37 times 19.",
    "What time is it now?",
    "What's the weather like in Tokyo and Paris?",
]


@tool(is_parallel_safe=True)
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b


@tool(is_parallel_safe=True)
def get_current_time() -> str:
    """Get the current date and time."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@tool(is_parallel_safe=True)
def get_weather(city: str) -> str:
    """Get the weather for a city (simulated data)."""
    return f"{city}: sunny, 22°C (simulated)"


TOOLS = [multiply, get_current_time, get_weather]

# 演示应用自行提供系统提示，运行时不预设助手角色。
DEMO_SYSTEM_PROMPT = "You are a helpful assistant. Use the available tools when they help; answer directly when they don't."


def print_events(event: Event) -> None:
    """将运行事件转换为终端输出。"""
    if isinstance(event, TurnStart):
        print(f"\n[round {event.iteration}]")
    elif isinstance(event, MessageUpdate):
        if event.chunk and getattr(event.chunk, "content", None):
            sys.stdout.write(event.chunk.content)
            sys.stdout.flush()
    elif isinstance(event, ToolExecutionStart):
        print(f"\n  [Tool] {event.tool_name}({event.args})")
    elif isinstance(event, ToolExecutionEnd):
        print(f"  [Obs] {event.result}")
    elif isinstance(event, AgentEnd):
        print(f"\n[End] stop_reason={event.stop_reason}, iterations={event.iterations}")


def build_llm() -> LLM:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is missing. Configure it in environment variables or auth credentials."
        )
    options: dict[str, Any] = {"provider": "openai", "api_key": api_key}
    if base_url := os.getenv("OPENAI_BASE_URL"):
        options["base_url"] = base_url
    if model := os.getenv("OPENAI_MODEL"):
        options["model"] = model
    return LLM(config=Config(**options))


async def amain() -> None:
    llm = build_llm()
    store = SessionStore()
    for question in QUESTIONS:
        print(f"\n{'=' * 20} 问题: {question} {'=' * 20}")
        session = store.create()
        agent = Agent(
            llm=llm,
            tools=TOOLS,
            session=session,
            system_prompt=DEMO_SYSTEM_PROMPT,
        )
        agent.subscribe(print_events)
        answer = await agent.run(question)
        if answer is None:
            print("（未得到最终回答）")
        else:
            print(f"\n[Answer] {answer}")


def _force_utf8_streams() -> None:
    for stream in (sys.stdout, sys.stderr):
        if (
            stream
            and getattr(stream, "encoding", "").lower().replace("-", "") != "utf8"
        ):
            with contextlib.suppress(Exception):
                stream.reconfigure(
                    encoding="utf-8", errors="replace"
                )  # pyright: ignore[reportAttributeAccessIssue]


def main() -> None:
    _force_utf8_streams()
    asyncio.run(amain())


if __name__ == "__main__":
    main()
