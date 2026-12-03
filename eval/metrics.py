from __future__ import annotations

import json
import os
from collections import Counter
from collections.abc import AsyncIterator
from dataclasses import asdict, dataclass, field
from typing import Any

from jsonschema.validators import validator_for

from core.events import ContextCompacted, Event, ToolExecutionEnd, TurnEnd, TurnStart
from core.tools import Tool
from llm.events import StreamDoneEvent, StreamEvent
from llm.models import Message, Response, ToolCall, TurnOutcome
from llm.providers._chat_completions import message_to_wire


def ratio(numerator: int | float, denominator: int | float) -> float | None:
    return numerator / denominator if denominator else None


def _token_count(value: Any) -> bool:
    return type(value) is int and value >= 0


@dataclass
class UsageTotals:
    requests: int = 0
    token_reports: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cache_reports: int = 0
    cache_prompt_tokens: int = 0
    cache_read_tokens: int = 0

    def record(self, usage: dict[str, int] | None) -> None:
        usage = usage or {}
        prompt = usage.get("prompt_tokens")
        completion = usage.get("completion_tokens")
        total = usage.get("total_tokens")
        cached = usage.get("cache_read_tokens")

        if _token_count(prompt):
            self.prompt_tokens += prompt
        if _token_count(completion):
            self.completion_tokens += completion
        if not _token_count(total) and _token_count(prompt) and _token_count(completion):
            total = prompt + completion
        if _token_count(total):
            self.token_reports += 1
            self.total_tokens += total
        if _token_count(prompt) and _token_count(cached) and cached <= prompt:
            self.cache_reports += 1
            self.cache_prompt_tokens += prompt
            self.cache_read_tokens += cached


@dataclass
class TaskMetrics:
    agent: UsageTotals = field(default_factory=UsageTotals)
    summary: UsageTotals = field(default_factory=UsageTotals)
    user: UsageTotals = field(default_factory=UsageTotals)
    turns: int = 0
    user_turns: int = 0
    tool_calls: int = 0
    tool_format_errors: int = 0
    tool_argument_errors: int = 0
    tool_execution_errors: int = 0
    compactions: int = 0
    preview_turns: int = 0
    prompt_chars: int = 0
    shared_prefix_chars: int = 0

    def record(self) -> dict[str, Any]:
        usage = (self.agent, self.summary, self.user)
        return {
            **asdict(self),
            "total_tokens": (
                sum(part.total_tokens for part in usage)
                if all(part.requests == part.token_reports for part in usage)
                else None
            ),
            "cache_hit_rate": ratio(self.agent.cache_read_tokens, self.agent.cache_prompt_tokens),
            "tool_format_error_rate": ratio(self.tool_format_errors, self.tool_calls),
            "tool_argument_error_rate": ratio(self.tool_argument_errors, self.tool_calls),
            "tool_error_rate": ratio(self.tool_format_errors + self.tool_argument_errors, self.tool_calls),
            "prefix_reuse": ratio(self.shared_prefix_chars, self.prompt_chars),
        }


class EventMetrics:
    def __init__(self, tools: list[Tool], metrics: TaskMetrics):
        self.metrics = metrics
        self.validators = {}
        for tool in tools:
            schema = tool.to_openai_schema()["function"]["parameters"]
            self.validators[tool.name] = validator_for(schema)(schema)

    def observe(self, event: Event) -> None:
        if isinstance(event, TurnStart):
            self.metrics.turns += 1
        elif isinstance(event, ContextCompacted):
            self.metrics.compactions += 1
        elif isinstance(event, ToolExecutionEnd):
            self.metrics.tool_execution_errors += int(event.is_error)
        elif isinstance(event, TurnEnd) and event.message is not None:
            self._observe_calls(event.message.metadata or {})

    def _observe_calls(self, metadata: dict[str, Any]) -> None:
        calls = metadata.get("tool_calls") or []
        parsed = []
        for call in calls:
            try:
                parsed.append(ToolCall.model_validate(call))
            except ValueError:
                self.metrics.tool_format_errors += 1

        self.metrics.tool_calls += len(calls)
        ids = Counter(call.id for call in parsed)
        for call in parsed:
            if (
                metadata.get("stop_reason") != TurnOutcome.TOOL_CALLS.value
                or call.error is not None
                or not call.id
                or ids[call.id] > 1
                or call.name not in self.validators
            ):
                self.metrics.tool_format_errors += 1
            elif not self.validators[call.name].is_valid(call.args):
                self.metrics.tool_argument_errors += 1


def serialize_prompt(messages: list[Message], tools: list[dict] | None = None) -> str:
    return json.dumps(
        {"tools": tools or [], "messages": [message_to_wire(message) for message in messages]},
        ensure_ascii=False,
        separators=(",", ":"),
    )


class MeasuredAgentLLM:
    def __init__(self, client: Any, model: str, metrics: TaskMetrics):
        self.client = client
        self.model = model
        self.metrics = metrics
        self.previous_prompt = ""

    async def astream_events(
        self,
        messages: list[Message],
        *,
        tools: list[dict] | None = None,
        model: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        self.metrics.agent.requests += 1
        prompt = serialize_prompt(messages, tools)
        self.metrics.prompt_chars += len(prompt)
        self.metrics.shared_prefix_chars += len(os.path.commonprefix((prompt, self.previous_prompt)))
        self.previous_prompt = prompt
        self.metrics.preview_turns += any(
            message.role == "tool" and message.text_content.startswith("<persisted-output>\n")
            for message in messages
        )
        async for event in self.client.astream_events(
            messages, tools=tools, model=model or self.model, **kwargs
        ):
            if isinstance(event, StreamDoneEvent):
                self.metrics.agent.record(event.usage)
            yield event

    async def achat(self, messages: list[Message], **kwargs: Any) -> Response:
        self.metrics.summary.requests += 1
        response = await self.client.achat(messages, model=self.model, **kwargs)
        self.metrics.summary.record(response.usage)
        return response
