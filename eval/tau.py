from __future__ import annotations

import hashlib
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.tools import Tool, ToolResult
from llm.events import StreamDoneEvent
from llm.models import Message, Response, ToolCall, TurnOutcome
from llm.provider import Provider

from .metrics import UsageTotals, serialize_prompt

REVISION = "59a200c6d575d595120f1cb70fea53cef0632f6b"
DEFAULT_SOURCE = Path(".agent-lab/benchmarks") / f"tau-bench-{REVISION}"
HISTORICAL_FILE = "historical_trajectories/gpt-4o-retail.json"


@dataclass(frozen=True)
class ReplayTrace:
    messages: list[dict[str, Any]]
    reward: float

    @property
    def turns(self) -> int:
        return sum(message["role"] == "assistant" for message in self.messages)


def load_traces(source: Path) -> dict[tuple[int, int], ReplayTrace]:
    with (source / HISTORICAL_FILE).open(encoding="utf-8") as handle:
        return {
            (row["task_id"], row["trial"]): ReplayTrace(row["traj"], row["reward"])
            for row in json.load(handle)
        }


class ReplayExhausted(RuntimeError):
    pass


class ReplayUser:
    def __init__(self, trace: ReplayTrace):
        self.messages = [message["content"] for message in trace.messages if message["role"] == "user"]

    def reset(self, instruction: str | None = None) -> str:
        self.remaining = iter(self.messages)
        return self.step("")

    def step(self, content: str) -> str:
        message = next(self.remaining, None)
        if message is None:
            raise ReplayExhausted("No remaining user messages in the published trajectory")
        return message

    def get_total_cost(self) -> float:
        return 0.0


def _estimate_usage(prompt: str, output: str) -> dict[str, int]:
    return {"prompt_tokens": (len(prompt) + 3) // 4, "completion_tokens": (len(output) + 3) // 4}


class ReplayModel:
    def __init__(self, trace: ReplayTrace):
        self.assistant = iter(message for message in trace.messages if message["role"] == "assistant")

    async def astream_events(self, messages: list[Message], *, model: str, tools=None, **kwargs):
        original = next(self.assistant, None)
        if original is None:
            raise ReplayExhausted("No remaining assistant messages in the published trajectory")
        calls = [ToolCall.model_validate(call) for call in original.get("tool_calls") or []]
        response = Response(
            model=model,
            content=original.get("content") or "",
            tool_calls=calls or None,
            finish_reason="tool_calls" if calls else "stop",
            usage=_estimate_usage(serialize_prompt(messages, tools), json.dumps(original, ensure_ascii=False)),
        )
        yield StreamDoneEvent(response.to_message(), response.usage)

    async def achat(self, messages: list[Message], *, model: str, **kwargs) -> Response:
        transcript = messages[-1].text_content
        digest = hashlib.sha256(transcript.encode("utf-8")).hexdigest()[:16]
        content = f"<summary>Transcript {digest}\n{transcript[-600:]}</summary>"
        return Response(
            model=model,
            content=content,
            finish_reason="stop",
            usage=_estimate_usage(serialize_prompt(messages), content),
        )


class RetailEpisode:
    def __init__(self, env: Any, action_type: type, respond_action: str):
        self.env = env
        self.action_type = action_type
        self.respond_action = respond_action
        self.terminal = None
        self.tools = [self._wrap_tool(tool["function"]) for tool in env.tools_info]

    def start(self, task_id: int) -> str:
        return self.env.reset(task_index=task_id).observation

    def respond(self, content: str) -> str:
        return self._step(self.respond_action, {"content": content}).observation

    def _step(self, name: str, args: dict[str, Any]) -> Any:
        result = self.env.step(self.action_type(name=name, kwargs=args))
        if result.done:
            self.terminal = result
        return result

    def _wrap_tool(self, function: dict[str, Any]) -> Tool:
        name = function["name"]

        def invoke(args: dict[str, Any]) -> ToolResult:
            if self.terminal is not None:
                return ToolResult(ok=False, error="The benchmark episode has ended")
            result = self._step(name, args)
            if result.observation.startswith("Error:"):
                return ToolResult(ok=False, error=result.observation, terminate=result.done)
            return ToolResult(ok=True, data=result.observation, terminate=result.done)

        parameters = function["parameters"]
        return Tool(
            invoke,
            name=name,
            description=function["description"],
            # Retail tools have fixed Python keyword signatures.
            raw_schema={"additionalProperties": False, **parameters},
        )


class RetailBenchmark:
    def __init__(self, source: Path):
        if not (source / "tau_bench/envs/retail/tasks_test.py").is_file():
            raise ValueError(f"Set up the pinned τ-bench checkout first (see eval/README.md): {source}")
        sys.path.insert(0, str(source.resolve()))
        os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
        from tau_bench.envs.retail import MockRetailDomainEnv
        from tau_bench.envs.retail.tasks_test import TASKS_TEST
        from tau_bench.envs.user import LLMUserSimulationEnv
        from tau_bench.types import RESPOND_ACTION_NAME, Action

        self.env_type = MockRetailDomainEnv
        self.task_count = len(TASKS_TEST)
        self.respond_action = RESPOND_ACTION_NAME
        self.action_type = Action
        self.user_type = LLMUserSimulationEnv

    def episode(self, task_id: int, user: Any) -> RetailEpisode:
        env = self.env_type(task_index=task_id, user_strategy="human")
        env.user = user
        return RetailEpisode(env, self.action_type, self.respond_action)

    def model_user(self, client: Provider, model: str, usage: UsageTotals) -> Any:
        class User(self.user_type):
            # The upstream constructor generates a message before a task is assigned.
            def __init__(self):
                self.messages = []

            def generate_next_message(self, messages):
                usage.requests += 1
                response = client.chat([Message(**message) for message in messages], model=model)
                usage.record(response.usage)
                if response.outcome != TurnOutcome.COMPLETED or not response.content.strip():
                    raise RuntimeError(f"User model did not complete a message ({response.outcome.value})")
                messages.append({"role": "assistant", "content": response.content})
                return response.content

            def get_total_cost(self) -> float:
                return 0.0

        return User()
