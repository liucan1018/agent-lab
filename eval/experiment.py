from __future__ import annotations

import asyncio
import hashlib
import traceback
from functools import partial
from pathlib import Path
from typing import Any

from core.agent import Agent
from core.events import AgentEnd
from core.retry import AutoRetryPolicy
from core.session import SessionStore

from .metrics import EventMetrics, MeasuredAgentLLM, TaskMetrics, serialize_prompt
from .policies import POLICIES
from .tau import RetailEpisode, ReplayExhausted


async def run_episode(
    episode: RetailEpisode,
    client: Any,
    model: str,
    metrics: TaskMetrics,
    sessions: SessionStore,
    *,
    task_id: int,
    trial: int,
    policy: str,
    run_id: str,
    max_turns: int,
    context_budget: int,
    keep_recent_tokens: int,
    spill_chars: int,
) -> dict[str, Any]:
    episode_key = hashlib.sha256(f"{run_id}/{task_id}/{trial}/{policy}".encode()).hexdigest()[:16]
    context_factory = partial(POLICIES[policy], tool_output_max_chars=spill_chars)
    if policy == "rolling":
        schemas = [tool.to_openai_schema() for tool in episode.tools]
        context_factory = partial(context_factory, tool_schema_tokens=(len(serialize_prompt([], schemas)) + 3) // 4)
    agent = Agent(
        llm=MeasuredAgentLLM(client, model, metrics),
        tools=episode.tools,
        session=sessions.create(),
        system_prompt=f"<!-- Evaluation episode {episode_key} -->\n\n{episode.env.wiki}",
        context_budget=context_budget,
        keep_recent_tokens=keep_recent_tokens,
        context_manager_factory=context_factory,
        max_turns=max_turns,
        skill_dirs=[],
        subagent_dirs=[],
        plugin_dirs=[],
        memory_dir=False,
        task_store=False,
        retry_policy=AutoRetryPolicy(max_retries=0),
    )
    observer = EventMetrics(episode.tools, metrics)
    stop_reason = "max_turns"
    error_type = None
    error_code = None
    error_location = None
    try:
        observation = await asyncio.to_thread(episode.start, task_id)
        while metrics.turns < max_turns:
            agent.max_turns = max_turns - metrics.turns
            end = None
            metrics.user_turns += 1
            async for event in agent.prompt_stream(observation):
                observer.observe(event)
                if isinstance(event, AgentEnd):
                    end = event
            if end is None:
                raise RuntimeError("Agent did not emit AgentEnd")
            if episode.terminal is not None:
                stop_reason = "transfer"
                break
            if end.stop_reason != "end_turn":
                stop_reason = end.stop_reason
                break
            observation = await asyncio.to_thread(episode.respond, end.final_text or "")
            if episode.terminal is not None:
                stop_reason = "user_stop"
                break
    except ReplayExhausted:
        stop_reason = "replay_exhausted"
    except Exception as exc:
        stop_reason = "error"
        error_type = type(exc).__name__
        if isinstance(exc, OSError):
            error_code = getattr(exc, "winerror", None) or exc.errno
        last_frame = traceback.extract_tb(exc.__traceback__)[-1]
        error_location = f"{Path(last_frame.filename).name}:{last_frame.lineno}"

    terminal = episode.terminal
    reward = None if stop_reason == "error" else (float(terminal.reward) if terminal is not None else 0.0)
    results_dir = agent.context_manager.results_dir
    return {
        "task_id": task_id,
        "trial": trial,
        "policy": policy,
        "session_id": agent.session.id,
        "stop_reason": stop_reason,
        "error_type": error_type,
        "error_code": error_code,
        "error_location": error_location,
        "reward": reward,
        "pass_at_1": int(reward == 1.0) if reward is not None else None,
        "persisted_outputs": len(list(results_dir.glob("*.txt"))) if results_dir is not None else 0,
        **metrics.record(),
    }
