from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

from core.context import DEFAULT_TOOL_OUTPUT_MAX_CHARS
from core.session import SessionStore
from llm.config import Config
from llm.provider import Provider
from llm.providers.registry import PROVIDER_REGISTRY

from .experiment import run_episode
from .metrics import TaskMetrics
from .policies import POLICIES
from .report import write_reports
from .tau import DEFAULT_SOURCE, HISTORICAL_FILE, REVISION, RetailBenchmark, ReplayModel, ReplayUser, load_traces


def _positive_int(value: str) -> int:
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return count


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a paired context ablation on τ-bench Retail Test.")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run all three policies and write a report")
    run.add_argument("--replay", action="store_true", help="replay published GPT-4o trajectories offline")
    run.add_argument("--benchmark-dir", type=Path, default=DEFAULT_SOURCE)
    run.add_argument("--out", type=Path, help="new output directory (default: .agent-lab/eval/<run id>)")
    selection = run.add_mutually_exclusive_group()
    selection.add_argument("--task-ids", type=int, nargs="+", help="zero-based Retail Test task IDs")
    selection.add_argument("--long-min-turns", type=_positive_int, help="minimum model turns in published trial 0")
    run.add_argument("--trials", type=_positive_int, default=1)
    run.add_argument("--seed", type=int, default=0, help="seed for policy execution order")
    run.add_argument("--max-turns", type=_positive_int, default=30)
    run.add_argument("--context-budget", type=_positive_int, default=8_192)
    run.add_argument("--keep-recent-tokens", type=_positive_int, default=2_048)
    run.add_argument("--spill-chars", type=_positive_int, default=DEFAULT_TOOL_OUTPUT_MAX_CHARS)
    run.add_argument("--provider", choices=("openai", "deepseek"), default="openai")
    run.add_argument("--model", help="agent and summarizer model in live mode")
    run.add_argument("--user-provider", choices=("openai", "deepseek"))
    run.add_argument("--user-model", help="user simulator model (defaults to --model)")
    run.add_argument("--temperature", type=float, default=0.0)
    run.add_argument("--max-output-tokens", type=_positive_int, default=2_048)
    report = commands.add_parser("report", help="regenerate the report from an existing run's JSONL")
    report.add_argument("directory", type=Path)
    return parser


def _config(provider: str, model: str, args: argparse.Namespace) -> Config:
    prefix = provider.upper()
    key = os.environ.get(f"{prefix}_API_KEY")
    if not key:
        raise ValueError(f"Live mode requires {prefix}_API_KEY in the local environment")
    return Config(
        provider=provider,
        model=model,
        api_key=key,
        base_url=os.environ.get(f"{prefix}_BASE_URL"),
        temperature=args.temperature,
        max_tokens=args.max_output_tokens,
        timeout=90,
        max_retries=0,
    )


async def _run(args: argparse.Namespace, configs: tuple[Config, Config] | None) -> int:
    mode = "replay" if args.replay else "live"
    agent_config, user_config = configs or (None, None)
    benchmark = RetailBenchmark(args.benchmark_dir)
    traces = load_traces(args.benchmark_dir) if args.replay or args.long_min_turns else {}
    task_ids = sorted(set(args.task_ids)) if args.task_ids else list(range(benchmark.task_count))
    if args.long_min_turns:
        task_ids = [task for task in task_ids if traces[task, 0].turns >= args.long_min_turns]
    if not task_ids or task_ids[0] < 0 or task_ids[-1] >= benchmark.task_count:
        raise ValueError(f"Select Retail Test task IDs between 0 and {benchmark.task_count - 1}")
    cases = [(task, trial) for task in task_ids for trial in range(args.trials)]
    if args.replay and any(case not in traces for case in cases):
        raise ValueError("Published GPT-4o Retail replays contain trials 0–3")

    run_id = uuid4().hex
    output = (args.out or Path(".agent-lab/eval") / run_id[:12]).resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "run_id": run_id,
        "benchmark": "tau-bench/retail/test",
        "benchmark_revision": REVISION,
        "mode": mode,
        "history_file": HISTORICAL_FILE if traces else None,
        "task_ids": task_ids,
        "long_min_turns": args.long_min_turns,
        "trials": args.trials,
        "policy_order_seed": args.seed,
        "max_turns": args.max_turns,
        "context_budget": args.context_budget,
        "keep_recent_tokens": args.keep_recent_tokens,
        "spill_chars": args.spill_chars,
        "provider": agent_config.provider if agent_config else None,
        "model": agent_config.model if agent_config else None,
        "user_provider": user_config.provider if user_config else None,
        "user_model": user_config.model if user_config else None,
        "temperature": args.temperature if agent_config else None,
        "max_output_tokens": args.max_output_tokens if agent_config else None,
        "openai_sdk_version": version("openai"),
        "litellm_version": version("litellm"),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    sessions = SessionStore(root=output / "sessions", workspace=Path.cwd())
    rng = random.Random(args.seed)
    rows = []
    agent_client: Provider | None = None
    user_client: Provider | None = None
    try:
        if agent_config and user_config:
            agent_client = PROVIDER_REGISTRY[agent_config.provider](agent_config)
            user_client = PROVIDER_REGISTRY[user_config.provider](user_config)
        with (output / "tasks.jsonl").open("w", encoding="utf-8") as handle:
            for task_id, trial in cases:
                order = list(POLICIES)
                rng.shuffle(order)
                for policy in order:
                    metrics = TaskMetrics()
                    if args.replay:
                        trace = traces[task_id, trial]
                        user = ReplayUser(trace)
                        client = ReplayModel(trace)
                        model = "gpt-4o-retail-replay"
                    else:
                        user = benchmark.model_user(user_client, user_config.model, metrics.user)
                        client = agent_client
                        model = agent_config.model
                    row = await run_episode(
                        benchmark.episode(task_id, user), client, model, metrics, sessions,
                        task_id=task_id, trial=trial, policy=policy, run_id=run_id,
                        max_turns=args.max_turns, context_budget=args.context_budget,
                        keep_recent_tokens=args.keep_recent_tokens, spill_chars=args.spill_chars,
                    )
                    if args.replay:
                        row["historical_reward"] = trace.reward
                    rows.append(row)
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    handle.flush()
                print(f"[{len(rows)}/{len(cases) * len(POLICIES)}] task {task_id}, trial {trial}", flush=True)
    finally:
        if agent_client is not None:
            await agent_client.aclose()
        if user_client is not None:
            user_client.close()
        write_reports(output, manifest, rows)
        print(output / "report.md")
    return int(any(row["stop_reason"] == "error" for row in rows))


def main() -> int:
    parser = _parser()
    args = parser.parse_args()
    try:
        if args.command == "run":
            if args.keep_recent_tokens >= args.context_budget * 4 // 5:
                raise ValueError("--keep-recent-tokens must be smaller than 80% of --context-budget")
            configs = None
            if not args.replay:
                if not args.model:
                    raise ValueError("Live mode requires --model")
                configs = (
                    _config(args.provider, args.model, args),
                    _config(args.user_provider or args.provider, args.user_model or args.model, args),
                )
            return asyncio.run(_run(args, configs))
        directory = args.directory
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        with (directory / "tasks.jsonl").open(encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
        write_reports(directory, manifest, rows)
        print((directory / "report.md").resolve())
        return 0
    except ModuleNotFoundError as exc:
        if exc.name != "litellm":
            raise
        parser.error("Install the pinned benchmark dependency with uv run --with 'litellm==1.80.17' (see eval/README.md)")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
