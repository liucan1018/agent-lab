from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from .metrics import ratio
from .policies import POLICIES

LABELS = {"full": "A · 完整历史", "rolling": "B · 滚动摘要", "epoch": "C · Epoch"}


def _aggregate(rows: list[dict], expected: int) -> dict[str, Any]:
    scored = [row["pass_at_1"] for row in rows if row["pass_at_1"] is not None]
    totals = [row["total_tokens"] for row in rows if row["total_tokens"] is not None]
    calls = sum(row["tool_calls"] for row in rows)
    format_errors = sum(row["tool_format_errors"] for row in rows)
    argument_errors = sum(row["tool_argument_errors"] for row in rows)
    cache_reports = sum(row["agent"]["cache_reports"] for row in rows)
    agent_requests = sum(row["agent"]["requests"] for row in rows)
    return {
        "expected": expected,
        "recorded": len(rows),
        "scored": len(scored),
        "pass_at_1": ratio(sum(scored), len(scored)),
        "avg_turns": ratio(sum(row["turns"] for row in rows), len(rows)),
        "tool_calls": calls,
        "tool_format_error_rate": ratio(format_errors, calls),
        "tool_argument_error_rate": ratio(argument_errors, calls),
        "tool_error_rate": ratio(format_errors + argument_errors, calls),
        "total_tokens": sum(totals) if rows and len(totals) == len(rows) else None,
        "task_token_coverage": ratio(len(totals), len(rows)),
        "agent_cache_report_coverage": ratio(cache_reports, agent_requests),
        "cache_hit_rate": ratio(
            sum(row["agent"]["cache_read_tokens"] for row in rows),
            sum(row["agent"]["cache_prompt_tokens"] for row in rows),
        ),
        "prefix_reuse": ratio(sum(row["shared_prefix_chars"] for row in rows), sum(row["prompt_chars"] for row in rows)),
        "summary_calls": sum(row["summary"]["requests"] for row in rows),
        "compactions": sum(row["compactions"] for row in rows),
        "persisted_outputs": sum(row["persisted_outputs"] for row in rows),
        "preview_turns": sum(row["preview_turns"] for row in rows),
        "replay_reward_mismatches": sum(
            "historical_reward" in row and row["reward"] is not None and row["reward"] != row["historical_reward"]
            for row in rows
        ),
    }


def _paired_ci(deltas: list[float]) -> list[float] | None:
    if len(deltas) < 2 or min(deltas) == max(deltas):
        return None
    rng = random.Random(0)
    samples = sorted(mean(rng.choices(deltas, k=len(deltas))) for _ in range(2_000))
    return [samples[50], samples[1949]]


def summarize(manifest: dict, rows: list[dict]) -> dict[str, Any]:
    expected = {(task, trial) for task in manifest["task_ids"] for trial in range(manifest["trials"])}
    groups = {policy: [row for row in rows if row["policy"] == policy] for policy in POLICIES}
    stats = {policy: _aggregate(group, len(expected)) for policy, group in groups.items()}
    pairs = {
        policy: {(row["task_id"], row["trial"]): row["pass_at_1"] for row in group}
        for policy, group in groups.items()
    }
    comparisons = {}
    for baseline in ("full", "rolling"):
        control, epoch = stats[baseline], stats["epoch"]
        paired = all(
            len(groups[policy]) == len(expected)
            and pairs[policy].keys() == expected
            and None not in pairs[policy].values()
            for policy in (baseline, "epoch")
        )
        if not paired:
            continue
        task_deltas = defaultdict(list)
        for task, trial in sorted(expected):
            task_deltas[task].append(pairs["epoch"][task, trial] - pairs[baseline][task, trial])
        delta = [mean(values) for values in task_deltas.values()]
        comparisons[baseline] = {
            "pass_at_1_delta": mean(delta),
            "pass_at_1_ci_95": _paired_ci(delta) if manifest["mode"] == "live" else None,
            "cache_hit_delta": (
                epoch["cache_hit_rate"] - control["cache_hit_rate"]
                if all(stat["agent_cache_report_coverage"] == 1 and stat["cache_hit_rate"] is not None
                       for stat in (control, epoch))
                else None
            ),
            "token_reduction": (
                1 - epoch["total_tokens"] / control["total_tokens"]
                if control["total_tokens"] and epoch["total_tokens"] is not None else None
            ),
        }
    return {"manifest": manifest, "policies": stats, "epoch_vs_baseline": comparisons}


def _percent(value: float | None) -> str:
    return "—" if value is None else f"{value:.2%}"


def _points(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:+.2f} pp"


def render_markdown(summary: dict) -> str:
    manifest = summary["manifest"]
    replay = manifest["mode"] == "replay"
    lines = ["# τ-bench Retail Test · 上下文消融", ""]
    if replay:
        lines.append(
            "**公开轨迹回放。** 模拟用户与助手复用历史消息，工具在官方环境中重新执行并由官方评分器打分。"
            "Token 为字符估算。Provider 缓存用量未测。"
        )
    else:
        lines.append(f"**在线模型。** Agent `{manifest['model']}`，用户模拟器 `{manifest['user_model']}`。")
    lines.extend([
        "",
        f"任务数 **{len(manifest['task_ids'])}**，每任务每策略 **{manifest['trials']}** 次，轮次上限 **{manifest['max_turns']}**。",
        f"预算 **{manifest['context_budget']:,}** token，近期保留 **{manifest['keep_recent_tokens']:,}** token，"
        f"落盘阈值 **{manifest['spill_chars']:,}** 字符。",
        "",
        "| 策略 | 已评分 / 计划 | Pass@1 | 格式 / 参数错误率 | Avg Turns | 总 Token | Cache 命中率 | 公共前缀 | 摘要调用 | 预览轮次 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    incomplete = []
    for policy, stat in summary["policies"].items():
        tokens = "—" if stat["total_tokens"] is None else f"{stat['total_tokens']:,}"
        turns = "—" if stat["avg_turns"] is None else f"{stat['avg_turns']:.2f}"
        lines.append(
            f"| {LABELS[policy]} | {stat['scored']} / {stat['expected']} | {_percent(stat['pass_at_1'])} | "
            f"{_percent(stat['tool_format_error_rate'])} / {_percent(stat['tool_argument_error_rate'])} | {turns} | "
            f"{tokens} | {_percent(stat['cache_hit_rate'])} | {_percent(stat['prefix_reuse'])} | "
            f"{stat['summary_calls']} | {stat['preview_turns']} |"
        )
        if not replay and stat["agent_cache_report_coverage"] != 1:
            incomplete.append(f"{LABELS[policy]} {_percent(stat['agent_cache_report_coverage'])}")

    if incomplete:
        lines.extend(["", f"Provider Cache 用量回传覆盖率为 {'、'.join(incomplete)}。"])
    if any(stat["total_tokens"] is None for stat in summary["policies"].values()):
        lines.extend(["", "缺少完整用量的策略总 Token 标为 —，各来源的回传数见 `summary.json` 和 `tasks.jsonl`。"])
    if replay:
        mismatches = sum(stat["replay_reward_mismatches"] for stat in summary["policies"].values())
        lines.extend(["", f"与发布轨迹的原始奖励不一致的任务运行数为 **{mismatches}**。"])
    if summary["epoch_vs_baseline"]:
        lines.extend([
            "", "## Epoch 相对基线的变化", "",
            "| 比较基线 | Δ Pass@1 | 95% CI | Δ Cache 命中率 | 总 Token 降幅 |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ])
        for baseline, item in summary["epoch_vs_baseline"].items():
            ci = item["pass_at_1_ci_95"]
            interval = f"[{_points(ci[0])}, {_points(ci[1])}]" if ci is not None else "—"
            lines.append(
                f"| {LABELS[baseline]} | {_points(item['pass_at_1_delta'])} | {interval} | "
                f"{_points(item['cache_hit_delta'])} | {_percent(item['token_reduction'])} |"
            )
    return "\n".join(lines) + "\n"


def write_reports(output: Path, manifest: dict, rows: list[dict]) -> None:
    summary = summarize(manifest, rows)
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "report.md").write_text(render_markdown(summary), encoding="utf-8")
