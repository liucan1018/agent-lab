"""修复模型请求中的工具调用配对，保留原始会话记录。"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from llm.models import Message

_INTERRUPTED_TOOL_RESULT = "Tool call interrupted by user"

__all__ = [
    "ToolHistoryRepair",
    "clean_provider_context",
    "repair_tool_history",
]


@dataclass(frozen=True, slots=True)
class ToolHistoryRepair:
    """修复后的消息及各类变更计数。"""

    messages: tuple[Message, ...]
    changed: bool = False
    synthesized_results: int = 0
    dropped_orphan_results: int = 0
    dropped_duplicate_results: int = 0
    reordered_results: int = 0

    def diagnostic_data(self) -> dict[str, int]:
        """返回 JSON 友好的诊断计数字典。"""
        return {
            "synthesizedResults": self.synthesized_results,
            "droppedOrphanResults": self.dropped_orphan_results,
            "droppedDuplicateResults": self.dropped_duplicate_results,
            "reorderedResults": self.reordered_results,
        }


def _get_tool_calls(msg: Message) -> list[dict[str, Any]]:
    """提取 assistant 消息中包含的 tool_calls 列表。"""
    if msg.role == "assistant" and msg.metadata:
        calls = msg.metadata.get("tool_calls")
        if isinstance(calls, list):
            out: list[dict[str, Any]] = []
            for c in calls:
                if isinstance(c, dict):
                    out.append(c)
                elif hasattr(c, "model_dump"):
                    out.append(c.model_dump())
            return out
    return []


def _get_tool_call_id(msg: Message) -> str | None:
    """提取 tool 消息绑定的 tool_call_id。"""
    if msg.role == "tool" and msg.metadata:
        tid = msg.metadata.get("tool_call_id")
        if tid is not None:
            return str(tid)
    return None


def _call_id(call: dict[str, Any]) -> str:
    raw = call.get("id")
    return "" if raw is None else str(raw)


def repair_tool_history(messages: Sequence[Message]) -> ToolHistoryRepair:
    """按调用顺序重建相邻的结果消息，缺失时补入中断结果。"""
    call_occurrences: list[tuple[tuple[int, int], dict[str, Any], int]] = []
    for msg_idx, message in enumerate(messages):
        calls = _get_tool_calls(message)
        for offset, call in enumerate(calls, start=1):
            call_occurrences.append(((msg_idx, offset), call, msg_idx + offset))

    results_by_id: dict[str, list[tuple[int, Message]]] = defaultdict(list)
    for msg_idx, message in enumerate(messages):
        tid = _get_tool_call_id(message)
        if tid is not None:
            results_by_id[tid].append((msg_idx, message))

    selected_results: dict[tuple[int, int], tuple[int | None, Message]] = {}
    used_result_positions: set[int] = set()
    synthesized_results = 0

    # 先保留位置正确的配对，防止其他轮次重复使用同一个 ID 时抢走对应结果。
    for occurrence, call, expected_pos in call_occurrences:
        if expected_pos >= len(messages):
            continue
        candidate = messages[expected_pos]
        if _get_tool_call_id(candidate) == _call_id(call):
            selected_results[occurrence] = (expected_pos, candidate)
            used_result_positions.add(expected_pos)

    for occurrence, call, _ in call_occurrences:
        if occurrence in selected_results:
            continue
        call_id = _call_id(call)
        candidates = results_by_id.get(call_id, [])

        matched_pos: int | None = None
        matched_msg: Message | None = None

        # 优先匹配调用之后的真实结果，再考虑其他未使用的同 ID 结果。
        for cand_pos, cand_msg in candidates:
            if cand_pos in used_result_positions:
                continue
            if (
                cand_pos > occurrence[0]
                and cand_msg.content != _INTERRUPTED_TOOL_RESULT
            ):
                matched_pos, matched_msg = cand_pos, cand_msg
                break

        if matched_msg is None:
            for cand_pos, cand_msg in candidates:
                if cand_pos not in used_result_positions:
                    matched_pos, matched_msg = cand_pos, cand_msg
                    break

        if matched_msg is not None and matched_pos is not None:
            selected_results[occurrence] = (matched_pos, matched_msg)
            used_result_positions.add(matched_pos)
        else:
            tool_name = call.get("name") or call.get("function", {}).get("name")
            meta: dict[str, Any] = {"tool_call_id": call_id, "is_error": True}
            if tool_name:
                meta["tool_name"] = str(tool_name)
            synthetic = Message(
                role="tool",
                content=_INTERRUPTED_TOOL_RESULT,
                metadata=meta,
            )
            selected_results[occurrence] = (None, synthetic)
            synthesized_results += 1

    repaired: list[Message] = []
    all_called_ids = {str(call.get("id", "")) for _, call, _ in call_occurrences}
    dropped_orphan_results = 0
    dropped_duplicate_results = 0
    reordered_results = 0

    for msg_idx, message in enumerate(messages):
        if message.role == "tool":
            tid = _get_tool_call_id(message)
            if msg_idx not in used_result_positions:
                if tid not in all_called_ids:
                    dropped_orphan_results += 1
                else:
                    dropped_duplicate_results += 1
                continue
            # 选中的结果统一插在对应助手消息之后，原位置无需保留。
            continue

        repaired.append(message)
        if message.role == "assistant":
            calls = _get_tool_calls(message)
            for offset, _ in enumerate(calls, start=1):
                occ = (msg_idx, offset)
                orig_pos, tool_res = selected_results[occ]
                expected_pos = msg_idx + offset
                if orig_pos != expected_pos:
                    reordered_results += 1
                repaired.append(tool_res)

    changed = len(repaired) != len(messages) or any(
        r != o for r, o in zip(repaired, messages, strict=False)
    )

    return ToolHistoryRepair(
        messages=tuple(repaired),
        changed=changed,
        synthesized_results=synthesized_results,
        dropped_orphan_results=dropped_orphan_results,
        dropped_duplicate_results=dropped_duplicate_results,
        reordered_results=reordered_results,
    )


def clean_provider_context(messages: Sequence[Message]) -> list[Message]:
    """过滤中断后既无正文又无工具调用的空回复，再修复工具配对。"""
    replayable = tuple(
        m
        for m in messages
        if not (
            m.role == "assistant"
            and bool(
                m.metadata
                and m.metadata.get("stop_reason") in {"error", "aborted", "cancelled"}
            )
            and not m.content
            and not _get_tool_calls(m)
        )
    )
    return list(repair_tool_history(replayable).messages)
