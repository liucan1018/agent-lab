"""管理会话标题、检索、脱敏导出和分支操作。"""

from __future__ import annotations

import re
from typing import Any, Literal

from core.session.entries import MessageEntry
from core.session.session import Session
from core.session.store import SessionStore
from llm.models import Message

from .schemas import TimelineMessage, TimelineToolCall, extract_text_content

_ATTACHMENT_SPLIT_RE = re.compile(r"\n{1,2}附件\s+[^\n]+\n[\s\S]*$", re.MULTILINE)
_CONTEXT_REF_RE = re.compile(r"<context_ref\b[^>]*>[\s\S]*?</context_ref>", re.IGNORECASE)
_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{8,}\b"), "[已脱敏]"),
    (re.compile(r"(?i)\b(Bearer\s+)[A-Za-z0-9._\-]{8,}"), r"\1[已脱敏]"),
    (re.compile(r"(?i)\b(api[_-]?key|access[_-]?token|secret[_-]?key|password)\s*[:=]\s*['\"]?[^\s'\",;]{6,}['\"]?"), r"\1=[已脱敏]"),
)

DISK_NON_MODIFICATION_NOTICE = "回退或分叉会话仅调整对话记录指针，不会修改或撤销磁盘上的工作区源码文件。"


def redact_secrets(text: str) -> str:
    """遮蔽标题、检索片段和导出内容中疑似凭据的文本。"""
    result = text
    for pattern, repl in _SECRET_PATTERNS:
        result = pattern.sub(repl, result)
    return result


def strip_attachment_and_refs(text: str, *, placeholder: str = "") -> tuple[str, bool]:
    """剥离用户消息中的附件正文与显式引用文件正文。"""
    stripped = text
    had_extra = False
    if _ATTACHMENT_SPLIT_RE.search(stripped):
        stripped = _ATTACHMENT_SPLIT_RE.sub(f"\n\n{placeholder}" if placeholder else "", stripped)
        had_extra = True
    if _CONTEXT_REF_RE.search(stripped):
        stripped = _CONTEXT_REF_RE.sub(placeholder, stripped)
        had_extra = True
    return stripped.strip(), had_extra


def generate_local_title(first_user_message: str, *, max_len: int = 42) -> str:
    """从首条消息生成脱敏短标题，排除附件正文。"""
    body, _ = strip_attachment_and_refs(first_user_message)
    if not body:
        body = first_user_message.splitlines()[0] if first_user_message.splitlines() else ""
    body = redact_secrets(body)
    compact = re.sub(r"\s+", " ", body).strip()
    if not compact:
        return "新对话"
    if len(compact) <= max_len:
        return compact
    return compact[: max_len - 1].rstrip() + "…"


def _extract_tool_call_ids(msg: Message) -> list[str]:
    meta = msg.metadata or {}
    raw_calls = meta.get("tool_calls") or []
    ids: list[str] = []
    if isinstance(raw_calls, list):
        for raw in raw_calls:
            if isinstance(raw, dict):
                cid = str(raw.get("id") or "")
            else:
                cid = str(getattr(raw, "id", "") or "")
            if cid:
                ids.append(cid)
    return ids


def validate_branch_point(session: Session, entry_id: str) -> tuple[bool, str | None]:
    """检查从根到指定节点的路径上是否还有缺少结果的工具调用。"""
    if entry_id not in session.tree.entries:
        return False, f"未找到会话节点：{entry_id}"
    path = [e for e in session.tree.get_path_to_entry(entry_id) if isinstance(e, MessageEntry)]
    if not path:
        return False, "该节点不包含有效消息记录"

    unpaired: list[str] = []
    for entry in path:
        msg = entry.message
        if msg.role == "assistant":
            if unpaired:
                return False, "该位置前存在未配对的工具调用结果，无法作为安全分支点"
            unpaired = _extract_tool_call_ids(msg)
        elif msg.role == "tool":
            call_id = str((msg.metadata or {}).get("tool_call_id") or "")
            if call_id in unpaired:
                unpaired.remove(call_id)
        else:
            if unpaired:
                return False, "该位置前存在未配对的工具调用结果，无法作为安全分支点"

    if unpaired:
        return False, f"工具调用尚未配对完成（缺失结果：{', '.join(unpaired)}），不能在此位置分叉或回退"
    return True, None


def is_before_compaction_floor(session: Session, entry_id: str) -> bool:
    """判断目标节点是否在压缩下限及其后代之外，因而不可回退。"""
    if session.compaction_floor is None:
        return False
    return not session._after_floor(entry_id)


def annotate_timeline_messages(session: Session, *, is_running: bool = False) -> list[TimelineMessage]:
    """将当前分支折叠为时间线，为每条消息标注分叉和回退位置。"""
    entries = session.get_current_path_message_entries(hydrate_images=False)
    timeline: list[TimelineMessage] = []
    tool_index: dict[str, TimelineToolCall] = {}
    tool_owner_msg: dict[str, TimelineMessage] = {}
    tool_last_entry: dict[str, str] = {}

    for idx, entry in enumerate(entries):
        msg = entry.message
        meta = msg.metadata or {}
        if msg.role == "tool":
            call_id = str(meta.get("tool_call_id") or "")
            result_text = extract_text_content(msg.content)
            is_error = bool(meta.get("is_error", False))
            if call_id and call_id in tool_index:
                tc = tool_index[call_id]
                tc.result = result_text
                tc.is_error = is_error
                tc.status = "error" if is_error else "completed"
                owner = tool_owner_msg.get(call_id)
                if owner is not None:
                    tool_last_entry[owner.id] = entry.id
            continue

        if msg.role not in ("user", "assistant", "system"):
            continue

        calls: list[TimelineToolCall] = []
        raw_calls = meta.get("tool_calls") or []
        if isinstance(raw_calls, list):
            for raw in raw_calls:
                if isinstance(raw, dict):
                    cid = str(raw.get("id") or f"call-{idx}-{len(calls)}")
                    cname = str(raw.get("name") or "unknown")
                    cargs = raw.get("args") if isinstance(raw.get("args"), dict) else {}
                else:
                    cid = str(getattr(raw, "id", f"call-{idx}-{len(calls)}"))
                    cname = str(getattr(raw, "name", "unknown"))
                    raw_args = getattr(raw, "args", {})
                    cargs = raw_args if isinstance(raw_args, dict) else {}
                tc = TimelineToolCall(id=cid, name=cname, args=cargs, status="completed")
                calls.append(tc)
                tool_index[cid] = tc

        item = TimelineMessage(
            id=entry.id,
            entry_id=entry.id,
            branch_entry_id=entry.id,
            role=msg.role,
            content=extract_text_content(msg.content),
            reasoning=str(meta.get("reasoning_content") or ""),
            tool_calls=calls,
            model=meta.get("model"),
            stop_reason=str(meta["stop_reason"]) if meta.get("stop_reason") else None,
            timestamp=getattr(entry, "timestamp", None),
        )
        for tc in calls:
            tool_owner_msg[tc.id] = item
        timeline.append(item)

    # 工具结果在界面上合并到助手消息中，分支切点需移到最后一条配对结果之后。
    for item in timeline:
        boundary_id = tool_last_entry.get(item.id, item.entry_id)
        item.branch_entry_id = boundary_id
        if boundary_id is None:
            continue
        valid_boundary, _ = validate_branch_point(session, boundary_id)
        before_floor = is_before_compaction_floor(session, boundary_id)
        item.before_compaction_floor = before_floor
        item.can_branch = (not is_running) and valid_boundary
        item.can_rewind = (not is_running) and valid_boundary and (not before_floor)

    return timeline


def preview_rewind(session: Session, entry_id: str, *, is_running: bool = False) -> dict[str, Any]:
    """回退前预览影响范围，校验压缩下限与工具调用配对，并明确提示不改磁盘文件。"""
    if is_running:
        return {
            "allowed": False,
            "reason": "当前会话正在运行，请先停止任务后再回退。",
            "target_entry_id": entry_id,
            "compaction_floor": session.compaction_floor,
            "entries_hidden_count": 0,
            "remaining_messages": 0,
            "disk_notice": DISK_NON_MODIFICATION_NOTICE,
        }

    valid, reason = validate_branch_point(session, entry_id)
    if not valid:
        return {
            "allowed": False,
            "reason": reason,
            "target_entry_id": entry_id,
            "compaction_floor": session.compaction_floor,
            "entries_hidden_count": 0,
            "remaining_messages": 0,
            "disk_notice": DISK_NON_MODIFICATION_NOTICE,
        }

    if is_before_compaction_floor(session, entry_id):
        return {
            "allowed": False,
            "reason": f"禁止跨越当前压缩下限（{session.compaction_floor}）回退，目标节点早于已压缩历史。",
            "target_entry_id": entry_id,
            "compaction_floor": session.compaction_floor,
            "entries_hidden_count": 0,
            "remaining_messages": 0,
            "disk_notice": DISK_NON_MODIFICATION_NOTICE,
        }

    current_entries = session.get_current_path_message_entries(hydrate_images=False)
    target_path = [e for e in session.tree.get_path_to_entry(entry_id) if isinstance(e, MessageEntry)]
    target_ids = {e.id for e in target_path}
    hidden = [e for e in current_entries if e.id not in target_ids]

    return {
        "allowed": True,
        "reason": None,
        "target_entry_id": entry_id,
        "compaction_floor": session.compaction_floor,
        "entries_hidden_count": len(hidden),
        "remaining_messages": len(target_path),
        "disk_notice": DISK_NON_MODIFICATION_NOTICE,
    }


def _make_snippet(text: str, pos: int, length: int, *, radius: int = 60) -> str:
    start = max(0, pos - radius)
    end = min(len(text), pos + length + radius)
    snippet = text[start:end].replace("\r\n", " ").replace("\n", " ")
    if start > 0:
        snippet = "…" + snippet
    if end < len(text):
        snippet = snippet + "…"
    return redact_secrets(snippet)


def search_project_sessions(
    store: SessionStore,
    query: str,
    *,
    scope: Literal["active", "archived", "all"] = "active",
    limit: int = 50,
) -> dict[str, Any]:
    """在当前项目会话内执行全文搜索，支持单独检索归档会话并返回匹配片段与原消息定位。"""
    q = query.strip()
    capped = max(1, min(limit, 200))
    metas = store.list()
    filtered_metas = [
        m
        for m in metas
        if scope == "all" or (scope == "archived" and m.archived) or (scope == "active" and not m.archived)
    ]
    if not q:
        return {"query": "", "scope": scope, "total": 0, "hits": []}

    needle = q.lower()
    hits: list[dict[str, Any]] = []

    for meta in filtered_metas:
        if len(hits) >= capped:
            break
        title = meta.name or ""
        try:
            session = Session.load(meta.path, workspace=store.workspace)
        except ValueError:
            continue

        matched_in_messages = False
        entries = session.get_current_path_message_entries(hydrate_images=False)
        visible_idx = 0
        for entry in entries:
            msg = entry.message
            if msg.role not in ("user", "assistant"):
                continue
            text = extract_text_content(msg.content)
            clean_text, _ = strip_attachment_and_refs(text)
            haystack = clean_text or text
            pos = haystack.lower().find(needle)
            if pos >= 0:
                matched_in_messages = True
                hits.append(
                    {
                        "session_id": meta.id,
                        "session_name": title or None,
                        "archived": meta.archived,
                        "pinned": meta.pinned,
                        "created_at": meta.created_at,
                        "entry_id": entry.id,
                        "message_index": visible_idx,
                        "role": msg.role,
                        "snippet": _make_snippet(haystack, pos, len(q)),
                    }
                )
                if len(hits) >= capped:
                    break
            visible_idx += 1

        if not matched_in_messages and (needle in title.lower() or needle in meta.id.lower()):
            hits.append(
                {
                    "session_id": meta.id,
                    "session_name": title or None,
                    "archived": meta.archived,
                    "pinned": meta.pinned,
                    "created_at": meta.created_at,
                    "entry_id": None,
                    "message_index": None,
                    "role": "title",
                    "snippet": redact_secrets(title or meta.id),
                }
            )

    return {"query": q, "scope": scope, "total": len(hits), "hits": hits}


def export_session_markdown(
    session: Session,
    *,
    include_reasoning: bool = False,
    include_tool_outputs: bool = False,
    include_attachments: bool = False,
) -> dict[str, Any]:
    """导出 Markdown，默认省略推理过程、原始工具输出和附件正文，并对凭据脱敏。"""
    timeline = annotate_timeline_messages(session, is_running=False)
    title = redact_secrets(session.name or f"会话 {session.id}")
    lines: list[str] = [
        f"# {title}",
        "",
        f"- 会话 ID：`{session.id}`",
        f"- 创建时间：{session.created_at}",
        "",
    ]

    excluded_reasoning = 0
    excluded_tool_outputs = 0
    excluded_attachments = 0
    exported_messages = 0

    for msg in timeline:
        if msg.role == "system":
            continue
        exported_messages += 1
        role_label = "用户" if msg.role == "user" else "助手"
        model_tag = f"（{msg.model}）" if msg.role == "assistant" and msg.model else ""
        lines.append(f"## {role_label}{model_tag}")
        lines.append("")

        if msg.role == "assistant" and msg.reasoning.strip():
            if include_reasoning:
                lines.append("### 推理过程")
                lines.append("")
                lines.append(redact_secrets(msg.reasoning.strip()))
                lines.append("")
            else:
                excluded_reasoning += 1

        body = msg.content
        if msg.role == "user":
            if not include_attachments:
                body, had_att = strip_attachment_and_refs(body, placeholder="[已排除附件与引用正文]")
                if had_att:
                    excluded_attachments += 1
        body = redact_secrets(body).strip()
        if body:
            lines.append(body)
            lines.append("")

        if msg.tool_calls:
            if include_tool_outputs:
                lines.append("### 工具调用记录")
                lines.append("")
                for tc in msg.tool_calls:
                    status = "失败" if tc.is_error else "完成"
                    lines.append(f"- `{tc.name}`（{status}）")
                    if tc.result:
                        lines.append("")
                        lines.append("```text")
                        lines.append(redact_secrets(tc.result))
                        lines.append("```")
                lines.append("")
            else:
                excluded_tool_outputs += len(msg.tool_calls)

    markdown = "\n".join(lines).rstrip() + "\n"
    safe_slug = re.sub(r"[^\w\-\u4e00-\u9fff]+", "-", title).strip("-")[:48] or session.id
    excluded_summary: list[str] = []
    if not include_reasoning:
        excluded_summary.append(f"已排除推理过程（{excluded_reasoning} 处）")
    if not include_tool_outputs:
        excluded_summary.append(f"已排除工具原始输出（{excluded_tool_outputs} 处）")
    if not include_attachments:
        excluded_summary.append(f"已排除附件正文（{excluded_attachments} 处）")

    return {
        "session_id": session.id,
        "title": title,
        "filename": f"{safe_slug}.md",
        "message_count": exported_messages,
        "options": {
            "include_reasoning": include_reasoning,
            "include_tool_outputs": include_tool_outputs,
            "include_attachments": include_attachments,
        },
        "excluded_counts": {
            "reasoning": excluded_reasoning,
            "tool_outputs": excluded_tool_outputs,
            "attachments": excluded_attachments,
        },
        "excluded_summary": excluded_summary,
        "markdown": markdown,
        "size_bytes": len(markdown.encode("utf-8")),
    }
