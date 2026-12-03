"""编码助手终端界面渲染器（零外部依赖，支持流式打字机、思考过程与 diff 着色）。"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, TextIO

from core.events import (
    AgentEnd,
    AutoRetryEnd,
    AutoRetryStart,
    ContextCompacted,
    Event,
    MessageEnd,
    MessageStart,
    MessageUpdate,
    ToolExecutionEnd,
    ToolExecutionStart,
    TurnStart,
)
from core.hooks import ToolCallHook

_RESET = "\033[0m"
_BOLD = "\033[1m"
_DIM = "\033[2m"
_ITALIC = "\033[3m"
_RED = "\033[31m"
_GREEN = "\033[32m"
_YELLOW = "\033[33m"
_BLUE = "\033[34m"
_CYAN = "\033[36m"


def _supports_color(stream: TextIO) -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    isatty = getattr(stream, "isatty", None)
    return bool(callable(isatty) and isatty())


def _summarize_args(args: dict[str, Any], max_len: int = 120) -> str:
    if not args:
        return ""
    parts: list[str] = []
    for key, value in args.items():
        if key in ("content", "new_text", "old_text") and isinstance(value, str) and len(value) > 40:
            preview = f"<{len(value)} chars>"
        else:
            preview = json.dumps(value, ensure_ascii=False)
            if len(preview) > 60:
                preview = preview[:57] + "..."
        parts.append(f"{key}={preview}")
    joined = ", ".join(parts)
    return joined if len(joined) <= max_len else joined[: max_len - 3] + "..."


class TerminalRenderer:
    """将 Agent 运行时事件流渲染到终端界面。"""

    def __init__(
        self,
        stream: TextIO | None = None,
        *,
        color: bool | None = None,
        show_thinking: bool = True,
        max_tool_preview_lines: int = 18,
    ) -> None:
        self.stream: TextIO = stream or sys.stdout
        self.color = _supports_color(self.stream) if color is None else color
        self.show_thinking = show_thinking
        self.max_tool_preview_lines = max_tool_preview_lines
        self._in_text = False
        self._in_thinking = False

    def _style(self, text: str, *codes: str) -> str:
        if not self.color or not codes:
            return text
        return "".join(codes) + text + _RESET

    def _write(self, text: str) -> None:
        self.stream.write(text)
        self.stream.flush()

    def _writeln(self, text: str = "") -> None:
        self._write(text + "\n")

    def _finish_stream_line(self) -> None:
        if self._in_text or self._in_thinking:
            self._writeln()
            self._in_text = False
            self._in_thinking = False

    def render_banner(
        self,
        *,
        workspace: str,
        provider: str,
        model: str,
        session_id: str,
        approval: str,
        tool_count: int,
    ) -> None:
        """打印编码助手启动欢迎面板。"""
        title = self._style("Agent Lab Coding Assistant", _BOLD, _CYAN)
        self._writeln(f"{title}  ({provider}/{model})")
        self._writeln(
            self._style(
                f"workspace: {workspace} | session: {session_id} | approval: {approval} | tools: {tool_count}",
                _DIM,
            )
        )
        self._writeln(self._style("Type your request, or /help for commands. Ctrl+C aborts current turn.", _DIM))

    def _render_tool_output(self, result: str, *, is_error: bool) -> None:
        lines = result.splitlines()
        if not lines:
            return
        limit = self.max_tool_preview_lines
        shown = lines[:limit]
        for line in shown:
            if is_error:
                colored = self._style(line, _RED)
            elif line.startswith("+") and not line.startswith("+++"):
                colored = self._style(line, _GREEN)
            elif line.startswith("-") and not line.startswith("---"):
                colored = self._style(line, _RED)
            elif line.startswith("@@"):
                colored = self._style(line, _CYAN)
            else:
                colored = self._style(line, _DIM)
            self._writeln(f"    {colored}")
        if len(lines) > limit:
            omitted = len(lines) - limit
            self._writeln(self._style(f"    ... ({omitted} more lines)", _DIM))

    def handle_event(self, event: Event) -> None:
        """消费单个 Agent 生命周期事件并输出到终端。"""
        if isinstance(event, TurnStart):
            self._finish_stream_line()
            if event.iteration > 1:
                self._writeln(self._style(f"── turn {event.iteration} ──", _DIM))
        elif isinstance(event, MessageStart):
            self._in_text = False
            self._in_thinking = False
        elif isinstance(event, MessageUpdate):
            chunk = event.chunk
            if chunk is None:
                return
            reasoning = (chunk.metadata or {}).get("reasoning_content")
            if reasoning and self.show_thinking:
                if self._in_text:
                    self._writeln()
                    self._in_text = False
                if not self._in_thinking:
                    self._write(self._style("[thinking] ", _DIM, _ITALIC))
                    self._in_thinking = True
                self._write(self._style(str(reasoning), _DIM, _ITALIC))
            if chunk.content:
                if self._in_thinking:
                    self._writeln()
                    self._in_thinking = False
                self._in_text = True
                self._write(chunk.content)
        elif isinstance(event, MessageEnd):
            if event.message.role == "assistant":
                self._finish_stream_line()
        elif isinstance(event, ToolExecutionStart):
            self._finish_stream_line()
            arg_summary = _summarize_args(event.args)
            badge = self._style(f"▸ {event.tool_name}", _BOLD, _BLUE)
            self._writeln(f"{badge}({self._style(arg_summary, _DIM)})")
        elif isinstance(event, ToolExecutionEnd):
            status = self._style("✗ error", _RED) if event.is_error else self._style("✓ ok", _GREEN)
            self._writeln(f"  {status} {self._style(event.tool_name, _DIM)}")
            self._render_tool_output(event.result, is_error=event.is_error)
        elif isinstance(event, ContextCompacted):
            self._finish_stream_line()
            self._writeln(
                self._style(
                    f"[context compacted: {event.tokens_before} -> {event.tokens_after} tokens, "
                    f"{event.summarized_count} messages summarized]",
                    _YELLOW,
                )
            )
        elif isinstance(event, AutoRetryStart):
            self._finish_stream_line()
            self._writeln(
                self._style(
                    f"[retrying {event.attempt}/{event.max_attempts} in {event.delay_ms}ms: {event.error_message}]",
                    _YELLOW,
                )
            )
        elif isinstance(event, AutoRetryEnd):
            if not event.success:
                self._writeln(self._style(f"[retry failed: {event.final_error}]", _RED))
        elif isinstance(event, AgentEnd):
            self._finish_stream_line()
            if event.stop_reason == "cancelled":
                self._writeln(self._style("[cancelled]", _YELLOW))
            elif event.stop_reason == "blocked":
                self._writeln(self._style(f"[{event.final_text or 'blocked'}]", _YELLOW))
            elif event.stop_reason == "error":
                self._writeln(self._style(f"[error] {event.final_text or 'unknown error'}", _RED))
            elif event.stop_reason == "max_turns":
                self._writeln(self._style(f"[reached max turns: {event.iterations}]", _YELLOW))

    def prompt_approval(self, hook: ToolCallHook, input_fn=input) -> bool:
        """在终端向用户发起交互式工具执行确认。"""
        self._finish_stream_line()
        summary = _summarize_args(hook.args, max_len=160)
        self._writeln(
            self._style(f"\n[approval required] {hook.tool_name}({summary})", _BOLD, _YELLOW)
        )
        try:
            answer = input_fn("Allow this action? [y/N]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return False
        return answer in {"y", "yes"}


__all__ = ["TerminalRenderer"]
