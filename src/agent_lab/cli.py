"""编码助手终端命令行入口（支持交互式 REPL 与单次执行模式）。"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

from core.events import AgentEnd
from core.loop import DEFAULT_MAX_TURNS
from llm.providers.registry import PROVIDER_REGISTRY

from .app import CodingAssistant, CodingAssistantConfig
from .ui import TerminalRenderer


def _force_utf8_streams() -> None:
    for stream in (sys.stdout, sys.stderr):
        if stream and getattr(stream, "encoding", "").lower().replace("-", "") != "utf8":
            with contextlib.suppress(Exception):
                stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-lab",
        description="Agent Lab Coding Assistant — understand code, edit files, and run commands in your workspace.",
    )
    parser.add_argument(
        "prompt",
        nargs="?",
        help="Optional one-shot instruction. Omit to start interactive REPL mode.",
    )
    parser.add_argument(
        "-w",
        "--workspace",
        type=Path,
        default=Path("."),
        help="Workspace directory root (default: current directory).",
    )
    parser.add_argument(
        "--provider",
        choices=sorted(PROVIDER_REGISTRY),
        default="openai",
        help="Model provider (default: openai).",
    )
    parser.add_argument("-m", "--model", help="Model name (defaults to provider env var or built-in default).")
    parser.add_argument("--base-url", help="Optional custom OpenAI-compatible base URL.")
    parser.add_argument("-r", "--resume", help="Resume an existing session by ID or unique prefix.")
    parser.add_argument(
        "--approval",
        choices=("auto", "safe", "ask"),
        default="safe",
        help="Tool approval policy: auto (no prompts), safe (prompt dangerous commands), ask (prompt all writes/commands).",
    )
    parser.add_argument("--no-shell", action="store_true", help="Disable the bash command execution tool.")
    parser.add_argument("--max-turns", type=int, default=DEFAULT_MAX_TURNS, help="Maximum turns per request.")
    parser.add_argument("--no-color", action="store_true", help="Disable ANSI color output.")
    parser.add_argument("--hide-thinking", action="store_true", help="Hide model reasoning/thinking deltas.")
    return parser


def _print_help(stream: TextIO) -> None:
    stream.write(
        "Commands:\n"
        "  /help                  Show this help message\n"
        "  /tools                 List active coding tools\n"
        "  /sessions              List saved sessions in this workspace\n"
        "  /resume <id_prefix>    Switch to an existing session\n"
        "  /new                   Start a fresh session\n"
        "  /clear                 Clear messages in the current session\n"
        "  /compact [focus]       Compact conversation context now\n"
        "  /exit, /quit           Exit the assistant\n"
    )
    stream.flush()


async def handle_slash_command(
    raw_line: str,
    assistant: CodingAssistant,
    stream: TextIO,
) -> bool:
    """处理 REPL 斜杠命令；返回 True 表示退出循环。"""
    parts = raw_line[1:].strip().split(maxsplit=1)
    if not parts:
        return False
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd in {"exit", "quit", "q"}:
        return True
    if cmd == "help":
        _print_help(stream)
        return False
    if cmd == "tools":
        for t in assistant.list_tools():
            desc = t.prompt_snippet or t.description
            stream.write(f"  - {t.name}: {desc}\n")
        stream.flush()
        return False
    if cmd == "sessions":
        metas = assistant.list_sessions()
        if not metas:
            stream.write("(no saved sessions)\n")
        else:
            for meta in metas[:20]:
                marker = "*" if meta.id == assistant.session.id else " "
                stream.write(f" {marker} {meta.id}  ({meta.entries} entries, {meta.created_at})\n")
        stream.flush()
        return False
    if cmd == "new":
        session = assistant.new_session()
        await assistant.initialize()
        stream.write(f"Started new session: {session.id}\n")
        stream.flush()
        return False
    if cmd == "resume":
        if not arg:
            stream.write("Usage: /resume <session_id_or_prefix>\n")
        else:
            try:
                session = assistant.resume_session(arg)
                await assistant.initialize()
                stream.write(f"Resumed session: {session.id}\n")
            except ValueError as exc:
                stream.write(f"Error: {exc}\n")
        stream.flush()
        return False
    if cmd == "clear":
        assistant.reset()
        stream.write("Cleared current session history.\n")
        stream.flush()
        return False
    if cmd == "compact":
        await assistant.compact(instructions=arg or None)
        stream.write("Context compaction completed.\n")
        stream.flush()
        return False

    # 透传至扩展注册的自定义命令
    try:
        result = await assistant.agent.extension_manager.ahandle_command(cmd, arg or None)
        if result is not None:
            stream.write(f"{result}\n")
    except ValueError:
        stream.write(f"Unknown command: /{cmd}. Type /help for available commands.\n")
    stream.flush()
    return False


async def run_turn(
    assistant: CodingAssistant,
    prompt: str,
    renderer: TerminalRenderer,
) -> AgentEnd | None:
    """执行单轮对话并通过渲染器流式输出。"""
    final_event: AgentEnd | None = None
    try:
        async for event in assistant.prompt_stream(prompt):
            renderer.handle_event(event)
            if isinstance(event, AgentEnd):
                final_event = event
    except KeyboardInterrupt:
        assistant.abort()
        renderer.stream.write("\n[interrupted]\n")
        renderer.stream.flush()
    return final_event


async def run_cli_async(
    args: argparse.Namespace,
    *,
    stream: TextIO | None = None,
    input_fn=input,
) -> int:
    out = stream or sys.stdout
    renderer = TerminalRenderer(
        stream=out,
        color=False if args.no_color else None,
        show_thinking=not args.hide_thinking,
    )
    config = CodingAssistantConfig(
        workspace=args.workspace,
        provider=args.provider,
        model=args.model,
        base_url=args.base_url,
        approval=args.approval,
        enable_shell=not args.no_shell,
        max_turns=max(1, args.max_turns),
        session_id=args.resume,
    )

    confirm_fn = None if args.approval == "auto" else (lambda hook: renderer.prompt_approval(hook, input_fn=input_fn))
    assistant = CodingAssistant(config, confirm_fn=confirm_fn)
    async with assistant:
        if args.prompt:
            end_ev = await run_turn(assistant, args.prompt, renderer)
            if end_ev is None or end_ev.stop_reason in {"error", "max_turns"}:
                return 1
            return 0

        renderer.render_banner(
            workspace=str(assistant.workspace),
            provider=config.provider,
            model=assistant.model_name,
            session_id=assistant.session.id,
            approval=config.approval,
            tool_count=len(assistant.list_tools()),
        )
        while True:
            try:
                user_line = input_fn("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                out.write("\nBye!\n")
                out.flush()
                return 0
            if not user_line:
                continue
            if user_line.startswith("/"):
                should_exit = await handle_slash_command(user_line, assistant, out)
                if should_exit:
                    out.write("Bye!\n")
                    out.flush()
                    return 0
                continue
            await run_turn(assistant, user_line, renderer)


def main(argv: Sequence[str] | None = None) -> int:
    _force_utf8_streams()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return asyncio.run(run_cli_async(args))
    except (ValueError, OSError) as exc:
        sys.stderr.write(f"Error: {exc}\n")
        return 2


if __name__ == "__main__":
    sys.exit(main())
