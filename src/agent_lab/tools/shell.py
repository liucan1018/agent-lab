"""工作区命令执行工具：bash（支持超时、取消中断、进程树清理与输出截断）。"""

from __future__ import annotations

import asyncio
import contextlib
import locale
import os
import subprocess
from pathlib import Path
from typing import Any

from core.background import _kill_process_tree
from core.tools import Tool, ToolResult, tool

from ._workspace import resolve_workspace_path

DEFAULT_COMMAND_TIMEOUT = 60.0
MAX_COMMAND_TIMEOUT = 300.0
MAX_OUTPUT_CHARS = 16_000


def _decode_output(data: bytes) -> str:
    if not data:
        return ""
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        enc = locale.getpreferredencoding(False) or "utf-8"
        return data.decode(enc, errors="replace")


def _truncate_output(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    head = limit // 2
    tail = limit - head
    omitted = len(text) - limit
    return f"{text[:head]}\n\n... [{omitted} chars omitted] ...\n\n{text[-tail:]}"


def make_bash_tool(workspace: Path) -> Tool:
    """在工作区内执行 shell 命令（支持取消信号与超时保护）。"""

    @tool(
        name="bash",
        is_parallel_safe=False,
        prompt_snippet="Run shell commands in the workspace (tests, builds, git, scripts)",
        prompt_guidelines=[
            "Use bash to run tests, linters, git commands, or build scripts to verify your changes",
            "Prefer dedicated file tools (read_file, edit_file, grep, find) over bash for reading and editing files",
        ],
    )
    async def bash(
        command: str,
        cwd: str = ".",
        timeout: float = DEFAULT_COMMAND_TIMEOUT,
        signal: Any = None,
    ) -> ToolResult:
        """Execute a shell command inside the workspace and return its exit code and output."""
        if not command or not command.strip():
            return ToolResult(ok=False, error="Command must not be empty")

        workdir = resolve_workspace_path(workspace, cwd)
        if not workdir.is_dir():
            return ToolResult(ok=False, error=f"Working directory not found: {cwd}")

        effective_timeout = max(1.0, min(float(timeout), MAX_COMMAND_TIMEOUT))
        env = os.environ.copy()
        env.setdefault("PYTHONUTF8", "1")
        env.setdefault("PYTHONIOENCODING", "utf-8")

        proc: asyncio.subprocess.Process | None = None
        loop = asyncio.get_running_loop()
        cancel_event = asyncio.Event()

        def _on_cancel() -> None:
            loop.call_soon_threadsafe(cancel_event.set)
            if proc is not None:
                _kill_process_tree(proc)

        if signal is not None:
            is_canc = getattr(signal, "is_cancelled", None)
            if callable(is_canc) and is_canc():
                return ToolResult(ok=False, error="Command cancelled before execution")
            add_cb = getattr(signal, "add_callback", None)
            if callable(add_cb):
                add_cb(_on_cancel)

        try:
            proc = await asyncio.create_subprocess_shell(
                command,
                cwd=str(workdir),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
                start_new_session=os.name != "nt",
            )
            comm_task = asyncio.create_task(proc.communicate())
            cancel_task = asyncio.create_task(cancel_event.wait())
            try:
                done, pending = await asyncio.wait(
                    {comm_task, cancel_task},
                    timeout=effective_timeout,
                    return_when=asyncio.FIRST_COMPLETED,
                )
            finally:
                if not cancel_task.done():
                    cancel_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await cancel_task

            if cancel_event.is_set():
                _kill_process_tree(proc)
                if not comm_task.done():
                    comm_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await comm_task
                return ToolResult(ok=False, error="Command interrupted by user")

            if comm_task not in done:
                _kill_process_tree(proc)
                comm_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await comm_task
                return ToolResult(
                    ok=False,
                    error=f"Command timed out after {effective_timeout:.1f}s: {command}",
                )

            stdout_bytes, stderr_bytes = comm_task.result()
            stdout = _decode_output(stdout_bytes).strip()
            stderr = _decode_output(stderr_bytes).strip()

            parts: list[str] = [f"exit_code: {proc.returncode}"]
            if stdout:
                parts.append(f"stdout:\n{stdout}")
            if stderr:
                parts.append(f"stderr:\n{stderr}")
            if not stdout and not stderr:
                parts.append("(no output)")

            rendered = _truncate_output("\n".join(parts))
            if proc.returncode == 0:
                return ToolResult(ok=True, data=rendered, meta={"exit_code": 0})
            return ToolResult(ok=False, error=rendered, meta={"exit_code": proc.returncode})
        except asyncio.CancelledError:
            if proc is not None:
                _kill_process_tree(proc)
            raise
        except (OSError, subprocess.SubprocessError) as exc:
            return ToolResult(ok=False, error=f"Failed to run command: {exc}")

    return bash
