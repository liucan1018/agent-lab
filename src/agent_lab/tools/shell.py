"""工作区命令执行工具：bash（支持超时、取消中断、进程树清理、有界内存缓冲与输出截断）。"""

from __future__ import annotations

import asyncio
import contextlib
import locale
import os
import subprocess
from pathlib import Path
from typing import Any

from core.background import MAX_STREAM_CAPTURE_BYTES, _akill_process_tree, read_stream_bounded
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


async def _collect_process_output(
    proc: asyncio.subprocess.Process,
) -> tuple[bytes, bool, bytes, bool]:
    (stdout_bytes, out_trunc), (stderr_bytes, err_trunc), _ = await asyncio.gather(
        read_stream_bounded(proc.stdout, MAX_STREAM_CAPTURE_BYTES),
        read_stream_bounded(proc.stderr, MAX_STREAM_CAPTURE_BYTES),
        proc.wait(),
    )
    return stdout_bytes, out_trunc, stderr_bytes, err_trunc


_SENSITIVE_ENV_SUBSTRINGS = (
    "API_KEY",
    "SECRET",
    "TOKEN",
    "PASSWORD",
    "PASSWD",
    "PRIVATE_KEY",
    "CREDENTIAL",
)
_SENSITIVE_ENV_EXACT = frozenset({
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "AZURE_CLIENT_SECRET",
    "GOOGLE_APPLICATION_CREDENTIALS",
    "AGENT_LAB_WEB_TOKEN",
})


def _build_sanitized_env() -> dict[str, str]:
    """构造子进程环境变量，剥离已知敏感凭据以避免通过 bash 工具外泄。"""
    sanitized: dict[str, str] = {}
    for key, value in os.environ.items():
        upper = key.upper()
        if upper in _SENSITIVE_ENV_EXACT:
            continue
        if any(marker in upper for marker in _SENSITIVE_ENV_SUBSTRINGS):
            continue
        sanitized[key] = value
    sanitized.setdefault("PYTHONUTF8", "1")
    sanitized.setdefault("PYTHONIOENCODING", "utf-8")
    return sanitized


def make_bash_tool(workspace: Path) -> Tool:
    """在工作区内执行 shell 命令（支持取消信号、有界流捕获与超时保护）。"""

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
        env = _build_sanitized_env()

        proc: asyncio.subprocess.Process | None = None
        comm_task: asyncio.Task[tuple[bytes, bool, bytes, bool]] | None = None
        loop = asyncio.get_running_loop()
        cancel_event = asyncio.Event()

        def _on_cancel() -> None:
            loop.call_soon_threadsafe(cancel_event.set)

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
            comm_task = asyncio.create_task(_collect_process_output(proc))
            cancel_task = asyncio.create_task(cancel_event.wait())
            try:
                done, _pending = await asyncio.wait(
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
                await _akill_process_tree(proc)
                if not comm_task.done():
                    comm_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await comm_task
                return ToolResult(ok=False, error="Command interrupted by user")

            if comm_task not in done:
                await _akill_process_tree(proc)
                comm_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await comm_task
                return ToolResult(
                    ok=False,
                    error=f"Command timed out after {effective_timeout:.1f}s: {command}",
                )

            stdout_bytes, out_trunc, stderr_bytes, err_trunc = comm_task.result()
            stdout = _decode_output(stdout_bytes).strip()
            stderr = _decode_output(stderr_bytes).strip()
            if out_trunc:
                stdout = f"{stdout}\n... [stdout truncated at {MAX_STREAM_CAPTURE_BYTES} bytes memory cap]"
            if err_trunc:
                stderr = f"{stderr}\n... [stderr truncated at {MAX_STREAM_CAPTURE_BYTES} bytes memory cap]"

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
                with contextlib.suppress(Exception, asyncio.CancelledError):
                    await asyncio.shield(_akill_process_tree(proc))
            if comm_task is not None and not comm_task.done():
                comm_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await comm_task
            raise
        except (OSError, subprocess.SubprocessError) as exc:
            return ToolResult(ok=False, error=f"Failed to run command: {exc}")

    return bash
