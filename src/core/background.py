"""后台异步任务执行器与孤儿进程防御调度引擎。"""

from __future__ import annotations

import asyncio
import atexit
import contextlib
import os
import signal
import subprocess
import time
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from core.message_queue import MessageQueue

_ACTIVE_RUNNERS: weakref.WeakSet[BackgroundRunner] = weakref.WeakSet()
MAX_STREAM_CAPTURE_BYTES = 256 * 1024  # 单流内存缓冲上限 256KB，防止失控子进程 OOM
MAX_FINISHED_JOBS = 200


def _cleanup_all_runners() -> None:
    for runner in list(_ACTIVE_RUNNERS):
        runner._sync_cleanup()


atexit.register(_cleanup_all_runners)


@dataclass
class BackgroundJob:
    """单个后台作业状态。"""

    id: str
    description: str
    status: Literal["running", "completed", "failed", "cancelled"] = "running"
    result: str | None = None
    exit_code: int | None = None
    process: asyncio.subprocess.Process | None = None
    task: asyncio.Task[None] | None = None
    started_at: float = field(default_factory=time.time)


async def read_stream_bounded(
    stream: asyncio.StreamReader | None,
    max_bytes: int = MAX_STREAM_CAPTURE_BYTES,
    *,
    chunk_size: int = 16_384,
) -> tuple[bytes, bool]:
    """有界读取子进程异步流：达到内存上限后继续排空管道防死锁，但不无限增长内存。"""
    if stream is None:
        return b"", False
    chunks: list[bytes] = []
    collected = 0
    truncated = False
    while True:
        chunk = await stream.read(chunk_size)
        if not chunk:
            break
        if collected < max_bytes:
            remaining = max_bytes - collected
            if len(chunk) <= remaining:
                chunks.append(chunk)
                collected += len(chunk)
            else:
                chunks.append(chunk[:remaining])
                collected = max_bytes
                truncated = True
        else:
            truncated = True
    return b"".join(chunks), truncated


def _kill_process_tree(proc: asyncio.subprocess.Process | None) -> None:
    """递归杀死子进程及其整个子进程树，防止孤儿进程遗留。"""
    if proc is None or proc.returncode is not None or not proc.pid:
        return
    with contextlib.suppress(Exception):
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=5.0,
            )
        else:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)


async def _akill_process_tree(proc: asyncio.subprocess.Process | None) -> None:
    """异步安全地递归终止子进程树（Windows 下放到线程池避免阻塞事件循环）。"""
    if proc is None or proc.returncode is not None or not proc.pid:
        return
    if os.name == "nt":
        await asyncio.to_thread(_kill_process_tree, proc)
    else:
        _kill_process_tree(proc)


class BackgroundRunner:
    """管理后台异步作业生命周期并自动向 MessageQueue 投递完成通知。"""

    def __init__(self, message_queue: MessageQueue) -> None:
        self.message_queue = message_queue
        self.jobs: dict[str, BackgroundJob] = {}
        self._counter = 0
        _ACTIVE_RUNNERS.add(self)

    def _sync_cleanup(self) -> None:
        """进程退出时强制清理所有存活的子进程树，杜绝孤儿进程。"""
        for job in self.jobs.values():
            if (
                job.status == "running"
                and job.process
                and job.process.returncode is None
            ):
                _kill_process_tree(job.process)

    def _prune_finished_jobs(self) -> None:
        finished = [
            jid for jid, job in self.jobs.items() if job.status != "running"
        ]
        overflow = len(finished) - MAX_FINISHED_JOBS
        if overflow > 0:
            for jid in finished[:overflow]:
                self.jobs.pop(jid, None)

    async def run_process(
        self, command: str, cwd: Path | str, description: str = ""
    ) -> str:
        """异步启动操作系统后台子进程，立即返回 job_id。"""
        self._prune_finished_jobs()
        self._counter += 1
        job_id = f"bg_{self._counter:06x}"
        job = BackgroundJob(
            id=job_id, description=description or command, status="running"
        )
        self.jobs[job_id] = job

        async def _worker() -> None:
            proc = None
            try:
                proc = await asyncio.create_subprocess_shell(
                    command,
                    cwd=str(cwd),
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    start_new_session=os.name != "nt",
                )
                job.process = proc
                (stdout, out_trunc), (stderr, err_trunc), _ = await asyncio.gather(
                    read_stream_bounded(proc.stdout),
                    read_stream_bounded(proc.stderr),
                    proc.wait(),
                )
                if job.status == "cancelled":
                    return
                output = (
                    stdout.decode(errors="replace") + stderr.decode(errors="replace")
                ).strip()
                if out_trunc or err_trunc:
                    output = f"{output}\n... [output truncated at memory cap]"
                job.exit_code = proc.returncode
                job.result = output[:20000] if output else "(no output)"
                job.status = "completed" if proc.returncode == 0 else "failed"
            except asyncio.CancelledError:
                job.status = "cancelled"
                job.result = "Background task cancelled"
                job.exit_code = -1
                return
            except Exception as e:
                if job.status == "cancelled":
                    return
                job.status = "failed"
                job.result = str(e)
                job.exit_code = 1
            finally:
                if job.status == "cancelled" and proc is not None:
                    with contextlib.suppress(Exception, asyncio.CancelledError):
                        await asyncio.shield(_akill_process_tree(proc))
                    with contextlib.suppress(Exception, asyncio.CancelledError):
                        await asyncio.shield(proc.wait())

            if job.status == "cancelled":
                return

            notification = (
                f'<task_notification id="{job.id}">\n'
                f"Background task {job.id} ({job.description}) {job.status} (exit code {job.exit_code}):\n"
                f"{job.result}\n"
                f"</task_notification>"
            )
            self.message_queue.add_followup(notification)

        job.task = asyncio.create_task(_worker())
        return job_id

    async def cancel_all(self) -> None:
        """取消所有正在运行的后台子进程并递归杀死进程树。"""
        jobs_snapshot = [job for job in list(self.jobs.values()) if job.status == "running"]
        tasks: list[asyncio.Task[Any]] = []
        for job in jobs_snapshot:
            job.status = "cancelled"
            if job.task and not job.task.done():
                job.task.cancel()
                tasks.append(job.task)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        for job in jobs_snapshot:
            if job.process is not None and job.process.returncode is None:
                await _akill_process_tree(job.process)
                with contextlib.suppress(Exception):
                    await job.process.wait()
