"""限制并发任务数，每个调用结束后立即调度就绪的后继节点。"""

import asyncio
from collections import deque
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence

from core.tools import ToolResult

from .planner import plan
from .resources import Access


async def execute(
    accesses: Sequence[Access],
    run: Callable[[int], Awaitable[ToolResult]],
    limit: int,
    requires: Mapping[int, Iterable[int]] | None = None,
) -> list[ToolResult]:
    try:
        graph, required = plan(accesses, requires)
    except (ValueError, TypeError) as exc:
        return [ToolResult(ok=False, error=f"Invalid tool plan: {exc}") for _ in accesses]

    results: dict[int, ToolResult] = {}
    ready: deque[int] = deque()
    running: dict[asyncio.Task[ToolResult], int] = {}

    async def invoke(index: int) -> ToolResult:
        try:
            return await run(index)
        except Exception as exc:
            return ToolResult(ok=False, error=f"Tool call failed: {exc}")

    try:
        while graph.is_active():
            ready.extend(graph.get_ready())
            while ready and len(running) < limit:
                i = ready.popleft()
                failed = sorted(j for j in required[i] if not results[j].ok)
                # 跳过的节点也要标记完成，让依赖它的节点继续判断是否可执行。
                if failed:
                    results[i] = ToolResult(
                        ok=False, error=f"Skipped due to failed dependencies: {failed}"
                    )
                    graph.done(i)
                    ready.extend(graph.get_ready())
                else:
                    running[asyncio.create_task(invoke(i))] = i
            if running:
                done, _ = await asyncio.wait(running, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    i = running.pop(task)
                    results[i] = task.result()
                    graph.done(i)
    finally:
        for task in running:
            task.cancel()
        if running:
            await asyncio.gather(*running, return_exceptions=True)
    return [results[i] for i in range(len(accesses))]
