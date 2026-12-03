"""内置工具：task（subagent 委派）工厂。"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from core.subagent_tasks import (
    SubagentTaskManager,
    SubagentTaskStatus,
)
from core.subagents import SubagentManager
from core.tools import Tool

if TYPE_CHECKING:
    from core.agent import Agent


def make_task_tool(manager: SubagentManager, parent: Agent) -> Tool:
    """产出内置 `task` 委派工具（工具桥：调 SubagentTaskManager.start_task → 转字符串）。"""
    task_manager = SubagentTaskManager(manager, parent)

    async def task(prompt: str, agent_type: str = "default", signal: Any = None) -> str:
        """Spawn a subagent with fresh context to complete the given prompt.
        agent_type: name of the subagent definition (see available agents)."""
        t = await task_manager.start_task(prompt, agent_type, signal=signal)
        if t.status is SubagentTaskStatus.COMPLETED:
            return str(t.result) if t.result is not None else "(no summary)"
        return str(t.error) if t.error is not None else "(no summary)"

    return Tool(func=task, name="task", is_parallel_safe=False)
