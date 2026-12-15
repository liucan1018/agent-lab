"""管理子代理任务的独立会话、工具权限和运行状态。"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from core.hooks import ToolCallHook, ToolResultHook
from core.session import Session
from core.subagents import DEFAULT_SUBAGENT, Subagent, SubagentManager
from core.tools import Tool

if TYPE_CHECKING:
    from core.agent import Agent


class SubagentTaskStatus(StrEnum):
    RUNNING = "running"
    COMPLETED = "completed"
    ERROR = "error"


@dataclass
class SubagentTask:
    """保存委派任务的标识、执行状态和最终结果。"""

    id: str
    status: SubagentTaskStatus
    result: str | None = None
    error: str | None = None

    def set_result(self, result: str) -> None:
        self.result = result
        self.error = None
        self.status = SubagentTaskStatus.COMPLETED

    def set_error(self, error: str) -> None:
        self.error = error
        self.result = None
        self.status = SubagentTaskStatus.ERROR


def _system_for(
    sub: Subagent,
    parent: Agent,
    tools: Sequence[Tool] | None = None,
) -> str:
    """子代理使用自己的系统提示，只附加筛选后的工具、规则和技能清单。"""
    parts = [sub.content]
    if tools:
        from core.tools.prompt import format_rules_section, format_tools_section

        parts.append(format_tools_section(tools))
        parts.append(format_rules_section(tools))
    if sub.skills:
        block = parent.skill_manager.format_prompt(sub.skills)
        if block:
            parts.append(block)
    return "\n\n".join(p for p in parts if p)


def _filter_tools(
    parent: Agent, sub: Subagent
) -> list[Tool]:  # pyright: ignore[reportUndefinedVariable]
    """先排除 task、memory 和 todo，防止递归委派或修改父代理状态，再应用子代理的工具限制。"""
    builtins = (
        "task",
        "memory",
        "todo",
    )
    tools = [t for t in parent.registry.list() if t.name not in builtins]
    if sub.tools is not None:
        allowed = set(sub.tools)
        tools = [t for t in tools if t.name in allowed]
    black = set(sub.disallowed_tools)
    tools = [t for t in tools if t.name not in black]
    return tools


class SubagentTaskManager:
    """跟踪运行中的子代理，按任务 ID 转发补充要求和追问。"""

    def __init__(self, manager: SubagentManager, parent: Agent) -> None:
        self._manager = manager
        self._parent = parent
        self._counter = 0
        self._active_agents: dict[str, Agent] = (
            {}
        )

    def steer_task(self, task_id: str, message: str) -> bool:
        """向正在运行的子代理发送转向消息。"""
        agent = self._active_agents.get(task_id)
        if agent is not None:
            agent.steer(message)
            return True
        return False

    def follow_up_task(self, task_id: str, message: str) -> bool:
        """为正在运行的子代理排队追加追问。"""
        agent = self._active_agents.get(task_id)
        if agent is not None:
            agent.follow_up(message)
            return True
        return False

    async def start_task(
        self, prompt: str, subagent_type: str = "default", *, signal: Any | None = None
    ) -> SubagentTask:
        """创建委派任务，等待子代理执行并记录结果。"""
        task = self._create_task(subagent_type)
        try:
            task.set_result(await self._run(prompt, subagent_type, task.id, signal=signal))
        except Exception as exc:
            task.set_error(str(exc))
        return task

    def _create_task(self, _subagent_type: str) -> SubagentTask:
        self._counter += 1
        return SubagentTask(
            id=f"task_{self._counter:08x}", status=SubagentTaskStatus.RUNNING
        )

    async def _run(
        self, prompt: str, subagent_type: str, task_id: str, *, signal: Any | None = None
    ) -> str:
        """为子代理创建独立会话，保留父会话 ID 以便追溯。"""
        from core.agent import Agent
        from core.ecosystem import AgentEcosystem

        sub = self._manager.get(subagent_type)
        if sub is None and subagent_type == "default":
            sub = DEFAULT_SUBAGENT
        if sub is None:
            available = ", ".join(sorted(self._manager.subagents)) or "(none)"
            raise ValueError(
                f"Unknown subagent '{subagent_type}'. Available: {available}"
            )
        parent_session = self._parent.session
        child_session = Session(
            path=parent_session.path.parent / "subagents" / f"agent-{task_id}-{uuid4().hex}.jsonl",
            cwd=parent_session.cwd,
            workspace=parent_session.workspace,
            metadata={
                "agent_type": subagent_type,
                "parent_session_id": parent_session.id,
            },
        )
        child_session.save()
        child_tools = _filter_tools(self._parent, sub)
        # 会话彼此独立，但子代理仍需遵守父代理的工具审批规则和工作区锁。
        inherited_hooks = self._parent.hooks.iter_hooks((ToolCallHook, ToolResultHook))
        child = Agent(
            llm=self._parent.llm,
            lock_manager=self._parent.registry.lock_manager,
            tools=child_tools,
            session=child_session,
            system_prompt=_system_for(sub, self._parent, tools=child_tools),
            model=sub.model,
            hooks=inherited_hooks,
            retry_policy=self._parent.retry_policy,
            max_turns=sub.max_turns if sub.max_turns is not None else self._parent.max_turns,
            ecosystem=AgentEcosystem.empty(),  # 禁用自动发现，避免重新引入已过滤的工具。
        )
        self._active_agents[task_id] = child
        if signal is not None:
            is_canc = getattr(signal, "is_cancelled", None)
            if callable(is_canc) and is_canc():
                child.abort()
                return "(cancelled)"
            add_cb = getattr(signal, "add_callback", None)
            if callable(add_cb):
                add_cb(child.abort)
        try:
            return (await child.run(prompt)) or "(no summary)"
        except Exception as exc:
            raise RuntimeError(f"Subagent '{subagent_type}' failed: {exc}") from exc
        finally:
            _ = self._active_agents.pop(task_id, None)
