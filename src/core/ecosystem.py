"""Agent 生态子系统装配器：统一管理插件、技能、子代理、长期记忆与任务看板的发现与接入。

将工作区探测和内置工具装配从 `Agent` 运行时核心中解耦出来：
- `AgentEcosystem.from_workspace(...)`：按工作区规则自动探测并装配；
- `AgentEcosystem.empty()`：零生态最小配置（供子代理、单元测试或自定义产品层使用）。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from core.events import AgentStart, TurnEnd
from core.memory import MemoryStore, make_memory_tool
from core.paths import workspace_state_path
from core.plugins import PluginManager
from core.skills import SkillManager
from core.subagents import SubagentManager
from core.task_store import TaskStore
from core.tools import Tool
from core.tools.builtin import TaskGuardHook, make_task_tool, make_todo_tool

if TYPE_CHECKING:
    from core.agent import Agent


@dataclass
class AgentEcosystem:
    """聚合 Agent 可选生态能力（插件、技能、子代理、记忆、任务看板）。"""

    plugin_manager: PluginManager = field(default_factory=lambda: PluginManager([]))
    skill_manager: SkillManager = field(default_factory=lambda: SkillManager([]))
    subagent_manager: SubagentManager = field(default_factory=lambda: SubagentManager([]))
    memory_store: MemoryStore | None = None
    task_store: TaskStore | None = None

    @classmethod
    def empty(cls) -> AgentEcosystem:
        """零生态最小配置：不探测任何目录，不注册内置生态工具。"""
        return cls()

    @classmethod
    def from_workspace(
        cls,
        workspace: Path | str,
        *,
        plugin_dirs: Sequence[str | Path] | None = None,
        skill_dirs: Sequence[str | Path] | None = None,
        subagent_dirs: Sequence[str | Path] | None = None,
        memory_dir: str | Path | None | Literal[False] = None,
        task_store: TaskStore | Path | str | None | Literal[False] = None,
    ) -> AgentEcosystem:
        """按统一工作区根路径装配所有生态子系统。"""
        ws = Path(workspace)
        effective_plugin_dirs = [ws / ".agents" / "plugins"] if plugin_dirs is None else plugin_dirs
        effective_skill_dirs = [ws / ".agents" / "skills"] if skill_dirs is None else skill_dirs
        effective_subagent_dirs = [ws / ".agents" / "agents"] if subagent_dirs is None else subagent_dirs

        plugins = PluginManager(effective_plugin_dirs)
        skills = SkillManager(effective_skill_dirs, extra_dirs=plugins.get_skill_dirs())
        subagents = SubagentManager(effective_subagent_dirs, extra_dirs=plugins.get_subagent_dirs())
        memory = cls._init_memory_store(ws, memory_dir)
        tasks = cls._init_task_store(ws, task_store)
        return cls(
            plugin_manager=plugins,
            skill_manager=skills,
            subagent_manager=subagents,
            memory_store=memory,
            task_store=tasks,
        )

    @staticmethod
    def _init_task_store(
        workspace: Path,
        task_store: TaskStore | Path | str | None | Literal[False],
    ) -> TaskStore | None:
        if isinstance(task_store, bool) and not task_store:
            return None
        if isinstance(task_store, TaskStore):
            return task_store
        if task_store is not None:
            return TaskStore(task_store)
        if workspace_state_path(workspace, "tasks.json").is_file():
            return TaskStore(workspace)
        return None

    @staticmethod
    def _init_memory_store(
        workspace: Path,
        memory_dir: str | Path | None | Literal[False],
    ) -> MemoryStore | None:
        if isinstance(memory_dir, bool) and not memory_dir:
            return None
        if memory_dir is not None:
            store = MemoryStore(memory_dir)
            store.load_from_disk()
            return store
        default_dir = workspace_state_path(workspace, "memory")
        if default_dir.is_dir():
            store = MemoryStore(default_dir)
            store.load_from_disk()
            return store
        return None

    def system_prompt_sections(self) -> list[str]:
        """收集生态能力注入 system prompt 的片段（技能清单、子代理清单、长期记忆快照）。"""
        mem_prompt = (
            self.memory_store.format_all_for_system_prompt()
            if self.memory_store
            else None
        )
        return [
            section
            for section in (
                self.skill_manager.format_prompt(),
                self.subagent_manager.format_prompt(),
                mem_prompt,
            )
            if section
        ]

    def attach_to(self, agent: Agent) -> None:
        """向目标 Agent 注册生态内置工具与生命周期守卫。"""
        if self.subagent_manager:
            if agent.registry.get("task") is not None:
                raise ValueError(
                    "Tool name 'task' conflicts with the built-in subagent delegation tool"
                )
            agent.registry.register(make_task_tool(self.subagent_manager, agent))
        if self.memory_store:
            if agent.registry.get("memory") is not None:
                raise ValueError(
                    "Tool name 'memory' conflicts with the built-in memory tool"
                )
            agent.registry.register(make_memory_tool(self.memory_store))
        if self.task_store:
            todo_tool = make_todo_tool(self.task_store)
            if agent.registry.get(todo_tool.name) is not None:
                raise ValueError(
                    f"Tool name '{todo_tool.name}' conflicts with built-in todo tool"
                )
            agent.registry.register(todo_tool)
            guard = TaskGuardHook(self.task_store, agent.steer)
            agent.subscribe(
                lambda ev: guard.on_agent_start(ev) if isinstance(ev, AgentStart) else None
            )
            agent.subscribe(
                lambda ev: guard.on_turn_end(ev) if isinstance(ev, TurnEnd) else None
            )

    def reload_snapshots(self) -> None:
        """在 Agent.reset() 时刷新有状态的持久化快照。"""
        if self.memory_store:
            self.memory_store.load_from_disk()


__all__ = ["AgentEcosystem"]
