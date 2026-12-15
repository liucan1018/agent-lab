"""组装编码助手的模型客户端、会话、工作区工具和审批钩子。"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from core.agent import Agent, AgentConfig
from core.ecosystem import AgentEcosystem
from core.events import Event
from core.hooks import ToolCallHook
from core.loop import DEFAULT_MAX_TURNS
from core.session import Session, SessionMeta, SessionStore
from core.tools import Tool
from llm.client import LLM
from llm.config import Config
from llm.credentials import CredentialManager
from llm.models import MessageContent

from .approval import ApprovalPolicy, ConfirmFn, make_approval_hook
from .prompts import build_coding_system_prompt
from .tools import create_coding_tools

DEFAULT_MODELS: dict[str, str] = {
    "openai": "gpt-4o-mini",
    "deepseek": "deepseek-chat",
}


@dataclass(frozen=True)
class CodingAssistantConfig:
    """编码助手运行配置。"""

    workspace: Path = Path(".")
    provider: str = "openai"
    model: str | None = None
    api_key: str | None = None
    base_url: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    max_turns: int = DEFAULT_MAX_TURNS
    context_budget: int | None = None
    approval: ApprovalPolicy = "safe"
    enable_shell: bool = True
    session_id: str | None = None
    extension_dirs: tuple[Path, ...] = ()
    extra_instructions: str | None = None
    read_only: bool = False


def build_llm_from_config(
    cfg: CodingAssistantConfig,
    *,
    credentials: CredentialManager | None = None,
) -> LLM:
    """按产品配置与环境变量构建 LLM 客户端。"""
    provider = cfg.provider.strip().lower()
    prefix = provider.upper()
    model = cfg.model or os.environ.get(f"{prefix}_MODEL") or DEFAULT_MODELS.get(provider)
    base_url = cfg.base_url or os.environ.get(f"{prefix}_BASE_URL")
    api_key = cfg.api_key or os.environ.get(f"{prefix}_API_KEY")

    llm_config = Config(
        provider=provider,
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=cfg.temperature,
        max_tokens=cfg.max_tokens,
    )
    if credentials is not None:
        return LLM(llm_config, credentials=credentials)
    if not api_key:
        raise ValueError(
            f"Missing API key for provider '{provider}'. "
            f"Set {prefix}_API_KEY or pass api_key / credentials."
        )
    return LLM(llm_config)


class CodingAssistant:
    """为终端和 Web 服务提供会话管理与对话接口。"""

    def __init__(
        self,
        config: CodingAssistantConfig | None = None,
        *,
        llm: Any | None = None,
        credentials: CredentialManager | None = None,
        session_store: SessionStore | None = None,
        session: Session | None = None,
        ecosystem: AgentEcosystem | None = None,
        extra_tools: Sequence[Tool] = (),
        confirm_fn: ConfirmFn | None = None,
        lazy_session: bool = False,
    ) -> None:
        self.config = config or CodingAssistantConfig()
        self.workspace = Path(self.config.workspace).resolve()
        self._owns_llm = llm is None
        self.llm: Any = llm if llm is not None else build_llm_from_config(self.config, credentials=credentials)
        self.session_store = session_store or SessionStore(workspace=self.workspace)

        if session is not None:
            self.session = session
        elif self.config.session_id:
            self.session = self.session_store.open(self.config.session_id)
        elif lazy_session:
            self.session = Session(
                path=self.session_store.root / ".draft.jsonl",
                workspace=self.workspace,
            )
        else:
            self.session = self.session_store.create()

        self._ecosystem = ecosystem
        self._extra_tools = list(extra_tools)
        self._confirm_fn = confirm_fn
        self.agent = self._build_agent(self.session)

    def create_agent_for_session(
        self,
        session: Session,
        *,
        confirm_fn: ConfirmFn | None = None,
        work_mode: str | None = None,
        extra_instructions: str | None = None,
        extra_hooks: Sequence[tuple[type, Callable[..., Any]]] = (),
    ) -> Agent:
        """按当前工作模式为指定会话创建代理，服务端只读配置始终生效。"""
        from core.hooks import HookResult

        effective_confirm_fn = self._confirm_fn if confirm_fn is None else confirm_fn
        read_only_tools = frozenset({"ls", "find", "grep", "read_file"})
        effective_read_only = bool(self.config.read_only or work_mode in ("ask", "plan"))

        tools = create_coding_tools(self.workspace, enable_shell=self.config.enable_shell and not effective_read_only)
        if effective_read_only:
            tools = [t for t in tools if t.name in read_only_tools]
        else:
            tools.extend(self._extra_tools)

        combined_instructions_parts = [
            part.strip()
            for part in (self.config.extra_instructions, extra_instructions)
            if part and part.strip()
        ]
        combined_instructions = "\n\n".join(combined_instructions_parts) if combined_instructions_parts else None

        system_prompt = build_coding_system_prompt(
            self.workspace,
            tools,
            extra_instructions=combined_instructions,
        )
        hooks: list[tuple[type, Callable[..., Any]]] = []
        if effective_read_only:
            mode_label = work_mode or "read-only"

            def _read_only_guard(hook: ToolCallHook) -> HookResult | None:
                # 计划本身只负责调度，子任务仍会逐个经过此处的只读检查。
                if hook.tool_name != "execute_plan" and hook.tool_name not in read_only_tools:
                    return HookResult(
                        block=True,
                        reason=f"Tool '{hook.tool_name}' is disabled in read-only mode ({mode_label}).",
                    )
                return None

            hooks.append((ToolCallHook, _read_only_guard))
        if self.config.approval != "auto":
            hooks.append(
                (ToolCallHook, make_approval_hook(self.config.approval, effective_confirm_fn))
            )
        hooks.extend(extra_hooks)

        ecosystem = self._ecosystem
        if effective_read_only:
            # 禁用自动发现，避免额外的内置工具绕过只读工具清单。
            ecosystem = AgentEcosystem.empty()
        elif ecosystem is None:
            ecosystem = AgentEcosystem.from_workspace(self.workspace)
        return Agent(
            llm=self.llm,
            tools=tools,
            session=session,
            config=AgentConfig(
                system_prompt=system_prompt,
                context_budget=self.config.context_budget,
                model=self.config.model,
                extension_dirs=None if effective_read_only else self.config.extension_dirs or None,
                hooks=hooks,
                max_turns=self.config.max_turns,
                ecosystem=ecosystem,
            ),
        )

    def _build_agent(self, session: Session) -> Agent:
        return self.create_agent_for_session(session)

    def set_confirm_fn(self, confirm_fn: ConfirmFn | None) -> None:
        """更新交互式审批回调并重建当前会话的 Agent 实例。"""
        self._confirm_fn = confirm_fn
        self.agent = self.create_agent_for_session(self.session)

    def update_config(self, **updates: Any) -> CodingAssistantConfig:
        """更新配置后重建当前会话的代理，使后续请求使用新配置。"""
        if updates:
            self.config = replace(self.config, **updates)
            self.agent = self.create_agent_for_session(self.session)
        return self.config

    @property
    def model_name(self) -> str:
        if self.config.model:
            return self.config.model
        llm_cfg = getattr(self.llm, "config", None)
        if llm_cfg is not None and getattr(llm_cfg, "model", None):
            return str(llm_cfg.model)
        return DEFAULT_MODELS.get(self.config.provider, "unknown")

    async def initialize(self) -> None:
        await self.agent.initialize()

    async def prompt_stream(self, user_input: MessageContent) -> AsyncIterator[Event]:
        async for event in self.agent.prompt_stream(user_input):
            yield event

    async def run(self, user_input: MessageContent) -> str | None:
        return await self.agent.run(user_input)

    def abort(self) -> None:
        self.agent.abort()

    def reset(self) -> None:
        self.agent.reset()

    async def compact(self, instructions: str | None = None) -> None:
        await self.agent.compact(instructions=instructions)

    def list_sessions(self) -> list[SessionMeta]:
        return self.session_store.list()

    def new_session(self) -> Session:
        """创建并切换到全新会话。"""
        self.session = self.session_store.create()
        self.agent = self._build_agent(self.session)
        return self.session

    def resume_session(self, id_or_prefix: str) -> Session:
        """按 ID 或前缀打开并切换到已有会话。"""
        self.session = self.session_store.open(id_or_prefix)
        self.agent = self._build_agent(self.session)
        return self.session

    def list_tools(self) -> list[Tool]:
        return self.agent.registry.list()

    async def aclose(self) -> None:
        """关闭扩展和后台作业，仅释放由本实例创建的模型客户端。"""
        await self.agent.aclose()
        if self._owns_llm:
            aclose = getattr(self.llm, "aclose", None)
            if callable(aclose):
                await aclose()

    async def __aenter__(self) -> CodingAssistant:
        await self.initialize()
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.aclose()


__all__ = [
    "CodingAssistant",
    "CodingAssistantConfig",
    "DEFAULT_MODELS",
    "build_llm_from_config",
]
