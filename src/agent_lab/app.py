"""编码助手产品层装配门面：组合 LLM、SessionStore、AgentEcosystem、代码工具与审批 Hook。"""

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
    """面向终端或上层应用的编码助手产品门面。"""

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
    ) -> Agent:
        """基于当前产品配置为指定 Session 构建独立的 Agent 运行时实例。"""
        effective_confirm_fn = self._confirm_fn if confirm_fn is None else confirm_fn
        tools = create_coding_tools(self.workspace, enable_shell=self.config.enable_shell)
        if self.config.read_only:
            tools = [t for t in tools if t.name in {"ls", "find", "grep", "read_file"}]
        else:
            tools.extend(self._extra_tools)
        system_prompt = build_coding_system_prompt(
            self.workspace,
            tools,
            extra_instructions=self.config.extra_instructions,
        )
        hooks: list[tuple[type, Callable[..., Any]]] = []
        if self.config.approval != "auto":
            hooks.append(
                (ToolCallHook, make_approval_hook(self.config.approval, effective_confirm_fn))
            )
        ecosystem = self._ecosystem
        if self.config.read_only:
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
                extension_dirs=None if self.config.read_only else self.config.extension_dirs or None,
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
        """原子更新产品配置并重建当前会话的 Agent 实例。"""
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
        """提前加载扩展。"""
        await self.agent.initialize()

    async def prompt_stream(self, user_input: MessageContent) -> AsyncIterator[Event]:
        """发送用户请求并实时流式产出 Agent 事件。"""
        async for event in self.agent.prompt_stream(user_input):
            yield event

    async def run(self, user_input: MessageContent) -> str | None:
        """执行完整轮次并返回最终文本回答。"""
        return await self.agent.run(user_input)

    def abort(self) -> None:
        """中止当前运行中的轮次。"""
        self.agent.abort()

    def reset(self) -> None:
        """清空当前会话消息历史。"""
        self.agent.reset()

    async def compact(self, instructions: str | None = None) -> None:
        """手动压缩当前会话上下文。"""
        await self.agent.compact(instructions=instructions)

    def list_sessions(self) -> list[SessionMeta]:
        """列出当前工作区的所有历史会话。"""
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
        """列出当前已激活的全部工具。"""
        return self.agent.registry.list()

    async def aclose(self) -> None:
        """释放扩展、后台作业及由产品层创建的底层 LLM 连接资源。"""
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
