# Agent Lab

Agent Lab 是一个模块化、原生异步的 Python Agent 运行时与 LLM 适配层。项目将底层模型调用（`llm`）、Agent 调度循环与生态扩展（`core`）以及长程上下文评测框架（`eval`）清晰解耦，适用于构建可控、可恢复、可观测的工具型智能体应用。

## 核心特性

- **原生异步 ReAct 与双层消息队列**：`core.agent.Agent` 通过 `prompt_stream()` 输出不可变只读事件流，支持 `steer()` 轮间插话与 `follow_up()` 宏任务接力，并提供 `run()` 便捷入口获取最终文本。
- **严谨的工具调用与历史配对**：以完整助手消息的 `metadata.stop_reason == "tool_calls"` 作为工具执行依据；支持并发安全工具并行调度（`is_parallel_safe=True`）、串行写工具互斥保护、超时/中断收敛，以及异常与截断场景下的 `tool_call` / `tool` 结果严格配对与拓扑自愈。
- **非破坏性上下文压缩**：`ContextManager` 基于 Provider 返回的 `usage` 校准预算，采用“大工具输出落盘预览 + 块边界摘要压缩”管线，在不修改完整会话历史的前提下控制请求规模并保持 KV-Cache 友好。
- **JSONL 分支树会话持久化**：`core.session.Session` 使用追加式 JSONL 维护可回退（`rewind`）、可分叉（`fork`）的完整历史，写入时通过文件锁与 SHA-256 乐观锁（`SessionConflictError`）防止并发覆盖，并支持多模态图片内容寻址落盘。
- **统一 LLM 适配与凭据管理**：`llm.client.LLM` 将 OpenAI 与 DeepSeek 的 Chat Completions 请求/响应归一化为统一的 `Message`、`ToolCall`、`Response`、`StreamChunk` 与 `StreamEvent`；`llm.credentials` 与 `llm.auth` 提供多 Profile 凭据存储、环境变量/命令解析与 OAuth 刷新。
- **可插拔扩展生态**：内置 Hooks（5 个拦截点）、Python 扩展（`ExtensionManager`）、Claude Code 兼容插件（`PluginManager`）、Skills、Subagents、持久化记忆（`MemoryStore`）、DAG 任务看板（`TaskStore`）与后台进程管理（`BackgroundRunner`）。

## 环境要求与安装

- Python `>= 3.11`
- [uv](https://docs.astral.sh/uv/) 包管理器

在仓库根目录同步依赖。以下命令可在没有 API Key 的环境中检查两个入口。

```powershell
uv sync --locked
uv run --locked --offline agent-lab --help
uv run --locked --offline agent-lab-web --help
```

## 快速开始

### 1. 运行内置模拟追踪示例（无需 API Key）

`docs/examples/trace_tool_flow.py` 使用本地模拟的 Chat Completions SSE 响应与临时会话目录，完整展示 HTTP 请求、流式事件、工具调用与 JSONL 落盘过程：

```powershell
uv run --locked --offline python -X utf8 docs/examples/trace_tool_flow.py
```

### 2. 启动编码助手或运行模型演示

先在当前终端配置模型。以下示例使用 OpenAI。

```powershell
$env:OPENAI_API_KEY = "sk-..."
$env:OPENAI_MODEL = "gpt-4o-mini"
# 可选：自定义兼容端点
# $env:OPENAI_BASE_URL = "https://api.openai.com/v1"
```

| 用途 | 命令 |
| --- | --- |
| 启动交互式编码助手 | `uv run agent-lab` |
| 启动 FastAPI/SSE 后端 | `uv run agent-lab-web` |
| 运行多轮工具调用演示 | `uv run python -m core.main` |

Web 工作台 v0.2 支持无密钥启动、DeepSeek / OpenAI 配置与连接测试，以及在授权目录内切换项目。顶栏展示服务状态，输入框下方单独展示模型状态。Web 后端托管构建后的工作台。首次启动前请在 `web/` 中运行 `npm ci` 和 `npm run build`。DeepSeek 的配置方法、界面预览和快捷键见 [Web 工作台指南](web/README.md)。

### 3. 代码集成示例

```python
import asyncio
import os
from pathlib import Path

from core.agent import Agent
from core.events import AgentEnd, MessageUpdate, ToolExecutionEnd, ToolExecutionStart
from core.session import SessionStore
from core.tools import tool
from llm.client import LLM
from llm.config import Config


@tool(is_parallel_safe=True)
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b


async def main() -> None:
    config = Config(
        provider="openai",
        model=os.environ["OPENAI_MODEL"],
        api_key=os.environ["OPENAI_API_KEY"],
        base_url=os.getenv("OPENAI_BASE_URL"),
    )
    async with LLM(config) as llm:
        session = SessionStore(workspace=Path.cwd()).create()
        agent = Agent(
            llm=llm,
            tools=[multiply],
            session=session,
            system_prompt="你是一个擅长使用工具的计算助手。",
        )
        try:
            async for event in agent.prompt_stream("请计算 37 乘以 19"):
                if isinstance(event, MessageUpdate) and event.chunk and event.chunk.content:
                    print(event.chunk.content, end="", flush=True)
                elif isinstance(event, ToolExecutionStart):
                    print(f"\n[Tool] {event.tool_name}({event.args})")
                elif isinstance(event, ToolExecutionEnd):
                    print(f"[Result] {event.result}")
                elif isinstance(event, AgentEnd):
                    print(f"\n[Done] stop_reason={event.stop_reason}, iterations={event.iterations}")
        finally:
            await agent.aclose()


asyncio.run(main())
```

> 使用 DeepSeek 时只需将 `Config(provider="deepseek", model="deepseek-chat", api_key="...")` 传入 `LLM`；若直接构造 `OpenAIProvider` / `DeepSeekProvider`，则可通过环境变量（`OPENAI_API_KEY` / `DEEPSEEK_API_KEY`）或注入 `CredentialManager` 解析密钥。

### 4. 管理长对话

创建 `Agent` 时可以传入 `context_budget=32_000, keep_recent_tokens=8_000`。在这个配置下，请求估算超过 25,600 个 token 时，运行时会先将超长工具输出替换为文件预览。如果仍超预算，再尝试摘要较早的消息，保留近期消息和完整的工具调用组。预算用来触发压缩，不能保证最终请求一定小于预算。

也可以在两轮对话之间调用 `await agent.compact("保留未解决的问题和相关文件")`，或在 CLI 使用 `/compact 保留未解决的问题和相关文件`。压缩只改变后续模型请求。用 `agent.session.get_full_history_messages()` 仍能读取当前分支的完整对话。详见[上下文管理接口](docs/module-reference.md#27-上下文管理corecontext)。

## 目录结构

```text
agent-lab/
├── AGENTS.md                  # 仓库速查与运行约定
├── pyproject.toml             # 包元信息、依赖与 pytest 配置
├── docs/
│   ├── architecture.md        # 架构与数据流详解
│   ├── module-reference.md    # 模块、配置、消息与接口参考
│   ├── development.md         # 开发、兼容约定与交接指南
│   └── examples/
│       └── trace_tool_flow.py # 本地端到端工具流追踪脚本
├── src/
│   ├── agent_lab/             # 编码助手 CLI、Web 服务、工作区工具与审批
│   ├── core/                  # Agent 运行时、循环、上下文、工具、会话与生态
│   │   ├── context/           # 请求视图、预算估算、摘要、缓存与工具输出落盘
│   │   ├── loop/              # 双层循环（cancel / model_turn / tool_turn / runner）
│   │   ├── session/           # JSONL 分支树（O_APPEND + LeafEntry）、乐观锁与图片资产
│   │   └── tools/             # @tool 装饰器、校验、截断与内置工具（todo / task）
│   └── llm/                   # 统一 LLM 门面、消息模型与流式聚合
│       ├── providers/         # OpenAI / DeepSeek 适配器与注册表
│       └── auth/              # 多 Profile 凭据库、OAuth 刷新与配额查询
├── eval/                      # τ-bench Retail 长程上下文评测与消融实验
├── web/                       # React + TypeScript 前端工作台
└── tests/                     # 单元测试（含 tests/core/ 核心运行时套件、Provider、Web 与回归测试）
```

## 本地验证

所有单元测试与追踪示例均基于本地模拟与临时目录，可离线运行：

```powershell
uv run --locked --offline pytest -q tests
uv run --locked --offline python -X utf8 docs/examples/trace_tool_flow.py
```

## 文档导航

- [编码工作台产品需求文档](docs/product-requirements.md)（[Word 评审版](docs/agent-lab-prd.docx)）记录下一阶段的产品规划和验收标准。
- [架构与数据流](docs/architecture.md)：一次用户输入如何流经 Hooks、上下文视图、LLM 流式适配器、工具调度与 JSONL 会话持久化。
- [模块与接口参考](docs/module-reference.md)：`Config`、统一消息与终态、OpenAI/DeepSeek 差异、凭据体系及 `core` 运行时完整 API。
- [开发与交接指南](docs/development.md)：按改动类型定位代码入口、历史兼容约定、关键不变式与测试指南。
- [τ-bench Retail 评测说明](eval/README.md)：长程上下文策略（`full` / `rolling` / `epoch`）的回放与在线消融指南。
