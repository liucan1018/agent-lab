# Agent Lab

Agent Lab 是一个异步 Python Agent 运行时，提供命令行编码助手和本地 Web 工作台。它通过 OpenAI 或 DeepSeek 的 Chat Completions 接口调用模型，调度工具，并把对话按分支保存到本地 JSONL 文件。

[Web 工作台](web/README.md) · [架构与数据流](docs/architecture.md) · [接口参考](docs/module-reference.md) · [开发指南](docs/development.md) · [评测](eval/README.md)

## 先跑一次工具调用

需要 Python 3.11 或更高版本和 [uv](https://docs.astral.sh/uv/)。以下 PowerShell 命令从仓库根目录运行。首次同步可能需要网络，之后的追踪使用模拟响应和临时会话，无需模型密钥。

```powershell
uv sync --locked
uv run --locked --offline python -X utf8 docs/examples/trace_tool_flow.py
uv run --locked --offline python -X utf8 docs/examples/trace_tool_flow.py --plan
```

两次都应看到以下结束事件。

```text
AgentEnd {"final_text": "37 × 19 = 703。", "iterations": 2, "stop_reason": "end_turn"}
```

对照第二次 HTTP 请求的最后一条消息，可以看到两种工具结果。

- 默认模式调用 `multiply`，返回 `703`。
- `--plan` 模式通过 [execute_plan](docs/module-reference.md#execute_plan) 先独立计算 A 和 B，再引用两者的结果计算乘积。三个节点各有执行事件，模型只收到一条与外层调用配对的 `tool` 汇总消息。

## 使用编码助手

### Web 工作台

需要 Node.js 和 npm。首次运行或前端依赖变化后，在仓库根目录构建页面并启动服务。

```powershell
npm --prefix web ci
npm --prefix web run build
uv run --locked --offline agent-lab-web
```

打开 [本地工作台](http://127.0.0.1:8000)。无密钥也能启动和查看历史。在「配置模型」中接入供应商，确认项目后即可提问。界面初始模式为 **Ask**，**Plan** 用于只读规划，**Agent** 可执行修改。文件审批、任务队列、会话回退和撤销范围见 [Web 工作台指南](web/README.md)。

### 命令行

CLI 启动时读取所选供应商的环境变量。在当前终端配置对应的 `*_API_KEY`。模型和基础地址可通过环境变量指定，命令行的 `--model` 和 `--base-url` 优先。

| 供应商 | 必需密钥 | 可选模型名 | 内置默认模型 | 可选基础地址 |
| --- | --- | --- | --- | --- |
| `openai`（默认） | `OPENAI_API_KEY` | `OPENAI_MODEL` | `gpt-4o-mini` | `OPENAI_BASE_URL` |
| `deepseek` | `DEEPSEEK_API_KEY` | `DEEPSEEK_MODEL` | `deepseek-chat` | `DEEPSEEK_BASE_URL` |

在 PowerShell 中可用 `$env:OPENAI_MODEL = "gpt-4o-mini"` 设置当前终端的模型名。后两个示例分别需要 OpenAI 和 DeepSeek 密钥。`uv` 的 `--offline` 仅约束依赖解析，发送提示仍会请求模型，可能产生费用。

```powershell
# 仅查看参数，无需密钥
uv run --locked --offline agent-lab --help

# 交互模式，在当前工作区逐次确认文件写入，禁用 Shell
uv run --locked --offline agent-lab --approval ask --no-shell

# 单次请求
uv run --locked --offline agent-lab --provider deepseek --approval ask --no-shell "解释 README 中的追踪示例"
```

CLI 默认策略 `safe` 只对匹配高风险模式的 Shell 命令询问，文件写入和编辑可直接执行。`ask` 对 `write_file`、`edit_file` 和 `bash` 逐次询问，`auto` 跳过这些审批。`--no-shell` 仅禁用 `bash`。需要只读问答时可用工作台的 Ask 模式。

交互时用 `/tools` 查看工具，`/sessions` 列出历史，`/resume <唯一前缀>` 恢复会话，`/new` 另开会话，`/help` 查看全部命令。新会话保存在工作区的 `.agent-lab/sessions/`。默认会话仓库也能打开 `.my_agent_core/sessions/` 中的历史。

## 在 Python 中使用

下面的示例读取 `OPENAI_API_KEY`，向模型提供一个乘法工具。将代码保存为 `example.py`，在仓库根目录执行 `uv run --locked python example.py`。模型是否调用工具由实际回复决定。

```python
import asyncio
import os
from pathlib import Path

from core.agent import Agent
from core.events import AgentEnd, MessageUpdate, ToolExecutionEnd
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
        model=os.getenv("OPENAI_MODEL") or "gpt-4o-mini",
        api_key=os.environ["OPENAI_API_KEY"],
        base_url=os.getenv("OPENAI_BASE_URL"),
    )
    async with LLM(config) as llm:
        session = SessionStore(workspace=Path.cwd()).create()
        agent = Agent(llm=llm, tools=[multiply], session=session)
        try:
            async for event in agent.prompt_stream("请调用 multiply 计算 37 乘以 19"):
                if isinstance(event, MessageUpdate) and event.chunk and event.chunk.content:
                    print(event.chunk.content, end="", flush=True)
                elif isinstance(event, ToolExecutionEnd):
                    print(f"\n{event.tool_name} -> {event.result}")
                elif isinstance(event, AgentEnd):
                    print(f"\n{event.stop_reason} ({event.iterations} 轮)")
        finally:
            await agent.aclose()


asyncio.run(main())
```

- 只需要最终文本时，用 `answer = await agent.run("请调用 multiply 计算 37 乘以 19")` 替换整个 `async for` 循环。两个入口各自启动一次运行。[终态表](docs/module-reference.md#agent-end) 列出了返回值与异常。
- 运行时只在完整助手消息的 `metadata["stop_reason"] == "tool_calls"` 时派发工具。失败、阻断或截断的调用也会收到相同 ID 的结果。了解参数如何逐帧组装，见 [流式聚合示例](docs/study-notes.md#stream-accumulator)。
- 长对话可为 `Agent` 设置 `context_budget=32_000, keep_recent_tokens=8_000`。估算超过 25,600 个 token 时先尝试缩短大工具输出，必要时摘要旧消息。两次运行之间也可调用 `await agent.compact("保留未解决的问题")`。压缩只改变[模型请求视图](docs/module-reference.md#context-manager)，完整分支仍可通过 `session.get_full_history_messages()` 读取。

## 开发与阅读

```powershell
uv run --locked --offline pytest -q tests
```

| 想做什么 | 从这里开始 |
| --- | --- |
| 跟踪一次输入到会话落盘 | [架构与数据流](docs/architecture.md) · [追踪脚本](docs/examples/trace_tool_flow.py) |
| 查询配置、事件、工具协议和 Web API | [模块与接口参考](docs/module-reference.md) |
| 修改代码、定位测试 | [开发与交接指南](docs/development.md) · [仓库约定](AGENTS.md) |
| 开发工作台 | [前端开发与扩展](web/README.md#development) · [FastAPI 路由](src/agent_lab/web/server.py) |
| 比较长上下文策略 | [τ-bench Retail 评测](eval/README.md) · [固定轨迹回放结果](eval/replay-results.md) |
| 阅读源码和复习 | [离线学习笔记](docs/study-notes.md) · [LLM 实现导读](docs/llm_classes_overview.md) · [面试复习](docs/agent-lab-interview.md) |
| 查阅历史产品设计 | [基于 v0.1.0 的需求评审稿](docs/product-requirements.md) · [Word 版](docs/agent-lab-prd.docx) |
