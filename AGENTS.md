# Agent Lab 仓库指南

Agent Lab 是一个 Python Agent 运行时。`core.agent.Agent` 所在的调度层负责模型轮次、工具、事件和会话。`llm` 层把 OpenAI 与 DeepSeek 的 Chat Completions 请求和响应转换为统一类型。

## 阅读入口

- 接手功能或修复缺陷时，按改动类型查找入口、兼容约定和测试。 [开发与交接指南](docs/development.md)
- 了解一次输入如何变为模型请求、工具调用和会话记录。 [架构与数据流](docs/architecture.md)
- 查询模型配置、消息字段、终态和供应商差异。 [模块与接口参考](docs/module-reference.md)

## 运行约定

- 应用使用 `core.agent.Agent` 的 `prompt_stream()` 消费运行事件，或 `await run()` 获取最终文本。`uv run agent-lab` 启动编码助手 CLI，`uv run agent-lab-web` 启动 FastAPI/SSE Web 服务，`python -m core.main` 运行最小演示。
- `llm.client.LLM(Config(...))` 根据 `Config.provider` 路由，当前注册 `openai` 和 `deepseek`。门面构造要求 `Config.api_key`，直接构造 Provider 可以使用环境变量或注入 `CredentialManager`。
- 工具执行以完整助手消息的 `metadata.stop_reason == "tool_calls"` 为准。每条 assistant 工具调用在历史中都需要同 ID 的 tool 结果，错误和中断也要保留配对。
- 模型请求视图可以压缩或修复历史。`Session` 维护用于恢复的完整分支，写入时检查磁盘版本。新会话使用 `.agent-lab/sessions/`，默认仓库也能打开 `.my_agent_core/sessions/` 中的会话。

## 本地验证

在仓库根目录使用 Python 3.11 或以上版本与 `uv`。完成 `uv sync --locked` 后，运行以下命令。测试和跟踪示例使用模拟响应和临时会话。

```powershell
uv run --locked --offline pytest -q tests
uv run --locked --offline python -X utf8 docs/examples/trace_tool_flow.py
```
