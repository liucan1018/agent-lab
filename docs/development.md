# 开发与交接指南

本文档面向接手功能开发、缺陷修复或扩展定制的开发者，提供按改动类型的入口索引、核心不变式、兼容约定以及本地测试验证流程。

---

## 1. 按改动类型查找入口

| 改动类型 | 主要代码入口 | 关联测试 |
| :--- | :--- | :--- |
| 新增或调整 LLM Provider | `src/llm/providers/registry.py`, `src/llm/providers/openai.py`, `src/llm/providers/deepseek.py`, `src/llm/providers/_chat_completions.py` | `tests/test_openai_provider.py`, `tests/test_deepseek_provider.py`, `tests/test_llm_client.py` |
| 扩展消息、内容块或终态模型 | `src/llm/models.py`, `src/llm/config.py`, `src/llm/events.py`, `src/llm/stream.py` | `tests/test_llm_models.py`, `tests/test_stream.py` |
| 修改凭据解析或 OAuth 刷新 | `src/llm/credentials.py`, `src/llm/errors.py`, `src/llm/auth/` | `tests/test_credentials.py`, `tests/test_auth.py` |
| 调整 Agent 主循环、终态或重试 | `src/core/agent.py`, `src/core/loop/`, `src/core/retry.py`, `src/core/events.py`, `src/core/message_queue.py` | `tests/core/test_agent_runtime.py`, `tests/test_review_regressions.py` |
| 修改请求视图、预算估算或摘要边界 | `src/core/context/manager.py`, `budget.py`, `cache.py`, `src/core/tool_history.py` | `tests/core/test_context.py`, `tests/test_eval.py`, `tests/test_review_regressions.py` |
| 修改摘要提示、文件足迹、工具输出落盘或缓存恢复 | `src/core/context/summary.py`, `storage.py`, `src/core/session/session.py` | `tests/core/test_context.py`, `tests/core/test_persistence_paths.py`, `tests/core/test_session.py` |
| 新增/修改工具装饰器、校验或调度 | `src/core/tools/core.py`, `src/core/tools/prompt.py`, `src/core/registry.py`, `src/core/tools/builtin/` | `tests/core/test_tools.py` |
| 修改 JSONL 会话树、乐观锁或 Assets | `src/core/session/`, `src/core/paths.py` | `tests/core/test_session.py`, `tests/core/test_persistence_paths.py` |
| 修改 Hooks、Extensions、Plugins、Skills、Subagents、Memory 或 TaskStore | `src/core/hooks.py`, `src/core/extensions.py`, `src/core/ecosystem.py`, `src/core/plugins.py`, `src/core/skills.py`, `src/core/subagents.py`, `src/core/subagent_tasks.py`, `src/core/memory.py`, `src/core/task_store.py`, `src/core/background.py` | `tests/core/test_agent_runtime.py`, `tests/test_review_regressions.py` |
| 修改编码助手 CLI、工作区工具集或审批策略 | `src/agent_lab/app.py`, `src/agent_lab/cli.py`, `src/agent_lab/approval.py`, `src/agent_lab/tools/` | `tests/test_coding_assistant.py` |
| 修改 Web FastAPI/SSE 后端或前端工作台 | `src/agent_lab/web/`, `web/src/` | `tests/test_web_service.py`、`tests/test_web_workbench.py`（前端：`cd web && npx tsc --noEmit`） |
| 调整 τ-bench 评测策略或指标 | `eval/experiment.py`, `eval/policies.py`, `eval/metrics.py`, `eval/report.py`, `eval/tau.py` | `tests/test_eval.py` |

---

## 2. 核心不变式与兼容约定

在修改运行时或适配层时，必须维持以下契约，避免破坏既有行为：

1. **工具执行门控**：工具执行必须以完整助手消息的 `metadata.stop_reason == "tool_calls"` 为唯一依据。在 `refusal`、`content_filter`、`length`、`aborted`、`provider_error`、`unknown` 等未确认终态下，绝不能派发工具执行。
2. **工具调用历史配对**：历史中每一条 `assistant` 工具调用都必须有相同 `tool_call_id` 的 `role="tool"` 结果消息紧随其后；无论发生异常、Hook 阻断、长度截断还是用户取消，都必须合成错误结果维持配对。
3. **非破坏性请求视图**：`ContextManager.prepare()` 只能构造并返回新的请求消息列表，不得原地修改 `Agent.messages` 或破坏 `Session` 中保存的完整分支历史。
4. **会话并发与目录兼容**：
   - 所有会话写入必须经过 `_edit()` 的文件锁与 SHA-256 乐观锁检查（冲突抛 `SessionConflictError`），写入失败时必须回滚内存状态。
   - 新状态默认写入 `.agent-lab/`，但路径解析与 `SessionStore` 必须保持对 `.my_agent_core/` 历史目录的兼容读取与跨目录 `fork`（含图片资产复制）。
5. **凭据与安全边界**：
   - 密钥字段必须使用 `SecretStr`，错误信息与普通序列化严禁泄露明文密钥。
   - Google OAuth 凭据严禁发送到默认官方 OpenAI / DeepSeek 端点，必须通过 `_check_endpoint` 绑定自定义网关 `base_url`。
   - `ExtensionManager` 仅加载调用方显式传入的 `extension_dirs`，不得静默自动执行工作区内的任意 Python 文件。
6. **LLM 门面与 Provider 边界**：
   - 通过 `LLM(Config(...))` 构造且未注入 `credentials` 时，要求显式提供 `Config.api_key`。
   - 直接构造 `OpenAIProvider` / `DeepSeekProvider` 时，允许通过环境变量或注入 `CredentialManager` 解析密钥。
   - `StreamAccumulator.stream()` 对外维持 Never-Throw 契约，异常与取消统一转为 `StreamErrorEvent`。

---

## 3. 测试体系与本地验证

项目将测试分为两类，均使用本地 mock、脚本化 `FakeLLM` 和临时目录，可完全离线运行：

- **`tests/`**：面向 `llm` 适配层（配置、模型、OpenAI/DeepSeek Provider、流式聚合、凭据与 OAuth 认证）、`agent_lab` 编码助手 CLI/工具/Web 服务、`eval` 评测逻辑及代码审查回归用例（`tests/test_review_regressions.py`）。
- **`tests/core/`**：核心运行时契约测试套件，覆盖 Agent 循环、工具并发/串行与超时隔离、会话 `O_APPEND` 与乐观锁、图片资产与路径兼容等。`tests/core/fakes.py` 提供了可复用的 `FakeLLM` 与 `response()` 辅助构造函数，新增运行时测试建议直接复用。

### 调试上下文压缩

- 用 `FakeLLM` 按调用顺序提供摘要和主回复。摘要请求使用 `tools=[]`，可通过 `llm.calls` 核对旧摘要、增量消息和保留尾部。构造缓存场景时使用 `restore_cache()` 和 `prepare()`。
- 检查事件顺序时，在 `agent.subscribe()` 注册的监听器里重新打开会话。收到 `ContextCompacted` 时应能读取新摘要。同一节点连续压缩时，以最后一次成功写入为准。
- 评测中的 `rolling` 通过 `_should_compact(tokens, *, has_cache)` 定制触发条件。首次判断计入工具定义开销，之后随切点推进更新摘要。它关闭落盘预览和用量校准，切点、摘要及失败处理和默认策略共用。

### 必跑验证命令

在仓库根目录（Python `>= 3.11`，完成 `uv sync --locked` 后）执行：

```powershell
# 运行全部单元测试与核心运行时套件（pyproject.toml 已配置 testpaths = ["tests"]）
uv run --locked --offline pytest -q tests

# 运行端到端本地模拟工具流追踪示例
uv run --locked --offline python -X utf8 docs/examples/trace_tool_flow.py
```

若修改了前端代码（`web/src/`），请在 `web/` 目录额外执行 `npx tsc --noEmit` 与 `npm run build`。`pyproject.toml` 已预置 `[tool.ruff]` 与 `[tool.pyright]` 配置，便于接入本地或 CI 静态检查。

### 常见开发注意事项

- **Windows 文件原子替换**：在 Windows 上，防病毒软件或并发读句柄可能导致 `os.replace` 偶发 `PermissionError`（`winerror 5/32/33`）。涉及持久化文件替换时，请复用现有的原子写与退避重试辅助逻辑（`llm.auth._storage.atomic_write_text` 或 `Session._write_snapshot`）。
- **同步写工具超时防护**：若新增或修改工具调度逻辑，需保留 `ToolRegistry._unfinished_writes` 对未退出同步工作线程的互斥守卫，避免超时后重入导致底层状态竞争。
- **文档同步**：修改 `Config` 字段、`TurnOutcome` / `stop_reason` 语义、Provider 差异或默认路径时，请同步更新 [docs/module-reference.md](module-reference.md) 与 [docs/architecture.md](architecture.md)。
