# 开发与交接指南

先按改动定位源码与回归测试。要了解一次调用的顺序，请看[架构与数据流](architecture.md)。查参数和返回值，请看[接口参考](module-reference.md)。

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
| 模型 DAG 计划、结果引用或资源依赖 | `src/core/scheduler/`, `src/core/loop/tool_turn.py`, `src/core/loop/runner.py` | `tests/core/test_model_plan.py`, `tests/core/test_scheduler.py`, `tests/core/test_workspace_locks.py` |
| 修改 JSONL 会话树、乐观锁或 Assets | `src/core/session/`, `src/core/paths.py` | `tests/core/test_session.py`, `tests/core/test_persistence_paths.py` |
| 修改 Hooks、Extensions、Plugins、Skills、Subagents、Memory 或 TaskStore | `src/core/hooks.py`, `src/core/extensions.py`, `src/core/ecosystem.py`, `src/core/plugins.py`, `src/core/skills.py`, `src/core/subagents.py`, `src/core/subagent_tasks.py`, `src/core/memory.py`, `src/core/task_store.py`, `src/core/background.py` | `tests/core/test_agent_runtime.py`, `tests/test_review_regressions.py` |
| 修改编码助手 CLI、工作区工具集或审批策略 | `src/agent_lab/app.py`, `src/agent_lab/cli.py`, `src/agent_lab/approval.py`, `src/agent_lab/tools/` | `tests/test_coding_assistant.py` |
| Web 模型配置、项目权限、聊天与审批 | `src/agent_lab/web/` 下的 `server.py`、`service.py`、`models.py`、`vault.py`、`projects.py` | `tests/test_web_service.py`、`tests/test_web_workbench.py` |
| SSE 回放、断线续传与任务切换 | `src/agent_lab/web/event_stream.py`、`web/src/api/client.ts`、`web/src/store/useAgentStore.ts` | `tests/test_web_event_stream.py`、`tests/test_web_v04.py` |
| 工作模式、计划、文件引用与检查点 | `src/agent_lab/web/` 下的 `plans.py`、`workspace_files.py`、`checkpoints.py`，`src/agent_lab/app.py` | `tests/test_web_v03.py` |
| 进度、补充要求、队列、用量与会话管理 | `src/agent_lab/web/telemetry.py`、`src/agent_lab/web/sessions_v04.py` | `tests/test_web_v04.py` |
| Web 前端和协议 | `web/src/`、`src/agent_lab/web/schemas.py` | [前端检查与构建](../web/README.md#development) |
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
   - `stream()` / `achat_stream()` 逐帧返回 `StreamChunk`。不要依赖末块包含完整响应。`StreamAccumulator.stream()` 将普通请求异常和协作式取消转成 `StreamErrorEvent`，外部 `asyncio.CancelledError` 可以继续传播。
7. **Web 工作模式与检查点**：
   - `ask` / `plan` 只读模式必须在工具过滤、`ToolCallHook` 复核与受管文件工具入口三层阻止源码写入和 Shell 执行；服务端启动策略（如 `--no-shell`、只读目录、`min_approval`）始终优先于前端选择。
   - 受管写工具首次修改文件前必须成功原子落盘原始字节与检查点清单，存储失败或超配额时禁止写入目标文件；撤销操作写前必须二次校验磁盘指纹，遇外部修改冲突保留现场不覆盖，且删除会话绝不隐式撤销文件。
8. **Web 任务、用量与会话恢复**：
   - 运行中补充要求（Steer）必须按 `client_request_id` 去重且在下一安全点至多送达一次；若任务在送达前中止或结束，必须显式标为 `undelivered`，不得自动发起新任务；后续执行队列每项必须生成独立 `task_id` 与检查点，前项中止或失败时自动暂停等待用户确认。
   - 用量统计必须区分主模型、摘要与子代理；缺失用量必须保持 `None` / `"missing"` / `"partial"` 并展示「未返回」，严禁当作 0；缓存命中率仅在分母明确且大于 0 时计算；缺少可追溯计价配置时不得估算费用。
   - 会话分叉与回退必须校验工具调用配对完整且禁止跨越 `compaction_floor`；两者仅操作 JSONL 会话树，绝不修改或撤销磁盘上的工作区源码文件；跨重启草稿记忆默认关闭，且附件正文严禁自动写入浏览器持久化存储。

---

## 3. 测试体系与本地验证

项目将测试分为两类，均使用本地 mock、脚本化 `FakeLLM` 和临时目录，可完全离线运行：

- **`tests/`**：面向 `llm` 适配层（配置、模型、OpenAI/DeepSeek Provider、流式聚合、凭据与 OAuth 认证）、`agent_lab` 编码助手 CLI/工具/Web 服务、`eval` 评测逻辑及代码审查回归用例（`tests/test_review_regressions.py`）。
- **`tests/core/`**：核心运行时契约测试套件，覆盖 Agent 循环、工具并发/串行与超时隔离、会话 `O_APPEND` 与乐观锁、图片资产与路径兼容等。`tests/core/fakes.py` 提供了可复用的 `FakeLLM` 与 `response()` 辅助构造函数，新增运行时测试建议直接复用。

### 调试流式响应和工具调度

- 先运行下方两条追踪命令，比较第二次 HTTP 请求中的 `tool_call_id` 和工具结果。`--plan` 的三个子节点只发布执行进度，最终只有一条外层工具结果进入历史。
- 参数有缺失时，先在 `llm.astream_events()` 核对 `ToolCallDeltaEvent.index` 和参数片段，再检查 `StreamDoneEvent.message.metadata`。`Agent.prompt_stream()` 不转发原始工具参数片段。
- 排查并发顺序时，先看 `scheduler/planner.py` 中的资源冲突和成功依赖，再看 `scheduler/resources.py` 的共享工作区锁。同步工具超时后，工作线程可能继续读写。`WorkspaceLockManager` 必须在该线程退出前拒绝冲突访问，包括来自其他 Agent 的调用。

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

# 追踪两个并发节点及一个引用两者结果的节点，检查下一轮模型只收到一条配对结果
uv run --locked --offline python -X utf8 docs/examples/trace_tool_flow.py --plan
```

首次准备前端依赖时，在仓库根目录执行 `npm --prefix web ci`。修改前端后执行 `npm --prefix web run typecheck` 和 `npm --prefix web run build`。`pyproject.toml` 已预置 `[tool.ruff]` 与 `[tool.pyright]` 配置，便于接入本地或 CI 静态检查。

### 常见开发注意事项

- **Windows 文件原子替换**：在 Windows 上，防病毒软件或并发读句柄可能导致 `os.replace` 偶发 `PermissionError`（`winerror 5/32/33`）。涉及持久化文件替换时，请复用现有的原子写与退避重试辅助逻辑（`llm.auth._storage.atomic_write_text` 或 `Session._write_snapshot`）。
- **文档同步**：修改 `Config` 字段、`TurnOutcome` / `stop_reason` 语义、Provider 差异或默认路径时，请同步更新 [docs/module-reference.md](module-reference.md) 与 [docs/architecture.md](architecture.md)。
