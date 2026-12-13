# 模块与接口参考

本文档提供 Agent Lab 各公开模块的配置项、核心数据模型、终态语义、供应商差异及主要 API 索引。

---

## 1. `llm` 层参考

### 1.1 `llm.config.Config`

`Config` 是不可变（`frozen=True`）且禁止未知字段（`extra="forbid"`）的 Pydantic 模型：

| 字段 | 类型 | 默认值 | 校验与说明 |
| :--- | :--- | :--- | :--- |
| `provider` | `str` | `"openai"` | 路由键，当前注册 `"openai"`、`"deepseek"` |
| `model` | `str \| None` | `None` | 默认模型名；调用时未显式传 `model` 则使用该值 |
| `api_key` | `SecretStr \| None` | `None` | 敏感字段，默认脱敏防日志泄露 |
| `temperature` | `float \| None` | `None` | `0.0 <= temperature <= 2.0`；为 `None` 时不传给上游 |
| `max_tokens` | `int \| None` | `None` | `>= 1`；OpenAI 映射为 `max_completion_tokens`，DeepSeek 映射为 `max_tokens` |
| `timeout` | `int` | `30` | 请求超时秒数（`>= 1`） |
| `max_retries` | `int` | `3` | 传递给底层 OpenAI SDK 的重试次数（`>= 0`） |
| `base_url` | `str \| None` | `None` | 自定义 Chat Completions 端点 |

### 1.2 `llm.client.LLM` 门面

```python
LLM(config: Config, *, credentials: CredentialManager | None = None)
```

- **构造校验**：`config` 必须是 `Config` 实例；`config.provider` 必须存在于 `PROVIDER_REGISTRY`。当未传入 `credentials` 时，**强制要求 `config.api_key` 非空**（否则抛 `ValueError`）；传入 `credentials` 时交由 `CredentialManager` 解析。
- **核心方法**：
  - `chat(messages, *, tools=None, model=None, **kwargs) -> Response`
  - `stream(messages, *, tools=None, model=None, **kwargs) -> Iterator[StreamChunk]`
  - `async achat(messages, *, tools=None, model=None, **kwargs) -> Response`
  - `async achat_stream(messages, *, tools=None, model=None, **kwargs) -> AsyncIterator[StreamChunk]`
  - `async astream_events(messages, *, tools=None, model=None, signal=None, **kwargs) -> AsyncIterator[StreamEvent]`
  - `close()` / `async aclose()` 及同步/异步上下文管理器协议（`with` / `async with`）。

### 1.3 统一消息与响应模型（`llm.models`）

- **`MessageContent`**：`str | list[ContentBlock]`，其中 `ContentBlock` 以 `type` 判别：
  - `TextContent`：`{"type": "text", "text": str}`
  - `ImageContent`（`ImageBlock`）：`{"type": "image", "mime_type": "image/png" | "image/jpeg" | "image/gif" | "image/webp", ...}`，自动将 `"image/jpg"` 归一化为 `"image/jpeg"`，要求内联 `data` 或磁盘 `asset_path` 至少存在其一；可选字段 `sha256`、`width`、`height`、`size_bytes`。
- **`Message`**：
  - `role: Literal["system", "developer", "user", "assistant", "tool"]`
  - `content: MessageContent`
  - `metadata: dict[str, Any] | None = None`（常用键：`model`, `finish_reason`, `stop_reason`, `tool_calls`, `usage`, `reasoning_content`, `refusal`, `tool_call_id`, `tool_name`, `is_error`, `terminate`）
  - `@property text_content -> str`：纯文本视图。
- **`ToolCall`**：
  - 字段：`id: str`, `name: str`, `args: dict[str, Any]`, `error: str | None = None`, `raw_arguments: Any = None`。
  - 校验 `args` 严格可 JSON 序列化（拒绝 `NaN`/`Inf`、循环引用、非字符串 key）；从外部 wire dict 反序列化时若 JSON 参数损坏，不抛异常而是记录 `error` 与 `raw_arguments`。
  - `to_wire_dict()`（有错误时抛 `ValueError`）与 `to_history_wire_dict()`（历史回放允许保留字符串 `raw_arguments`）。
- **`Response`**（`extra="forbid"`）：
  - 字段：`content: str`（`None` 自动归一化为 `""`）、`model: str`、`tool_calls: list[ToolCall] | None`、`reasoning_content: str | None`、`refusal: str | None`、`usage: dict[str, int] | None`、`finish_reason: str | None`。
  - `@property outcome -> TurnOutcome`；`to_message(role="assistant", stop_reason=None) -> Message`。
- **`StreamChunk`**：`content: str`, `finish_reason`, `tool_calls`, `usage`, `metadata`, `response: Response | None`。

### 1.4 终态归一化（`TurnOutcome` 与 `stop_reason`）

`llm.models.TurnOutcome` 枚举将各厂商 `finish_reason` 归一化为统一语义（经 `normalize_finish_reason(reason, has_tool_calls, has_refusal=...)`）：

| `TurnOutcome` 值 | 常见上游来源 | 含义 |
| :--- | :--- | :--- |
| `"completed"` | `stop`（无工具调用与拒答） | 正常生成结束 |
| `"tool_calls"` | `tool_calls` 或 `stop` + 含工具调用 | 模型请求执行工具 |
| `"refusal"` | 含 `refusal` 内容 | 模型明确拒答（优先于 `completed`/`tool_calls`） |
| `"length"` | `length` / `max_tokens` | 达到输出长度上限被截断 |
| `"content_filter"` | `content_filter` | 触发内容安全过滤 |
| `"aborted"` | `aborted` / 取消 | 请求被中止 |
| `"provider_error"` | `insufficient_system_resource` 等 | 上游服务资源或协议错误 |
| `"unknown"` | 未识别或缺失的 `finish_reason` | 未知终态 |

### 1.5 流式事件与聚合器（`llm.events`, `llm.stream`）

`StreamEvent` 子类（均为不可变 dataclass）：
- `StreamStartEvent(partial)`
- `TextDeltaEvent(delta, partial)`、`ThinkingDeltaEvent(delta, partial)`、`RefusalDeltaEvent(delta, partial)`
- `ToolCallDeltaEvent(index, delta, partial)`（预留类型）、`ToolCallDoneEvent(index, tool_call, partial)`
- `StreamDoneEvent(message, usage)`
- `StreamErrorEvent(error, stop_reason, exc)`（`stop_reason` 为 `"error"` 或 `"cancelled"`）

`StreamAccumulator.stream(source, signal=None)` 提供 **Never-Throw** 保证：
- 流式读取期间暂不触发 `ToolCallDoneEvent`，待底层流无错关闭且确认 `stop_reason == "tool_calls"` 后，才为无 `error` 的工具调用逐一发射 `ToolCallDoneEvent` 与 `StreamDoneEvent`。
- 任何异常或取消均转为 `StreamErrorEvent`，并确保关闭底层异步流。

### 1.6 OpenAI 与 DeepSeek 供应商差异

`DeepSeekProvider` 继承自 `OpenAIProvider`，两者均注册在 `llm.providers.registry.PROVIDER_REGISTRY`：

| 对比维度 | `OpenAIProvider` (`openai`) | `DeepSeekProvider` (`deepseek`) |
| :--- | :--- | :--- |
| 默认环境变量 | `OPENAI_API_KEY` | `DEEPSEEK_API_KEY` |
| 密钥强制策略 | 直接构造且未传 `credentials` 时允许回退 SDK 环境变量 | 始终强制解析密钥，不回退 OpenAI 环境变量 |
| SDK 自定义头继承 | 保留 | 清除 `_custom_headers`、`organization`、`project` |
| 默认 `base_url` | `Config.base_url`（凭据库模式下回落 `OPENAI_BASE_URL` 或 `https://api.openai.com/v1`） | `Config.base_url or "https://api.deepseek.com"` |
| Token 上限字段 | `Config.max_tokens` → `max_completion_tokens` | 禁止同时传 `max_tokens` 与 `max_completion_tokens`；统一转为 `max_tokens` |
| 角色与多模态图片 | `image_roles=("user",)`；保留 `developer` 角色与 `assistant.refusal` | `image_roles=("user", "tool")`；`developer` 转为 `system`；`system`/`assistant` 内容展平为纯文本，`refusal` 合并入 `content` |
| `reasoning_content` | 接收响应/流式增量；**不回传**到历史请求 | 接收同 OpenAI；历史回传时将 `assistant.metadata["reasoning_content"]` 写入请求体 |
| 工具限制 | 拒绝旧版 `functions` / `function_call` | 额外拒绝 `deepseek_web_search` 与 `deepseek_read_url` 服务端工具 |
| `usage` 缓存统计 | 将 `prompt_tokens_details.cached_tokens` 或 `prompt_cache_hit_tokens` 统一归一化为 `cache_read_tokens` | 同 OpenAI（共用 `_usage()`） |

### 1.7 凭据与认证子系统（`llm.credentials`, `llm.auth`, `llm.errors`）

- **`CredentialManager`**：线程安全（`RLock`），解析优先级为：**显式 `api_key` > 运行时 `set()` 内存密钥 > `AuthManager` 持久化凭据库（带 Profile 与端点校验） > 环境变量**。缺失时 `require()` / `arequire()` 抛出 `llm.errors.CredentialError`。
- **`AuthManager`**（`llm.auth.manager`）：默认持久化于 `$AGENT_LAB_HOME/auth.json` 或 `~/.agent-lab/auth.json`，跨进程 `FileLock` 加锁与原子写回。支持多 Profile 的 `ApiKeyCredential`（支持字面量、`$ENV`/`${ENV}` 以及显式 `allow_command=True` 时的 `!command`）与 `OAuthCredential`（Google OAuth 令牌自动刷新与并发去重）。安全策略强制 Google OAuth 凭据必须绑定自定义网关 `base_url`，禁止发送至官方 OpenAI/DeepSeek 端点。异常类型为 `AuthStoreError`。
- **`AntigravityAuthResolver` 与 `retrieve_user_quota_summary`**（`llm.auth.antigravity`, `llm.auth.quota`）：提供 Antigravity 凭据链发现、刷新及配额查询（`QuotaBucket`）。

---

## 2. `core` 层参考

### 2.1 `core.agent.Agent` 与 `AgentConfig`

构造参数均为 keyword-only，支持传入结构化 `AgentConfig`（同名显式 keyword 参数优先覆盖 `config` 对应字段）：

```python
Agent(
    *,
    llm: LLM,
    tools: list[Tool],
    session: Session,
    config: AgentConfig | None = None,
    system_prompt: str | None = None,
    context_budget: int | None = None,
    keep_recent_tokens: int | None = None,
    context_manager_factory: Callable[..., ContextManager] = ContextManager,
    skill_dirs: Sequence[str | Path] | None = None,
    model: str | None = None,
    subagent_dirs: Sequence[str | Path] | None = None,
    extension_dirs: Sequence[str | Path] | None = None,
    plugin_dirs: Sequence[str | Path] | None = None,
    memory_dir: str | Path | None | Literal[False] = None,
    task_store: TaskStore | Path | str | None | Literal[False] = None,
    steering_mode: Literal["one-at-a-time", "all"] = "one-at-a-time",
    followup_mode: Literal["one-at-a-time", "all"] = "one-at-a-time",
    hooks: Sequence[tuple[type, Callable[..., Any]]] | None = None,
    retry_policy: AutoRetryPolicy | None = None,
    max_turns: int = 32,
    ecosystem: AgentEcosystem | None = None,
)
```

主要方法：
- `async prompt_stream(user_input: MessageContent) -> AsyncIterator[Event]`：主事件流入口（内置 `is_running` 并发防重入守卫）。
- `async run(user_input: MessageContent) -> str | None` 消费完整事件流，等本轮清理结束后再返回或抛错。被钩子阻断后可以立即发起下一轮请求。
- `steer(message)` / `follow_up(message)` / `clear_queue()`：控制轮间插话与宏任务接力队列。
- `abort()`：取消当前运行、清空队列并终止所有后台进程。
- `subscribe(listener) -> Callable[[], None]`：注册只读事件订阅器，返回取消订阅函数。
- `async initialize()` / `async aclose()` / `async invoke_skill(name, instructions="")` / `async compact(instructions=None)` / `reset()`。

> 核心循环已拆分为 `core.loop` 子包（`cancel.py`、`model_turn.py`、`tool_turn.py`、`runner.py`），通过 `core.loop` 保持全部公开与内部测试导出兼容；模型推理轮次自动以 `max_retries=0` 禁用底层 OpenAI SDK 隐式重试，由 `core.retry.AutoRetryPolicy` 单点接管。

### 2.2 `AgentEnd.stop_reason` 终态语义

| `stop_reason` | 触发条件 | `Agent.run()` 行为 |
| :--- | :--- | :--- |
| `"end_turn"` | 正常结束、工具返回 `terminate=True`、或截断续写达 3 次上限后无 follow-up | 返回 `final_text` |
| `"refusal"` | 模型返回 `TurnOutcome.REFUSAL` | 返回 `final_text` |
| `"content_filter"` | 模型返回 `TurnOutcome.CONTENT_FILTER` | 返回 `final_text` |
| `"cancelled"` | `abort()` / `CancellationToken` 触发或模型返回 `aborted` | 返回 `"(cancelled)"` |
| `"blocked"` | `UserInputHook`、`AgentStartHook` 或 `BeforeModelCallHook` 阻断 | 返回 `final_text or "(blocked)"` |
| `"error"` | 模型流错误、`provider_error`/`unknown`，或非 `tool_calls`/`length` 终态却携带未确认工具调用 | 抛出 `RuntimeError` |
| `"max_turns"` | 达到 `max_turns` 轮次上限 | 抛出 `RuntimeError` |

### 2.3 事件系统（`core.events`）

所有事件均为不可变 `@dataclass(frozen=True)`，继承 `Event(timestamp: float)`：
- **运行与轮次**：`AgentStart`、`AgentEnd`、`TurnStart`、`TurnEnd`
- **消息流**：`MessageStart`、`MessageUpdate`（携带 `chunk: StreamChunk | None`）、`MessageEnd`
- **工具执行**：`ToolExecutionStart`、`ToolExecutionUpdate`、`ToolExecutionEnd`（含 `is_error`, `terminate`）
- **运维与生态**：`ContextCompacted`、`ToolsChanged`、`AutoRetryStart`、`AutoRetryEnd`

### 2.4 Hooks 拦截点（`core.hooks`）

通过 `Agent(hooks=...)`、`agent.hooks.register(HookType, fn)` 或 `ExtensionAPI.on(HookType, fn)` 注册，返回 `HookResult` 实现放行、改写或阻断（`block=True` 短路）：
1. `UserInputHook`：用户输入进入循环前（可改写 `updated_input` 或阻断）。
2. `AgentStartHook`：同步历史后、进入主循环前（可仅对本次运行改写 `system_prompt` 或阻断）。
3. `BeforeModelCallHook`：每次模型调用前（可替换请求视图 `messages` 或阻断）。
4. `ToolCallHook`：每个工具执行前（回调抛出异常时默认安全阻断工具执行）。
5. `ToolResultHook`：每个工具完成后（可改写结果、错误态或 `terminate` 标志）。

### 2.5 工具系统（`core.tools` & `core.registry`）

- **`@tool` 装饰器**：
  ```python
  @tool(
      name=None,
      description=None,
      prompt_snippet=None,
      prompt_guidelines=None,
      params_model=None,
      raw_schema=None,
      timeout=None,
      is_parallel_safe=False,
  )
  ```
  - 未指定 `raw_schema` 时基于函数类型注解自动生成 Pydantic 严格模型（`extra="forbid"`），缺少类型标注或含 `*args`/`**kwargs` 抛出 `TypeError`。
  - 框架保留注入参数（不进入 JSON Schema）：`on_update`、`signal`、`tool_call_id`。
  - `ToolResult(ok, data, error, meta, terminate=False)`：序列化时保留合法 `list[ContentBlock]`，其余文本按默认上限 `50KB` / `2000` 行截断。
- **内置工具**：
  - `todo`（`core/tools/builtin/todo.py`）：操作 `TaskStore`（`create` / `update` / `list` / `get` / `clear` / `write`），配合 `TaskGuardHook` 防遗漏进行中任务。
  - `task`（`core/tools/builtin/subagent.py`）：启动隔离的子代理任务（`prompt`, `agent_type="default"`）。
  - `memory`（`core/memory.py`）：操作持久化记忆文件 `MEMORY.md` / `USER.md`（`add` / `replace` / `remove`）。

### 2.6 会话与存储（`core.session`）

- **`SessionStore(root=None, workspace=None)`**：提供 `create()`、`list()`（返回按 `created_at` 倒序的 `SessionMeta`）、`open(session_id_or_prefix)`、`fork(session_id_or_prefix)`、`delete(session_id_or_prefix)`。
- **`Session`**：提供 `load()`、`add_message()`、`add_summary_cache()`、`get_latest_compaction_cache()`、`rewind(entry_id)`、`fork()`、`reset()`、`save()`、`get_state()`。
- **11 种多态 `SessionEntry`**（`core/session/entries.py`，JSON 序列化使用 camelCase 别名）：`SessionInfoEntry`、`SessionHeaderEntry`、`MessageEntry`、`ModelChangeEntry`、`ThinkingLevelChangeEntry`、`CompactionEntry`、`BranchSummaryEntry`、`LabelEntry`、`LeafEntry`、`CustomEntry`、`CustomMessageEntry`。
- **关键默认路径**（`core/paths.py`）：
  - 工作区状态目录：优先 `.agent-lab/`，兼容读取 `.my_agent_core/`。
  - 会话目录：`.agent-lab/sessions/`（同步兼容读取 `.my_agent_core/sessions/`）。
  - 生态默认目录：`.agents/plugins`、`.agents/skills`、`.agents/agents`。

### 2.7 上下文管理（`core.context`）

应用通过 `agent.context_manager` 访问当前管理器。直接集成或实现评测策略时，公共导入路径仍为 `from core.context import ContextManager, estimate_tokens`。

| 接口 | 行为 |
| --- | --- |
| `ContextManager(llm=..., budget=100_000, keep_recent_tokens=None, results_dir=None, tool_output_max_chars=20_000)` | 所有参数均按名称传入。独立使用时默认不写工具文件。Agent 会按会话设置 `results_dir` |
| `await ctx.prepare(messages)` | 返回供本轮模型使用的新列表，可复用缓存。自动压缩失败时返回本次已构造的视图，保留可用的预览 |
| `ctx.record_usage(usage)` / `ctx.context_tokens` | 校准后续估算。读数优先使用最近视图的估算值，还没有视图时返回最近的实际输入用量 |
| `ctx.set_budget(budget)` | 重算 80% 触发阈值。仅当构造时未显式指定近期窗口时，同步调整 `keep_recent_tokens` |
| `await ctx.compact(messages, instructions=None)` / `await ctx.force_compact(messages, instructions=None)` | 忽略触发阈值，从原始历史重做摘要。生成失败时返回传入历史的副本，保留上次有效缓存 |
| `ctx.restore_cache(summary=..., covered_count=..., retained_tail=...)` | 恢复已有快照，不触发新压缩事件 |
| `ctx.reset()` | 清空摘要、用量校准和待写入信息，保留预算配置 |

需要将手动摘要写入会话时，请用 `await agent.compact(instructions)`。成功后，订阅者会收到一次 `ContextCompacted`。其中 `tokens_before` 是完整历史的估算值，`tokens_after` 是包含新摘要的视图估算值，`summarized_count` 仅统计本次交给摘要模型的消息数。直接操作 `ContextManager` 时，调用方需在下次构建视图前读取 `pending_compaction`。

---

## 3. 产品层（`agent_lab` / `web`）与 `eval` 模块

- **`agent_lab.cli`（`uv run agent-lab`）**：交互式编码助手 CLI，支持单次执行与 REPL 模式、非阻塞输入与审批、优雅 `Ctrl+C` 中止、斜杠命令（`/help`, `/tools`, `/skills`, `/skill`, `/sessions`, `/resume`, `/new`, `/clear`, `/compact`, `/exit`）与 `--extension-dir`。
- **`agent_lab.tools` 与 `agent_lab.approval`**：内置工作区隔离工具集（`ls`, `find`, `grep`, `read_file`, `write_file`, `edit_file`, `bash`），采用目录层级剪枝、原子写回、严格 UTF-8/CRLF 保护与有界输出捕获；审批门禁支持 `auto` / `safe` / `ask` 三种策略（且子代理自动继承父 Agent 的 `ToolCallHook` / `ToolResultHook`）。
- **`agent_lab.web`（`uv run agent-lab-web`）与 `web/` 前端**：
  - v0.2 支持无密钥启动。使用 `GET/POST /api/models` 查询与保存配置，`POST /api/models/{id}/select` 选择，`POST/DELETE /api/models/{id}/test` 测试与取消，`DELETE /api/models/{id}` 删除。上述含 ID 的接口需要 `version` 查询参数。未配置时聊天与摘要返回 409。
  - `GET /api/projects` 读取授权根和最近列表。先用 `POST /api/projects/inspect` 校验路径，再用 `POST /api/projects/open` 传入 `path` 与 `expected_id`，可选 `replace_id` 重新定位。响应包含 health、sessions、history 和 tools。使用 `PATCH/DELETE /api/projects/{id}` 固定或移除快捷入口。
  - 项目内 API 用 `X-Project-Id` 指明工作区，省略时始终访问启动项目。聊天传入 `session_id` 或 `draft: true`，可附带 `model_version` 校验目标。Web 默认审批为 `ask`，CLI 保持原策略。配置目录为 `~/.agent-lab/web/<启动项目ID>/`。
  - `WebAgentService` 按 `session_id` 隔离运行态并支持空闲运行时 LRU 淘汰；SSE 帧附带递增 `id: <seq>`，客户端断线不误杀后台运行任务。
  - 核心 REST/SSE 端点：`GET /api/health`、`GET/POST /api/sessions`、`GET /api/sessions/{id}/messages`（返回 `event_seq` 水位线供无重复重连）、`GET /api/sessions/{id}/events`（支持 `Last-Event-ID` / `after_seq` 续传）、`POST /api/chat/stream`、`POST /api/chat/abort`、`GET /api/approvals`、`POST /api/approvals/{approval_id}`、`PATCH /api/config`。
  - 支持可选鉴权（`--auth-token` / `AGENT_LAB_WEB_TOKEN`，校验 `Authorization: Bearer` 或 `X-API-Token`）与 SPA 路径穿越防护。
- **`core.main`**（`uv run python -m core.main`）：连接真实 OpenAI 兼容模型的最小交互演示脚本。
- **`eval`**（`uv run python -m eval run ...` / `report ...`）：τ-bench Retail 长程上下文消融评测工具，详见 [eval/README.md](../eval/README.md)。
