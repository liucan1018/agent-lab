# 模块与接口参考

[快速开始](../README.md) · [架构与数据流](architecture.md) · [开发与测试](development.md)

本文按调用层次组织。读取模型响应时查 [LLM 事件](#stream-events)，处理一次运行的结果时查 [Agent 终态](#agent-end)，接入工作台时查 [Web API](#web-api)。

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

`LLM(config: Config, *, credentials: CredentialManager | None = None)`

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
  - `to_wire_dict()`（有错误时抛 `ValueError`）与 `to_history_wire_dict()`（历史回放允许保留字符串 `raw_arguments`）。详见[工具调用校验与序列化流程图](mermaid-diagram.svg)。
- **`Response`**（`extra="forbid"`）：
  - 字段：`content: str`（`None` 自动归一化为 `""`）、`model: str`、`tool_calls: list[ToolCall] | None`、`reasoning_content: str | None`、`refusal: str | None`、`usage: dict[str, int] | None`、`finish_reason: str | None`。
  - `@property outcome -> TurnOutcome`；`to_message(role="assistant", stop_reason=None) -> Message`。
- **`ToolCallDelta`** 包含非负整数 `index` 和可选字符串 `id`、`name`、`arguments`。同一索引的参数按到达顺序拼接。
- **`StreamChunk`** 包含正文 `content`、模型名 `model`、工具片段 `tool_call_deltas`、`finish_reason`、`usage` 和 `metadata`。保留 `tool_calls`、`response` 以兼容提供完整调用或响应的自定义流。

### 1.4 终态归一化（`TurnOutcome` 与 `stop_reason`）

`llm.models.TurnOutcome` 枚举将各厂商 `finish_reason` 归一化为统一语义（经 `normalize_finish_reason(reason, has_tool_calls, has_refusal=...)`）：

| `TurnOutcome` 值 | 常见上游来源 | 含义 |
| :--- | :--- | :--- |
| `"completed"` | `stop`（无工具调用与拒答） | 正常生成结束 |
| `"tool_calls"` | `tool_calls` 或 `stop` + 含工具调用 | 模型请求执行工具 |
| `"refusal"` | `refusal`，或正常结束、工具结束时有拒答内容 | 拒答优先于 `completed` 和 `tool_calls`，不会覆盖截断、过滤或缺失的结束标记 |
| `"length"` | `length` / `max_tokens` | 达到输出长度上限被截断 |
| `"content_filter"` | `content_filter` | 触发内容安全过滤 |
| `"aborted"` | `aborted` / 取消 | 请求被中止 |
| `"provider_error"` | `insufficient_system_resource` 等 | 上游服务资源或协议错误 |
| `"unknown"` | 未识别或缺失的 `finish_reason` | 未知终态 |

<a id="stream-events"></a>

### 1.5 流式事件与聚合器（`llm.events`, `llm.stream`）

`StreamEvent` 子类使用冻结的 dataclass，嵌套消息和参数仍需按只读数据处理。

- `StreamStartEvent(partial)`
- `TextDeltaEvent(delta, partial)`、`ThinkingDeltaEvent(delta, partial)`、`RefusalDeltaEvent(delta, partial)`
- `ToolCallDeltaEvent(index, delta, partial, id=None, name=None)` 的 `delta` 是参数片段，只有标识或名称时为空字符串。完整、可解析的调用通过 `ToolCallDoneEvent(index, tool_call, partial)` 提供。该事件表示参数组装完成，执行仍需等待完整助手消息和运行时检查。
- `StreamDoneEvent(message, usage)`
- `StreamErrorEvent(error, stop_reason, exc)`（`stop_reason` 为 `"error"` 或 `"cancelled"`）

[`StreamAccumulator.stream(source, signal=None)`](../src/llm/stream.py) 按 `index` 分别缓存各工具调用的参数片段。同一索引的片段按到达顺序拼接，源流正常结束后按索引升序组装调用。

- 每个工具片段到达时产生 `ToolCallDeltaEvent`。源流正常耗尽且最终 `stop_reason == "tool_calls"` 时，为无 `error` 的调用逐一产生 `ToolCallDoneEvent`。正常读完后整轮只产生一次 `StreamDoneEvent`，包括被截断等非工具终态。
- 普通请求异常和协作式取消转为 `StreamErrorEvent`，并尝试关闭底层异步流。外部任务取消引发的 `asyncio.CancelledError` 仍可向外传播。

OpenAI 和 DeepSeek 的 `stream()` 与 `achat_stream()` 逐帧提供增量，不再追加带 `response` 的末块。请将读取 `chunks[-1].response` 的代码改为使用聚合器。即使已收到 `finish_reason`，也要继续迭代以接收后续用量。单块的 `outcome` 只反映该帧的信息。

```python
from llm.stream import StreamAccumulator

acc = StreamAccumulator(model=llm.model)
for chunk in llm.stream(messages, tools=tools):
    acc.feed(chunk)
response = acc.finish_response()
```

异步调用可用 `async for chunk in llm.achat_stream(...)` 配合相同的聚合器，或直接消费 `llm.astream_events(...)`，从 `StreamDoneEvent.message` 取得完整消息。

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

[Agent](../src/core/agent.py) 只接受关键字参数。下表列出未传入配置时的有效默认值。传入 `AgentConfig` 时，省略的选项沿用配置值，显式传入的值（包括 `None` 和 `False`）覆盖同名字段。

| 参数 | 默认值与作用 |
| --- | --- |
| `llm`、`tools`、`session` | 必填。提供模型客户端、工具列表（可为空）和会话 |
| `config`、`lock_manager` | 均为 `None`。`lock_manager` 直接传给 Agent，默认按 `session.workspace` 共享工作区锁 |
| `system_prompt`、`model` | 均为 `None`。系统提示由应用提供，模型默认沿用客户端配置 |
| `context_budget`、`keep_recent_tokens`、`context_manager_factory` | 前两项默认为 `None`，由 [ContextManager](#context-manager) 决定预算与近期窗口。可传入兼容的工厂替换策略 |
| `steering_mode`、`followup_mode` | 均为 `"one-at-a-time"`，每次取一条。`"all"` 取出对应队列的全部消息 |
| `max_turns`、`retry_policy` | 每次运行最多 32 轮。默认 `AutoRetryPolicy()` 允许单轮额外重试 3 次 |
| `hooks` | 默认 `None`，可传入 `(钩子类型, 回调)` 序列 |
| `ecosystem`、`plugin_dirs`、`skill_dirs`、`subagent_dirs` | 默认按工作区装配，可传入 `AgentEcosystem.empty()` 关闭自动发现 |
| `memory_dir`、`task_store` | 默认探测已有存储。显式传入 `False` 可分别禁用 |
| `extension_dirs` | 默认 `None`。只加载显式指定目录中的 Python 扩展 |

主要方法：
- `async prompt_stream(user_input: MessageContent) -> AsyncIterator[Event]`：主事件流入口（内置 `is_running` 并发防重入守卫）。
- `async run(user_input: MessageContent) -> str | None` 消费完整事件流，等本轮清理结束后再返回或抛错。被钩子阻断后可以立即发起下一轮请求。
- `steer(message)` / `follow_up(message)` / `clear_queue()`：控制轮间插话与宏任务接力队列。
- `abort()`：取消当前运行、清空队列并终止所有后台进程。
- `subscribe(listener) -> Callable[[], None]`：注册只读事件订阅器，返回取消订阅函数。
- `async initialize()` / `async aclose()` / `async invoke_skill(name, instructions="")` / `async compact(instructions=None)` / `reset()`。

`Agent.aclose()` 释放扩展和后台任务。调用方负责关闭传入的 `llm`，可使用 `async with LLM(config) as llm`。主模型轮次对支持 `supports_retry_override` 的客户端设置 `max_retries=0`，由 [AutoRetryPolicy](../src/core/retry.py) 控制重试。

<a id="agent-end"></a>

### 2.2 `AgentEnd.stop_reason` 终态语义

| `stop_reason` | 触发条件 | `Agent.run()` 行为 |
| :--- | :--- | :--- |
| `"end_turn"` | 正常回复、工具返回 `terminate=True` 或无调用的截断续写达 3 次上限，且无需继续处理队列 | 返回 `final_text` |
| `"refusal"` | 模型返回 `TurnOutcome.REFUSAL` | 返回 `final_text` |
| `"content_filter"` | 模型返回 `TurnOutcome.CONTENT_FILTER` | 返回 `final_text` |
| `"cancelled"` | `abort()` / `CancellationToken` 触发或模型返回 `aborted` | 返回 `"(cancelled)"` |
| `"blocked"` | `UserInputHook`、`AgentStartHook` 或 `BeforeModelCallHook` 阻断 | 返回 `final_text or "(blocked)"` |
| `"error"` | 模型流错误、`provider_error`/`unknown`，或其他未处理的终态携带未确认调用。拒答、过滤和取消优先按各自终态处理 | 抛出 `RuntimeError` |
| `"max_turns"` | 已用完 `max_turns` 且循环仍需进入下一轮 | 抛出 `RuntimeError` |

### 2.3 事件系统（`core.events`）

事件继承 `Event`，创建时记录 Unix 时间戳 `timestamp`。`frozen=True` 限制事件字段赋值，订阅者也应将嵌套的消息和参数视为只读。

- **运行与轮次**：`AgentStart`、`AgentEnd`、`TurnStart`、`TurnEnd`
- **消息流**：`MessageStart`、`MessageUpdate`（转发正文、推理与已组装的工具调用，参数片段和拒答增量请从 `llm.astream_events()` 读取）、`MessageEnd`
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
      file_resource=None,
  )
  ```
  - 默认按函数类型注解生成 Pydantic 模型（`extra="forbid"`），普通参数缺少标注或含 `*args`/`**kwargs` 时抛出 `TypeError`。可用 `params_model` 指定模型。仅提供 `raw_schema` 时函数接收通过 JSON Schema 校验的完整字典，两者都提供时还会进行模型校验。
  - 框架保留注入参数（不进入 JSON Schema）：`on_update`、`signal`、`tool_call_id`。
  - `ToolResult(ok, data, error, meta, terminate=False)`：序列化时保留合法 `list[ContentBlock]`，其余文本按默认上限 50 KiB / 2,000 行截断。
- **内置工具**：
  - `todo`（`core/tools/builtin/todo.py`）：操作 `TaskStore`（`create` / `update` / `list` / `get` / `clear` / `write`），配合 `TaskGuardHook` 防遗漏进行中任务。
  - `task`（`core/tools/builtin/subagent.py`）：启动隔离的子代理任务（`prompt`, `agent_type="default"`）。
  - `memory`（`core/memory.py`）：操作持久化记忆文件 `MEMORY.md` / `USER.md`（`add` / `replace` / `remove`）。

#### 批量调度

`ToolRegistry(max_concurrency=8, lock_manager=None)` 默认使用独立锁管理器。`await registry.execute_batch(calls, requires={2: [0, 1]})` 要求第 3 项等待前两项成功，结果按输入顺序返回。`file_resource` 可声明单个文件路径，`is_parallel_safe=True` 表示共享读取。未声明目标时锁覆盖工作区。详见[资源冲突和超时处理](architecture.md#tool-scheduling)。

#### execute_plan

当注册表非空且没有注册同名工具时，Agent 循环会在模型请求中附加 `execute_plan` 的函数定义。它由工具轮次处理，直接调用 `registry.execute_tool("execute_plan")` 不会启动模型计划。模型必须单独调用它，混合批次整批拒绝。普通工具调用保持原有协议。

以下参数示例假设应用已注册返回项目清单的 `manifest` 和接收路径的 `inspect_file`。前者返回 `{"files":["src/main.py"]}`，后者接收解析后的字符串路径。

```json
{
  "tasks": [
    {"id": "files", "tool": "manifest", "args": {}},
    {"id": "check", "tool": "inspect_file", "args": {
      "path": {"$ref": "files.data.files.0"}
    }},
    {"id": "verify", "tool": "manifest", "args": {}, "depends_on": ["check"]}
  ]
}
```

| 字段 | 规则 |
|---|---|
| `tasks` | 1 至 32 个节点，不能嵌套计划 |
| `id` | 计划内唯一，1 至 64 个字符，以英文字母或下划线开头，后续可含字母、数字、下划线和连字符 |
| `tool` | 当前 Agent 已注册的工具名 |
| `args` | 参数对象。可在任意层的字段值或数组元素中使用单独的 `{"$ref":"节点ID.data"}` |
| `depends_on` | 可选，列出必须成功的节点 ID。引用会自动添加成功依赖 |

引用使用点号访问 JSON 对象字段或从零开始的数组下标。引用值按 JSON 类型传入，使用结果钩子改写后的数据。字符串中的占位符不会展开，也不会自动解析字符串内的 JSON。单节点引用展开累计上限为 1 MiB。内置 `read_file` 返回带行号的文本，不能直接当作原始文件字节。

无效图在执行前拒绝。运行时缺失字段、参数校验失败或审批拒绝只会使相应节点失败。汇总以节点 ID 为键，`status` 为 `success`、`failed`、`skipped` 或 `cancelled`，分别附带 `data`、`error` 或 `failed_dependencies`。任何节点未成功都会使外层结果标记为错误。大结果在汇总中可能标记 `truncated`，节点间引用仍使用汇总前的数据。

### 2.6 会话与存储（`core.session`）

- **`SessionStore(root=None, workspace=None)`**：提供 `create()`、`list()`（返回按 `created_at` 倒序的 `SessionMeta`，含 `pinned`/`archived`/`manual_title`/`updated_at`/`compaction_floor`）、`open(id_or_prefix)`、`fork(id_or_prefix, entry_id)`、`delete(id_or_prefix)`。
- **`Session`**：提供 `load()`、`add_message()`、`add_summary_cache()`（记录 `tokens_before`/`tokens_after`/`summarized_count`/`summary_usage`/`duration_ms`）、`get_latest_compaction_cache()`、`get_latest_compaction_info()`、`get_full_history_messages()`、`get_current_path_message_entries()`、`list_branch_leaves()`、`update_organization()`、`rewind(entry_id)`、`fork(entry_id, new_path=None)`、`reset()`、`save()`、`get_state()`。
- **11 种多态 `SessionEntry`**（`core/session/entries.py`，JSON 序列化使用 camelCase 别名）：`SessionInfoEntry`、`SessionHeaderEntry`、`MessageEntry`、`ModelChangeEntry`、`ThinkingLevelChangeEntry`、`CompactionEntry`、`BranchSummaryEntry`、`LabelEntry`、`LeafEntry`、`CustomEntry`、`CustomMessageEntry`。
- **关键默认路径**（`core/paths.py`）：
  - 工作区状态目录：优先 `.agent-lab/`，兼容读取 `.my_agent_core/`。
  - 会话目录：`.agent-lab/sessions/`（同步兼容读取 `.my_agent_core/sessions/`）。
  - 生态默认目录：`.agents/plugins`、`.agents/skills`、`.agents/agents`。

<a id="context-manager"></a>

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

## 3. 编码助手与 Web 服务

### 3.1 CLI 和 Python 入口

[命令行](../src/agent_lab/cli.py) 和 Web 复用 [CodingAssistant](../src/agent_lab/app.py)。`uv run agent-lab "任务"` 执行一次，不传任务进入交互模式。模型环境变量、默认值和审批策略见 [快速开始](../README.md#命令行)。

| 操作 | 命令 |
| --- | --- |
| 查看帮助、工具和技能 | `/help`、`/tools`、`/skills`、`/skill <名称> [附加指令]` |
| 列出最近 20 个会话、切换或新建 | `/sessions`、`/resume <ID 或唯一前缀>`、`/new` |
| 生成摘要或清空当前历史 | `/compact [重点]` 保留原始消息，`/clear` 重置会话 |
| 中止或退出 | 运行中按 `Ctrl+C` 请求中止，交互提示符下用 `/exit` 或 `/quit` 退出 |

`--workspace` 指定工作区，`--resume` 指定启动时恢复的会话。`--extension-dir` 可重复指定可信 Python 扩展目录。工作区工具见 [agent_lab.tools](../src/agent_lab/tools/)，文件和命令审批见 [approval.py](../src/agent_lab/approval.py)。

<a id="web-api"></a>

### 3.2 Web API

[启动与操作](../web/README.md) · [FastAPI 路由](../src/agent_lab/web/server.py) · [请求和响应模型](../src/agent_lab/web/schemas.py) · [前端客户端](../web/src/api/client.ts)

下面的路径均相对 `/api`。启用 `--auth-token` 或 `AGENT_LAB_WEB_TOKEN` 时，通过 `Authorization: Bearer <token>` 或 `X-API-Token` 提交访问令牌。项目内请求通过 `X-Project-Id` 指定工作区，省略时使用启动项目。

**发起只读问答**。配置模型后，向 `POST /api/chat/stream` 发送以下 JSON。前端初始模式为 `ask`，直接调用 API 省略 `mode` 时，服务端默认使用 `agent`，只读项目会降为 `ask`。

```json
{"message": "这个项目有哪些入口？", "mode": "ask", "draft": true}
```

- `draft: true` 创建新会话。继续已有对话时改传 `session_id`。`model_version` 可校验当前模型配置，`context_refs` 用于附加文件选段。
- 使用 `client_request_id` 可在命中已有任务且会话运行态仍在时复用该运行态。订阅中断请按下文续传。未配置模型、模型版本变化或任务冲突时可返回 409，会话目录不可写时返回 403。
- 执行已确认的工作台计划时传 `mode: "agent"`、`plan_id` 和 `plan_version`。涉及文件发生变化时需复核，再通过 `acknowledge_plan_changes` 确认。工作台计划和单轮工具 [execute_plan](#execute_plan) 是两个独立机制。

#### 任务与 SSE 续传

1. 首次请求返回 `text/event-stream`。记录 `session_id`、`task_id` 与已处理的 `seq`。事件包括 `agent_start`、`message_end`、`plan_ready`、`task_progress`、`steer_updated`、`queue_updated`、`usage_updated` 和 `task_updated`。
2. 断线后使用 `GET /sessions/{id}/events?task_id=…&after_seq=…`。同时携带 `Last-Event-ID` 时，服务端取两个有效序号中的较大值。
3. 收到 `resync_required` 时，读取 `GET /sessions/{id}/messages`，按快照更新消息。任务仍在运行时，使用快照的 `active_task_id` 和 `event_seq` 重新订阅。回放窗口与游标规则见 [Web 会话事件流](architecture.md#web-runtime)。

#### 路由索引

| 范围 | 方法和相对路径 |
| --- | --- |
| 服务和工具 | `GET /health`、`GET /tools`、`PATCH /config` |
| [模型](../src/agent_lab/web/models.py) | `GET/POST /models`、`POST /models/{id}/select`、`POST/DELETE /models/{id}/test`、`DELETE /models/{id}`。带 ID 的路由需要 `version` 查询参数 |
| [项目](../src/agent_lab/web/projects.py) | `GET /projects`、`POST /projects/inspect`、`POST /projects/open`（`path`、`expected_id`，重新定位可加 `replace_id`）、`PATCH/DELETE /projects/{id}` |
| 对话 | `POST /chat/stream`、`POST /chat/abort`、`POST /chat/clear`、`POST /chat/compact`。压缩响应包含 `compacted`、`reason` 和 `context` |
| 审批 | `GET /approvals`、`POST /approvals/{approval_id}`（`approved` 和可选 `reason`）。重复处理或审批过期返回 409 |
| [文件](../src/agent_lab/web/workspace_files.py) | `GET /files/tree`、`GET /files/preview` |
| [工作台计划](../src/agent_lab/web/plans.py) | `GET /plans`、`GET /plans/{id}`、`POST /plans/{id}/confirm`、`POST /plans/{id}/cancel` |
| [任务与检查点](../src/agent_lab/web/checkpoints.py) | `GET /tasks`（可选 `include_all=true`）、`GET /tasks/{id}`、`GET /tasks/{id}/diff`、`POST /tasks/{id}/keep`、`POST /tasks/{id}/revert/preflight`、`POST /tasks/{id}/revert`、`GET /checkpoints/storage`、`POST /checkpoints/cleanup` |
| 会话 | `GET/POST /sessions`、`POST /sessions/draft`、`GET /sessions/current/messages`、`GET /sessions/search?q=…&scope=active`（也支持 `archived`、`all`）、`PATCH/DELETE /sessions/{id}` |

以下路径接在 `/api/sessions/{id}` 后面。

| 操作 | 方法和后缀 |
| --- | --- |
| 恢复会话、读取消息、订阅事件 | `POST /resume`、`GET /messages`、`GET /events` |
| [进度、用量与补充要求](../src/agent_lab/web/telemetry.py) | `GET /telemetry`、`POST /steer` |
| 后续任务 | `GET/POST /queue`、`PATCH /queue/reorder`、`DELETE /queue/{queue_id}`、`POST /queue/resume`、`POST /queue/clear` |
| [导出、分支与回退](../src/agent_lab/web/sessions_v04.py) | `POST /export`、`GET /branches`、`POST /fork`、`POST /rewind/preview`、`POST /rewind` |

### 3.3 演示与评测

- `uv run python -m core.main` 使用 `OPENAI_API_KEY` 和 `OPENAI_MODEL`，在三个独立会话中运行预设问题。天气工具返回模拟数据，模型请求会访问实际端点。
- `uv run python -m eval run ...` 和 `uv run python -m eval report ...` 用于 τ-bench Retail 消融实验和报告生成。基准数据与额外依赖见 [评测指南](../eval/README.md)。
