# LLM 实现导读

从 [src/llm](../src/llm/) 的客户端门面出发，按调用顺序查找配置、消息、事件、供应商适配和凭据解析的实现。配置默认值和供应商差异见 [模块与接口参考](module-reference.md)，交错工具片段的运行示例见 [流式聚合教程](study-notes.md#stream-accumulator)。

## 模块分层与协作总览

```mermaid
flowchart TD
    User["调用方 (core.agent.Agent / 应用层)"]
    LLM["LLM (client.py)"]
    Config["Config (config.py)"]
    CredMgr["CredentialManager (credentials.py)"]
    AuthMgr["AuthManager (auth/manager.py)"]
    Registry["PROVIDER_REGISTRY (providers/registry.py)"]
    Provider["Provider ABC (provider.py)"]
    OpenAI["OpenAIProvider (providers/openai.py)"]
    DeepSeek["DeepSeekProvider (providers/deepseek.py)"]
    StreamChunk["_stream_chunk (providers/openai.py)"]
    StreamAcc["StreamAccumulator (stream.py)"]
    Models["Message / ToolCall / Response / StreamChunk (models.py)"]
    Events["StreamEvent 家族 (events.py)"]
    AGResolver["AntigravityAuthResolver (auth/antigravity.py)"]

    User --> LLM
    User --> Config
    LLM --> Config
    LLM --> Registry
    LLM --> CredMgr
    Registry --> OpenAI
    Registry --> DeepSeek
    OpenAI -- 继承 --> Provider
    DeepSeek -- 继承 --> OpenAI
    OpenAI --> CredMgr
    OpenAI --> StreamChunk
    StreamChunk --> StreamAcc
    Provider --> StreamAcc
    StreamAcc --> Events
    StreamAcc --> Models
    OpenAI --> Models
    CredMgr --> AuthMgr
    AGResolver --> AuthMgr
```

---

## 一、门面、配置与运行时凭据层 (`src/llm/`)

### `LLM` — [client.py](../src/llm/client.py)
* **定位**：统一 LLM 客户端门面（Facade）。
* **对外封装的功能**：
  * 接收强类型 `Config` 与可选 `CredentialManager`，按 `config.provider` 多态路由到对应 `Provider`。
  * 提供 5 种调用模式：同步 `chat()`、同步流式 `stream()`、异步 `achat()`、异步流式 `achat_stream()`、异步高阶事件流 `astream_events()`。
  * 提供 `model` 属性（读取默认模型名）以及同步/异步资源释放与上下文管理器（`close()` / `aclose()` / `with` / `async with`）。
* **内部实现细节**：
  * `__init__` 强校验 `isinstance(config, Config)`、检查 `config.provider` 是否存在于 `PROVIDER_REGISTRY`。若未注入 `credentials`，强制要求 `config.api_key` 非空（防止门面层隐式回落环境变量）。
  * 根据是否注入 `credentials` 实例化 `provider_cls(config, ...)` 并保存在 `self._provider`。
  * 各个对话方法将 `model=model or self.model` 透传给 `self._provider`。
  * `achat_stream()` 与 `astream_events()` 通过 `try ... finally: await inner.aclose()` 包装底层异步生成器，确保提前跳出循环时能正确关闭底层流。

### `Config` — [config.py](../src/llm/config.py)
* **定位**：不可变客户端配置模型（Pydantic `BaseModel`）。
* **对外封装的功能**：
  * 集中声明并校验 `provider`（默认 `"openai"`）、`model`、`api_key`（`SecretStr` 防止日志明文泄露）、`temperature`（`[0.0, 2.0]`）、`max_tokens`（`>= 1`）、`timeout`（默认 `30`，`>= 1`）、`max_retries`（默认 `3`，`>= 0`）、`base_url`。
* **内部实现细节**：
  * 使用 `ConfigDict(frozen=True, extra="forbid")`，保证实例创建后不可变且拒绝未定义的额外字段。

### `CredentialError` — [errors.py](../src/llm/errors.py)
* **定位**：LLM 层共享凭据异常（继承自 `ValueError`）。
* **对外封装的功能**：统一表示凭据缺失、格式非法或与目标端点 `base_url` 不匹配。
* **内部实现细节**：独立放在 `errors.py` 中，用于打破 `credentials.py` 与 `auth/` 子包之间的循环依赖。

### `CredentialManager` — [credentials.py](../src/llm/credentials.py)
* **定位**：按供应商统一解析 API 密钥的运行时管理器。
* **对外封装的功能**：
  * 运行时密钥增删清：`set()`、`remove()`、`clear()`（不会修改系统环境变量）。
  * 密钥解析：`resolve()`（可返回 `None`）、`require()`（缺失时抛不含密钥值的 `CredentialError`）、异步版 `arequire()`。
  * 属性 `has_persistent_store`：指示是否挂载了持久化 `AuthManager`。
* **内部实现细节**：
  * 默认维护 `{"openai": "OPENAI_API_KEY", "deepseek": "DEEPSEEK_API_KEY"}` 环境变量映射，支持构造时通过 `env_vars` 覆盖/扩展，并可注入 `auth_manager` 与 `profiles`（按供应商指定 profile 名）。
  * 使用 `threading.RLock` 保护内存字典 `self._keys` 的并发读写；通过 `_provider_name()` 统一小写去空白，通过 `_secret()` 统一转为非空 `SecretStr`。
  * **解析优先级（`resolve`）**：`显式传入 api_key` → `运行时内存 self._keys` → `持久化 AuthManager.resolve_token(name, profile, base_url=base_url)`（若显式绑定了 `profile` 但未找到则直接抛 `CredentialError`） → `环境变量 os.environ`。
  * `arequire()` 通过 `asyncio.to_thread(self.require, ...)` 将可能涉及磁盘读、命令执行或 OAuth 刷新的阻塞逻辑卸载到线程池。

---

## 二、统一数据模型与高阶事件层 (`src/llm/models.py`, `src/llm/events.py`)

### `TextContent` 与 `ImageContent` — [models.py](../src/llm/models.py)
* **定位**：多模态消息内容分片的类型定义（`TypedDict`）。
* **对外封装的功能**：
  * `TextContent`：`{"type": "text", "text": str}`。
  * `ImageContent`：`{"type": "image", "mime_type": "image/png"|"image/jpeg"|"image/gif"|"image/webp", ...}`，可选字段包括 `data`、`asset_path`、`sha256`、`width`、`height`、`size_bytes`。
* **内部实现细节**：
  * 配合 `ImageBlock`（带 `BeforeValidator(normalize_image)` 将 `image/jpg` 归一化为 `image/jpeg` 并清理空串，`AfterValidator(validate_image)` 强制 `data` 或 `asset_path` 至少提供一个）和 `ContentBlock`（按 `Field(discriminator="type")` 区分）组成联合类型 `MessageContent = str | list[ContentBlock]`。

### `Message` — [models.py](../src/llm/models.py)
* **定位**：跨供应商统一的对话消息模型（Pydantic `BaseModel`）。
* **对外封装的功能**：
  * 字段：`role`（`system` / `developer` / `user` / `assistant` / `tool`）、`content`（纯字符串或多模态 `ContentBlock` 列表）、`metadata`（承载 `tool_calls`、`tool_call_id`、`usage`、`reasoning_content`、`refusal`、`stop_reason` 等扩展信息）。
  * 属性 `text_content`：提取纯文本视图。
* **内部实现细节**：
  * 若 `content` 为 `str` 直接返回；若为分片列表则拼接所有 `part["type"] == "text"` 的文本。

### `ToolCall` — [models.py](../src/llm/models.py)
* **定位**：统一工具调用实体（Pydantic `BaseModel`），负责内部字典格式与 OpenAI 线协议格式双向转换。
* **对外封装的功能**：
  * 字段：`id`、`name`、`args`（解析后的 `dict`）、`error`（参数解析失败时的错误信息）、`raw_arguments`（失败时保留的原始参数串）。
  * 方法：`to_wire_dict()`（严格序列化为可执行的外部协议格式）、`to_history_wire_dict()`（用于历史回放，允许把解析失败的调用以 `raw_arguments` 原样回放）。
* **内部实现细节**：
  * `_nonempty_identifier` 校验 `id`、`name` 非空；`_valid_json_args` 调用 `_validate_json_value()` 递归检查 JSON 合法性（禁止 `NaN`/`Inf`、禁止循环引用、禁止非字符串 key 及非 JSON 原生类型）。
  * `_normalize_wire_dict`（`model_validator(mode="before")`）：自动识别外部格式 `{"id": ..., "function": {"name": ..., "arguments": ...}}`（兼容 dict 或带属性的对象），调用 `_parse_arguments()` 解析 JSON 字符串为 dict；若参数为空、格式损坏或非 JSON 对象，不抛异常而是记录到 `error` 与 `raw_arguments` 中，以便上层优雅地把错误反馈给模型。
  * `to_wire_dict()` 在序列化前再次调用 `_validate_json_value(self.args)` 防止外部就地修改可变字典，并使用 `json.dumps(..., ensure_ascii=False, allow_nan=False)`。

### `TurnOutcome` — [models.py](../src/llm/models.py)
* **定位**：供应商中立的单轮终止原因枚举（`str, Enum`）。
* **对外封装的功能**：
  * 枚举值：`COMPLETED`、`REFUSAL`、`TOOL_CALLS`、`LENGTH`、`CONTENT_FILTER`、`ABORTED`、`PROVIDER_ERROR`、`UNKNOWN`。
* **内部实现细节**：
  * 由模块函数 `normalize_finish_reason(reason, has_tool_calls, *, has_refusal)` 将各厂商私有 `finish_reason`（如 `stop`/`end_turn`/`tool_use`/`max_output_tokens`/`safety` 等，兼容带命名空间前缀如 `FinishReason.STOP`）统一映射为 `TurnOutcome`。

### `Response` — [models.py](../src/llm/models.py)
* **定位**：单次模型请求的完整响应实体（Pydantic `BaseModel`，`extra="forbid"`）。
* **对外封装的功能**：
  * 字段：`content`、`model`、`tool_calls`、`reasoning_content`、`refusal`、`usage`、`finish_reason`。
  * 属性 `outcome`：返回归一化后的 `TurnOutcome`。
  * 方法 `to_message(role="assistant", stop_reason=None)`：一键将完整响应转为标准 `Message`（自动写入 `metadata` 含 `model`、`finish_reason`、`tool_calls`、`usage`、`reasoning_content`、`refusal`、`stop_reason`）。
* **内部实现细节**：
  * `_normalize_null_content` 在校验前将 `content=None` 规整为空字符串 `""`（工具调用场景下常见）。

### `StreamChunk` 与 `ToolCallDelta` — [models.py](../src/llm/models.py#L350)
* **定位**：底层流式增量块（Pydantic `BaseModel`）。
* **对外封装的功能**：
  * 字段包括 `content`、`model`、`finish_reason`、`tool_call_deltas`、`usage` 和 `metadata`（推理、拒答增量）。`tool_calls` 和 `response` 兼容提供完整结果的自定义流。
  * `ToolCallDelta` 记录非负索引和可选的 ID、名称、参数片段。单块 `outcome` 优先读取显式响应，否则只考虑当前帧的信息。整轮终态要看聚合后的消息。

### `StreamEvent` 及其 8 个子类 — [events.py](../src/llm/events.py)
全部为 `@dataclass(frozen=True)`，构成供应商中立的高阶流式生命周期事件体系：

| 类名 | 字段 | 语义与封装功能 |
| :--- | :--- | :--- |
| **`StreamEvent`** | （无） | 所有高阶流式事件的不可变基类。 |
| **`StreamStartEvent`** | `partial: Message` | 首个 Token 到达（或流开始/异常兜底）时发射，携带初始消息快照。 |
| **`TextDeltaEvent`** | `delta: str`, `partial: Message` | 正文文本增量 + 实时累积快照。 |
| **`ThinkingDeltaEvent`** | `delta: str`, `partial: Message` | 思维链推理内容增量 + 实时累积快照。 |
| **`RefusalDeltaEvent`** | `delta: str`, `partial: Message` | 模型拒答说明增量 + 实时累积快照。 |
| **`ToolCallDeltaEvent`** | `index: int`, `delta: str`, `partial: Message`, 可选 `id` 和 `name` | 工具调用增量，参数片段可能为空。 |
| **`ToolCallDoneEvent`** | `index: int`, `tool_call: ToolCall`, `partial: Message` | 单个无错误的工具调用组装完毕事件。 |
| **`StreamDoneEvent`** | `message: Message`, `usage: dict[str, int] \| None` | 流式正常结束，交付完整的 `Message` 与 `usage`。 |
| **`StreamErrorEvent`** | `error: Message`, `stop_reason: str`, `exc: Exception \| None` | 流式异常或中途取消时的安全终态事件（`stop_reason` 为 `"error"` 或 `"cancelled"`）。 |

---

## 三、流式状态累加与 Provider 抽象层 (`src/llm/stream.py`, `src/llm/provider.py`)

### `_StreamCancelled` — [stream.py](../src/llm/stream.py#L37)
* **定位**：`stream.py` 内部控制流异常（继承自 `Exception`）。
* **内部实现细节**：用于在 `StreamAccumulator.stream()` 检测到协作式取消信号时立即中断拉流循环，并统一进入 `fail(cancelled=True)` 构造取消终态事件。

### `StreamAccumulator` — [stream.py](../src/llm/stream.py#L63) · [分片组装示例](study-notes.md#stream-accumulator)
* **定位**：模型层流式累加器与高阶事件转换器。
* **对外封装的功能**：
  * `feed(chunk)`：消费单个 `StreamChunk` 或 `Response`，累积正文、推理内容、拒答说明、工具调用、`usage`、`finish_reason`，产出增量事件列表。
  * `finish_response()` 在源流正常结束后解析工具参数，返回完整 `Response`。`finish(stop_reason=None)` 将其转换为 `StreamDoneEvent`。
  * `fail(exc=None, cancelled=False)` 生成带有已累积内容和错误信息的 `StreamErrorEvent`，不会把未组装的参数片段写入工具调用列表。
  * `stream(source, signal=None)`：全生命周期异步生成器，将底层 `AsyncIterator[StreamChunk]` 转换为 `AsyncIterator[StreamEvent]`，内置取消信号轮询与异常包装。
* **内部实现细节**：
  * [`_ToolCallBuffer`](../src/llm/stream.py#L41) 按索引分别缓存标识、名称和参数。每个片段触发一次 `ToolCallDeltaEvent`，仅在组装时拼接参数字符串。
  * `_snapshot()` 实时构造当前累积状态的 `Message` 快照（浅拷贝 `metadata`，挂载 `tool_calls` 序列化列表）。
  * `_tool_call_events()` 仅对 `call.error is None` 的有效工具调用生成深拷贝的 `ToolCallDoneEvent`；在 `stream()` 模式下延迟到流结束且 `stop_reason == "tool_calls"` 时统一发射，避免截断或中途取消时误发工具完成事件。
  * 取消机制：`next_chunk()` 在传入 `signal`（兼容 `signal.is_cancelled()` 方法或 `signal.cancelled` 属性）时，通过 `asyncio.wait({pending}, timeout=0.1)` 每 100ms 轮询一次取消标志，避免在等待远端首字或慢 Token 时卡死无法取消；退出时在 `finally` 中取消挂起的读取任务，并尝试关闭支持 `aclose()` 的源流。外部任务取消触发的 `asyncio.CancelledError` 可以向外传播。
  * 源流为空，或在首块前发生普通异常、协作式取消时，也会先发射一次 `StreamStartEvent` 再发射 `StreamDoneEvent` 或 `StreamErrorEvent`。

### `Provider` — [provider.py](../src/llm/provider.py)
* **定位**：所有模型供应商适配器的抽象基类（`ABC`）。
* **对外封装的功能**：
  * 规定抽象构造契约 `__init__(config: Config)` 与 4 个核心抽象方法：`chat()`、`stream()`、`achat()`、`achat_stream()`。
  * 提供默认实现的高阶事件流 `astream_events()`。
  * 提供默认的空实现资源释放方法 `close()`、`aclose()` 以及同步/异步上下文管理器协议。
* **内部实现细节**：
  * `astream_events()` 默认创建 `StreamAccumulator(model=model)` 包装 `self.achat_stream(...)`，并用 `try ... finally: await events.aclose()` 确保清理。

---

## 四、具体供应商适配器层 (`src/llm/providers/`)

> 支撑组件：
> * `PROVIDER_REGISTRY`（[registry.py](../src/llm/providers/registry.py)）：供应商名称到 `Provider` 子类的路由表（当前注册 `"openai"` 与 `"deepseek"`）。
> * `message_to_wire()`（[_chat_completions.py](../src/llm/providers/_chat_completions.py)）：共享消息序列化函数，处理多模态图片角色白名单校验、本地 `asset_path` 延迟读盘转 Base64 Data URL、`assistant` 的 `refusal`/`tool_calls` 透传以及 `tool` 消息必填 `tool_call_id` 校验。

### `_stream_chunk()` — [providers/openai.py](../src/llm/providers/openai.py)
* OpenAI 和 DeepSeek 共用该函数，逐帧转换 SDK 数据。它校验单候选、拒绝旧版 `function_call`，并通过 `_usage()` 统一缓存用量字段。
* 推理和拒答片段写入 `metadata`，工具片段写入 `tool_call_deltas`。结束标记和用量可在不同帧到达。
* [StreamAccumulator](../src/llm/stream.py) 按工具索引保存片段。非工具终态下，组装时会跳过缺少 ID 或名称的片段。若读取时断线，`fail()` 不会把待组装片段拼成调用。

### `OpenAIProvider` — [providers/openai.py](../src/llm/providers/openai.py)
* **定位**：基于官方 `openai` SDK（`OpenAI` / `AsyncOpenAI`）的单 choice Chat Completions 适配器（继承 `Provider`）。
* **对外封装的功能**：
  * 构造支持可选注入外部同步 `client`、异步 `async_client` 以及 `credentials: CredentialManager`；未注入客户端时按需延迟创建。
  * 实现 `chat()`、`achat()`、`stream()`、`achat_stream()`、`close()`、`aclose()`。
* **内部实现细节**：
  * **类级扩展点**：`_message_to_wire`、`_credential_provider = "openai"`、`_require_api_key = False`、`_inherit_openai_headers = True`，供子类（如 `DeepSeekProvider`）低成本覆写行为。
  * **请求参数构造（`_params` / `_aparams`）**：
    * 强制 `n == 1`，禁止调用方在 `kwargs` 中覆盖 `stream` / `messages` 或传入旧版 `functions` / `function_call`（包括 `extra_body` 内）。
    * 自动将 `config.max_tokens` 映射为 `max_completion_tokens`（若调用方未显式指定）。
    * 流式请求默认开启 `stream_options={"include_usage": True}`。
    * 异步路径 `_aparams()` 会检测 `_has_disk_image_assets(messages)`，若存在需要从磁盘读取的图片资产，自动卸载到 `asyncio.to_thread` 避免阻塞事件循环。
  * **凭据与客户端构造（`_client_kwargs` / `_new_client`）**：
    * 若挂载了持久化 `AuthManager` 且未显式传 `config.api_key`，会锁定 `endpoint`（`base_url` 或 `OPENAI_BASE_URL` 或默认官方地址），并向 SDK 传入**动态回调** `resolve_sync_key` / `resolve_async_key`，实现每次请求前动态解析和刷新 OAuth Token，且校验端点匹配。
    * 若 `_inherit_openai_headers` 为 `False`（非 OpenAI 兼容厂商），创建 SDK 客户端后主动清空 `_custom_headers`、`organization`、`project`，防止污染第三方请求。
  * 流式方法在 `finally` 中关闭底层 `stream`，仅忽略关闭时的普通异常。迭代中的请求错误由上层处理。

### `DeepSeekProvider` — [providers/deepseek.py](../src/llm/providers/deepseek.py)
* **定位**：DeepSeek Chat Completions 适配器（继承 `OpenAIProvider`）。
* **对外封装的功能**：
  * 复用 `OpenAIProvider` 的全套同步/异步对话、流式、连接池与凭据管理能力，默认端点指向 `https://api.deepseek.com`（支持 `config.base_url` 覆盖）。
  * 凭据按 `Config.api_key` → 运行时凭据 → 本地库 → `DEEPSEEK_API_KEY` 解析，且强制要求密钥存在。
* **内部实现细节**：
  * 覆写类属性：`_message_to_wire = staticmethod(_deepseek_message_to_wire)`、`_credential_provider = "deepseek"`、`_require_api_key = True`、`_inherit_openai_headers = False`。
  * **消息协议差异（`_deepseek_message_to_wire`）**：
    * 允许 `user` 和 `tool` 两种角色携带图片。
    * 将 `developer` 角色降级为 `system`；将 `system`/`developer`/`assistant` 的 `content` 规整为纯文本。
    * 将 `assistant` 的 `refusal` 合并回纯文本 `content`。
    * 透传 `metadata["reasoning_content"]`（支持 DeepSeek 思考模式多轮对话）。
  * **请求参数差异（`_params`）**：
    * 显式拒绝不支持的 DeepSeek 服务端工具（`deepseek_web_search`、`deepseek_read_url`）。
    * 禁止同时传入 `max_tokens` 与 `max_completion_tokens`，并将父类生成的 `max_completion_tokens` 转回 DeepSeek 要求的 `max_tokens`。

---

## 五、持久化凭据库、OAuth 与 Antigravity 子包 (`src/llm/auth/`)

> 支撑函数：
> * `atomic_write_text()`（[_storage.py](../src/llm/auth/_storage.py)）：通过同目录临时文件 + `fsync` + 非 Windows `0o600` 权限 + `os.replace`（含 Windows 文件占用重试退避）实现原子落盘。
> * `resolve_api_key()`（[_key_sources.py](../src/llm/auth/_key_sources.py)）：支持字面量、`$ENV`/`${ENV}` 环境变量引用，以及显式开启 `allow_command=True` 时的 `!command` 子进程输出解析。
> * `refresh_google_token()`（[oauth.py](../src/llm/auth/oauth.py)）：向 `https://oauth2.googleapis.com/token` 发送 `refresh_token` 换取新 `access_token` 并计算毫秒级过期时间。
> * `retrieve_user_quota_summary()`（[quota.py](../src/llm/auth/quota.py)）：调用 Antigravity 配额接口返回 `list[QuotaBucket]`。

### `CredentialType` — [auth/schema.py](../src/llm/auth/schema.py)
* **定位**：持久化凭据类型枚举（`str, Enum`）。
* **封装内容**：`API_KEY = "api_key"`、`OAUTH = "oauth"`。

### `ApiKeyCredential` — [auth/schema.py](../src/llm/auth/schema.py)
* **定位**：可持久化的 API Key 凭据模型（Pydantic `BaseModel`，`extra="forbid"`）。
* **对外封装的功能**：
  * 字段：`type="api_key"`、`key: SecretStr`、`base_url`（可选端点绑定）、`env: dict[str, str]`（`repr=False`）。
  * 方法 `resolve_key(allow_command=False, timeout=10.0)`：将存储的字面量、`$VAR` 或 `!cmd` 解析为实际明文密钥。
* **内部实现细节**：
  * 通过 `@field_serializer("key")` 和 `@field_serializer("env")` 实现默认脱敏序列化（输出 `"**********"`）；仅当 `model_dump(context={"persist_secrets": True})` 时才输出真实密钥供安全落盘。

### `OAuthCredential` — [auth/schema.py](../src/llm/auth/schema.py)
* **定位**：可持久化的 Google OAuth 凭据模型（Pydantic `BaseModel`，`extra="forbid"`）。
* **对外封装的功能**：
  * 字段：`type="oauth"`、`access: SecretStr`、`refresh: SecretStr`、`expires: int`（Unix 毫秒，`<= 0` 表示不跟踪过期）、`project_id`（默认 `"aicode-consumers"`）、`email`、`client_id`、`client_secret: SecretStr | None`、`base_url`。
  * 方法 `is_expired(buffer_ms=300_000)`：判断是否已过期或即将于 5 分钟内过期。
* **内部实现细节**：
  * 与 `ApiKeyCredential` 一致，对 `access`、`refresh`、`client_secret` 使用 `persist_secrets` 上下文控制脱敏/明文序列化。

### `AuthStore` — [auth/schema.py](../src/llm/auth/schema.py)
* **定位**：本地 `auth.json` 凭据库根文档模型（Pydantic `BaseModel`，`extra="forbid"`）。
* **对外封装的功能**：
  * `version: int = 1`
  * `active_profiles: dict[str, str]`（各供应商当前激活的 profile 名）
  * `providers: dict[str, dict[str, Credential]]`（按 `provider -> profile -> ApiKeyCredential | OAuthCredential` 组织的凭据表）
* **内部实现细节**：通过联合类型 `Credential = Annotated[ApiKeyCredential | OAuthCredential, Field(discriminator="type")]` 实现多态反序列化。

### `AuthStoreError` — [auth/manager.py](../src/llm/auth/manager.py)
* **定位**：凭据库读写/格式异常（继承自 `RuntimeError`）。
* **对外封装的功能**：表示凭据文件损坏、版本不支持、旧字段冲突、并发刷新期间账号变更等持久化层错误，且刻意屏蔽 Pydantic 原始校验细节以防泄露密钥。

### `AuthManager` — [auth/manager.py](../src/llm/auth/manager.py)
* **定位**：本地多 Profile 凭据库管理器，负责跨进程并发安全的持久化、端点绑定校验与 OAuth 自动刷新。
* **对外封装的功能**：
  * 读写存储：`load_store()`、`save_store()`。
  * 凭据 CRUD 与 Profile 管理：`set_api_key()`、`set_oauth()`、`get_credential()`、`set_active_profile()`、`list_profiles()`、`remove_credential()`。
  * Token 解析与刷新：`resolve_token()`、`get_valid_token_sync()`、异步版 `get_valid_token()`、显式刷新 `refresh_oauth()`。
* **内部实现细节**：
  * 默认存储路径为 `$AGENT_LAB_HOME/auth.json` 或 `~/.agent-lab/auth.json`，使用 `filelock.FileLock`（`.lock` 文件）保护所有写入与 OAuth 刷新操作。
  * **旧格式兼容**：`load_store()` 兼容顶层直接存放 provider 凭据及旧版 Antigravity 字段（`access_token`/`refresh_token`/`expires_at`/`projectId`），通过 `_normalize_legacy_credential()` 归一化并在冲突或遇到未知字段时拒绝覆写。
  * **端点安全校验（`_check_endpoint`）**：
    * 若凭据绑定了 `base_url`，请求端点归一化后必须严格一致。
    * `OAuthCredential` 强制要求绑定自定义网关 `base_url`，禁止直接发送给 `api.openai.com` 或 `api.deepseek.com` 官方域名（防止 Google OAuth Token 泄露给非预期官方端点）。
  * **双重检查锁（Double-Checked Locking）刷新**：`resolve_token()` 检测到 OAuth 过期后获取文件锁，重新从磁盘读取 profile 再次检查 `is_expired()`（避免多进程重复轮换同一个 refresh token），刷新后原子写回。
  * `remove_credential()` 删除当前激活 profile 时会自动切换为按字母序排列的下一个可用 profile，或清理空记录。

### `AntigravityCredentials` — [auth/antigravity.py](../src/llm/auth/antigravity.py)
* **定位**：Antigravity 运行时凭据数据类（`@dataclass`）。
* **对外封装的功能**：
  * 封装 `access_token`、`refresh_token`、`expires_at`、`project_id`、`email`、`auth_file_path`、`client_id`、`client_secret`、`profile`、`provider`。
* **内部实现细节**：对敏感字段 `access_token`、`refresh_token`、`client_secret` 标记 `repr=False`，防止打印对象时泄露敏感信息。

### `AntigravityAuthResolver` — [auth/antigravity.py](../src/llm/auth/antigravity.py)
* **定位**：Antigravity 专用凭据发现与 OAuth 刷新解析器。
* **对外封装的功能**：
  * `resolve_credentials()`：按优先级自动发现凭据。
  * `is_expired(credentials)`：检查是否过期（含 5 分钟缓冲）。
  * `refresh(credentials)`：刷新 OAuth Token 并安全回写对应凭据源。
  * `get_valid_credentials()`：一站式获取有效（必要时自动刷新）的 `AntigravityCredentials`。
* **内部实现细节**：
  * **多来源发现顺序**：
    1. 环境变量：`ANTIGRAVITY_ACCESS_TOKEN` / `ANTIGRAVITY_API_KEY`（配 `ANTIGRAVITY_PROJECT_ID`）。
    2. 本项目 `AuthManager` 凭据库（依次查 `"antigravity"` 和 `"google-antigravity"` 的激活 profile，兼容 OAuth 与 API Key）。
    3. Pi 兼容外部文件：依次检查 `~/.pi/agent/auth.json`、`<workspace>/.my-pi-agent/auth.json`、`~/.my-pi-agent/credentials.json`。
  * **并发安全刷新**：
    * 若凭据来自本项目 `AuthManager`，直接委派给 `auth_manager.refresh_oauth()`（携带 `expected_access` 乐观校验）。
    * 若来自外部 Pi 兼容文件，对外部文件加 `FileLock`，重新读盘校验账号身份（`email`/`project_id`/`client_id`）是否变更，若其他进程已刷新且未过期则直接复用，否则调用 `refresh_google_token()` 并保持原文件键名风格（`access`/`access_token` 等）原子写回。

### `QuotaBucket` — [auth/quota.py](../src/llm/auth/quota.py)
* **定位**：Antigravity 配额桶数据类（`@dataclass`）。
* **对外封装的功能**：
  * 字段：`bucket_id`、`display_name`、`remaining_fraction`（0~1 剩余比例）、`reset_time`。
  * 属性 `remaining_percent`：将 `remaining_fraction` 钳制在 `[0.0, 1.0]` 后四舍五入为 `0~100` 的整数百分比。
