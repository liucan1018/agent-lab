# `src/llm` 类与实现全景梳理

本文梳理了 `C:\code\agent-lab\src\llm` 目录下的全部 **35 个类**（含数据模型、事件类、枚举、异常、内部状态机与核心服务类），按模块分层说明每个类**对外封装了哪些功能**以及**内部是如何实现的**。

---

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
    StreamState["_StreamState (providers/openai.py)"]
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
    OpenAI --> StreamState
    Provider --> StreamAcc
    StreamAcc --> Events
    StreamAcc --> Models
    OpenAI --> Models
    CredMgr --> AuthMgr
    AGResolver --> AuthMgr
```

---

## 一、门面、配置与运行时凭据层 (`src/llm/`)

### 1. `LLM` — [client.py](file:///C:/code/agent-lab/src/llm/client.py#L18-L148)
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

### 2. `Config` — [config.py](file:///C:/code/agent-lab/src/llm/config.py#L6-L16)
* **定位**：不可变客户端配置模型（Pydantic `BaseModel`）。
* **对外封装的功能**：
  * 集中声明并校验 `provider`（默认 `"openai"`）、`model`、`api_key`（`SecretStr` 防止日志明文泄露）、`temperature`（`[0.0, 2.0]`）、`max_tokens`（`>= 1`）、`timeout`（默认 `30`，`>= 1`）、`max_retries`（默认 `3`，`>= 0`）、`base_url`。
* **内部实现细节**：
  * 使用 `ConfigDict(frozen=True, extra="forbid")`，保证实例创建后不可变且拒绝未定义的额外字段。

### 3. `CredentialError` — [errors.py](file:///C:/code/agent-lab/src/llm/errors.py#L6-L7)
* **定位**：LLM 层共享凭据异常（继承自 `ValueError`）。
* **对外封装的功能**：统一表示凭据缺失、格式非法或与目标端点 `base_url` 不匹配。
* **内部实现细节**：独立放在 `errors.py` 中，用于打破 `credentials.py` 与 `auth/` 子包之间的循环依赖。

### 4. `CredentialManager` — [credentials.py](file:///C:/code/agent-lab/src/llm/credentials.py#L37-L114)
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

### 5. `TextContent` & 6. `ImageContent` — [models.py](file:///C:/code/agent-lab/src/llm/models.py#L51-L65)
* **定位**：多模态消息内容分片的类型定义（`TypedDict`）。
* **对外封装的功能**：
  * `TextContent`：`{"type": "text", "text": str}`。
  * `ImageContent`：`{"type": "image", "mime_type": "image/png"|"image/jpeg"|"image/gif"|"image/webp", ...}`，可选字段包括 `data`、`asset_path`、`sha256`、`width`、`height`、`size_bytes`。
* **内部实现细节**：
  * 配合 `ImageBlock`（带 `BeforeValidator(normalize_image)` 将 `image/jpg` 归一化为 `image/jpeg` 并清理空串，`AfterValidator(validate_image)` 强制 `data` 或 `asset_path` 至少提供一个）和 `ContentBlock`（按 `Field(discriminator="type")` 区分）组成联合类型 `MessageContent = str | list[ContentBlock]`。

### 7. `Message` — [models.py](file:///C:/code/agent-lab/src/llm/models.py#L113-L125)
* **定位**：跨供应商统一的对话消息模型（Pydantic `BaseModel`）。
* **对外封装的功能**：
  * 字段：`role`（`system` / `developer` / `user` / `assistant` / `tool`）、`content`（纯字符串或多模态 `ContentBlock` 列表）、`metadata`（承载 `tool_calls`、`tool_call_id`、`usage`、`reasoning_content`、`refusal`、`stop_reason` 等扩展信息）。
  * 属性 `text_content`：提取纯文本视图。
* **内部实现细节**：
  * 若 `content` 为 `str` 直接返回；若为分片列表则拼接所有 `part["type"] == "text"` 的文本。

### 8. `ToolCall` — [models.py](file:///C:/code/agent-lab/src/llm/models.py#L127-L271)
* **定位**：统一工具调用实体（Pydantic `BaseModel`），负责内部字典格式与 OpenAI 线协议格式双向转换。
* **对外封装的功能**：
  * 字段：`id`、`name`、`args`（解析后的 `dict`）、`error`（参数解析失败时的错误信息）、`raw_arguments`（失败时保留的原始参数串）。
  * 方法：`to_wire_dict()`（严格序列化为可执行的外部协议格式）、`to_history_wire_dict()`（用于历史回放，允许把解析失败的调用以 `raw_arguments` 原样回放）。
* **内部实现细节**：
  * `_nonempty_identifier` 校验 `id`、`name` 非空；`_valid_json_args` 调用 `_validate_json_value()` 递归检查 JSON 合法性（禁止 `NaN`/`Inf`、禁止循环引用、禁止非字符串 key 及非 JSON 原生类型）。
  * `_normalize_wire_dict`（`model_validator(mode="before")`）：自动识别外部格式 `{"id": ..., "function": {"name": ..., "arguments": ...}}`（兼容 dict 或带属性的对象），调用 `_parse_arguments()` 解析 JSON 字符串为 dict；若参数为空、格式损坏或非 JSON 对象，不抛异常而是记录到 `error` 与 `raw_arguments` 中，以便上层优雅地把错误反馈给模型。
  * `to_wire_dict()` 在序列化前再次调用 `_validate_json_value(self.args)` 防止外部就地修改可变字典，并使用 `json.dumps(..., ensure_ascii=False, allow_nan=False)`。

### 9. `TurnOutcome` — [models.py](file:///C:/code/agent-lab/src/llm/models.py#L274-L285)
* **定位**：供应商中立的单轮终止原因枚举（`str, Enum`）。
* **对外封装的功能**：
  * 枚举值：`COMPLETED`、`REFUSAL`、`TOOL_CALLS`、`LENGTH`、`CONTENT_FILTER`、`ABORTED`、`PROVIDER_ERROR`、`UNKNOWN`。
* **内部实现细节**：
  * 由模块函数 `normalize_finish_reason(reason, has_tool_calls, *, has_refusal)` 将各厂商私有 `finish_reason`（如 `stop`/`end_turn`/`tool_use`/`max_output_tokens`/`safety` 等，兼容带命名空间前缀如 `FinishReason.STOP`）统一映射为 `TurnOutcome`。

### 10. `Response` — [models.py](file:///C:/code/agent-lab/src/llm/models.py#L334-L377)
* **定位**：单次模型请求的完整响应实体（Pydantic `BaseModel`，`extra="forbid"`）。
* **对外封装的功能**：
  * 字段：`content`、`model`、`tool_calls`、`reasoning_content`、`refusal`、`usage`、`finish_reason`。
  * 属性 `outcome`：返回归一化后的 `TurnOutcome`。
  * 方法 `to_message(role="assistant", stop_reason=None)`：一键将完整响应转为标准 `Message`（自动写入 `metadata` 含 `model`、`finish_reason`、`tool_calls`、`usage`、`reasoning_content`、`refusal`、`stop_reason`）。
* **内部实现细节**：
  * `_normalize_null_content` 在校验前将 `content=None` 规整为空字符串 `""`（工具调用场景下常见）。

### 11. `StreamChunk` — [models.py](file:///C:/code/agent-lab/src/llm/models.py#L379-L397)
* **定位**：底层流式增量块（Pydantic `BaseModel`）。
* **对外封装的功能**：
  * 字段：`content`（正文增量）、`finish_reason`、`tool_calls`（末块完整工具调用）、`usage`、`metadata`（承载 `reasoning_content`、`refusal` 增量）、`response`（末块携带已拼装好的完整 `Response`）。
  * 属性 `outcome`：优先取 `self.response.outcome`，否则基于 `finish_reason`/`tool_calls`/`metadata["refusal"]` 归一化计算。

### 12–20. `StreamEvent` 及其 8 个子类 — [events.py](file:///C:/code/agent-lab/src/llm/events.py#L25-L93)
全部为 `@dataclass(frozen=True)`，构成供应商中立的高阶流式生命周期事件体系：

| 类名 | 字段 | 语义与封装功能 |
| :--- | :--- | :--- |
| **`StreamEvent`** | （无） | 所有高阶流式事件的不可变基类。 |
| **`StreamStartEvent`** | `partial: Message` | 首个 Token 到达（或流开始/异常兜底）时发射，携带初始消息快照。 |
| **`TextDeltaEvent`** | `delta: str`, `partial: Message` | 正文文本增量 + 实时累积快照。 |
| **`ThinkingDeltaEvent`** | `delta: str`, `partial: Message` | 思维链推理内容增量 + 实时累积快照。 |
| **`RefusalDeltaEvent`** | `delta: str`, `partial: Message` | 模型拒答说明增量 + 实时累积快照。 |
| **`ToolCallDeltaEvent`** | `index: int`, `delta: str`, `partial: Message` | 工具参数增量事件（预留事件类型，供增量工具参数场景使用）。 |
| **`ToolCallDoneEvent`** | `index: int`, `tool_call: ToolCall`, `partial: Message` | 单个无错误的工具调用组装完毕事件。 |
| **`StreamDoneEvent`** | `message: Message`, `usage: dict[str, int] \| None` | 流式正常结束，交付最终完型 `Message` 与 `usage`。 |
| **`StreamErrorEvent`** | `error: Message`, `stop_reason: str`, `exc: Exception \| None` | 流式异常或中途取消时的安全终态事件（`stop_reason` 为 `"error"` 或 `"cancelled"`）。 |

---

## 三、流式状态累加与 Provider 抽象层 (`src/llm/stream.py`, `src/llm/provider.py`)

### 21. `_StreamCancelled` — [stream.py](file:///C:/code/agent-lab/src/llm/stream.py#L27-L28)
* **定位**：`stream.py` 内部控制流异常（继承自 `Exception`）。
* **内部实现细节**：用于在 `StreamAccumulator.stream()` 轮询到外部取消信号时立即中断拉流循环，并统一进入 `fail(cancelled=True)` 构造取消终态事件。

### 22. `StreamAccumulator` — [stream.py](file:///C:/code/agent-lab/src/llm/stream.py#L31-L257)
* **定位**：模型层流式累加器与高阶事件转换器。
* **对外封装的功能**：
  * `feed(chunk)`：消费单个 `StreamChunk` 或 `Response`，累积正文、推理内容、拒答说明、工具调用、`usage`、`finish_reason`，产出增量事件列表。
  * `finish(stop_reason=None)`：交付最终 `StreamDoneEvent`。
  * `fail(exc=None, cancelled=False)`：Never-Throw 兜底，生成携带已累积内容和错误信息的 `StreamErrorEvent`。
  * `stream(source, signal=None)`：全生命周期异步生成器，将底层 `AsyncIterator[StreamChunk]` 转换为 `AsyncIterator[StreamEvent]`，内置取消信号轮询与异常包装。
* **内部实现细节**：
  * `_snapshot()` 实时构造当前累积状态的 `Message` 快照（浅拷贝 `metadata`，挂载 `tool_calls` 序列化列表）。
  * `_tool_call_events()` 仅对 `call.error is None` 的有效工具调用生成深拷贝的 `ToolCallDoneEvent`；在 `stream()` 模式下延迟到流结束且 `stop_reason == "tool_calls"` 时统一发射，避免截断或中途取消时误发工具完成事件。
  * 取消机制：`next_chunk()` 在传入 `signal`（兼容 `signal.is_cancelled()` 方法或 `signal.cancelled` 属性）时，通过 `asyncio.wait({pending}, timeout=0.1)` 每 100ms 轮询一次取消标志，避免在等待远端首字或慢 Token 时卡死无法取消；退出时在 `finally` 中取消挂起的 `pending` Task 并调用 `source.aclose()`。
  * 即使源流为空或首字前就抛错/取消，也会保证先发射一次 `StreamStartEvent` 再发射 `StreamDoneEvent` 或 `StreamErrorEvent`。

### 23. `Provider` — [provider.py](file:///C:/code/agent-lab/src/llm/provider.py#L18-L114)
* **定位**：所有模型供应商适配器的抽象基类（`ABC`）。
* **对外封装的功能**：
  * 规定抽象构造契约 `__init__(config: Config)` 与 4 个核心抽象方法：`chat()`、`stream()`、`achat()`、`achat_stream()`。
  * 提供默认实现的高阶事件流 `astream_events()`。
  * 提供默认的空实现资源释放方法 `close()`、`aclose()` 以及同步/异步上下文管理器协议。
* **内部实现细节**：
  * `astream_events()` 默认创建 `StreamAccumulator()` 包装 `self.achat_stream(...)`，并用 `try ... finally: await events.aclose()` 确保清理。

---

## 四、具体供应商适配器层 (`src/llm/providers/`)

> 支撑组件：
> * `PROVIDER_REGISTRY`（[registry.py](file:///C:/code/agent-lab/src/llm/providers/registry.py#L5-L8)）：供应商名称到 `Provider` 子类的路由表（当前注册 `"openai"` 与 `"deepseek"`）。
> * `message_to_wire()`（[_chat_completions.py](file:///C:/code/agent-lab/src/llm/providers/_chat_completions.py#L12-L79)）：共享消息序列化函数，处理多模态图片角色白名单校验、本地 `asset_path` 延迟读盘转 Base64 Data URL、`assistant` 的 `refusal`/`tool_calls` 透传以及 `tool` 消息必填 `tool_call_id` 校验。

### 24. `_StreamState` — [providers/openai.py](file:///C:/code/agent-lab/src/llm/providers/openai.py#L72-L138)
* **定位**：OpenAI 兼容流式响应的内部增量拼装状态机。
* **对外封装的功能**：
  * `consume(chunk)`：消费单条 SDK chunk，产出增量 `StreamChunk`（若无有效文本或元数据增量则返回 `None`）。
  * `final()`：在流结束后汇总所有增量，产出末块 `StreamChunk`（内含完整 `Response`、`tool_calls`、`usage`、`finish_reason`）。
* **内部实现细节**：
  * 强制单 choice 校验（`len(chunk.choices) == 1` 且 `index in (0, None)`），并调用 `_reject_legacy_function_call()` 拒绝已废弃的 `function_call` 响应。
  * 按 `item.index` 聚合分片到达的 `delta.tool_calls`（拼接 `id`、`function.name` 和 `function.arguments`）。
  * 汇总 `reasoning_content` 与 `refusal` 增量并同时写入每个增量块的 `metadata`。
  * `final()` 阶段：如果流因截断或中断结束（`outcome` 非 `COMPLETED`/`TOOL_CALLS`），自动跳过 `id` 或 `name` 尚未到达的不完整工具调用；通过 `_usage()` 统一提取 `cache_read_tokens`（兼容 OpenAI 的 `prompt_tokens_details.cached_tokens` 与 DeepSeek 的 `prompt_cache_hit_tokens`）。

### 25. `OpenAIProvider` — [providers/openai.py](file:///C:/code/agent-lab/src/llm/providers/openai.py#L141-L302)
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
  * 流式方法在 `finally` 中抑制异常并关闭底层 `stream`。

### 26. `DeepSeekProvider` — [providers/deepseek.py](file:///C:/code/agent-lab/src/llm/providers/deepseek.py#L38-L69)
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
> * `atomic_write_text()`（[_storage.py](file:///C:/code/agent-lab/src/llm/auth/_storage.py#L11-L38)）：通过同目录临时文件 + `fsync` + 非 Windows `0o600` 权限 + `os.replace`（含 Windows 文件占用重试退避）实现原子落盘。
> * `resolve_api_key()`（[_key_sources.py](file:///C:/code/agent-lab/src/llm/auth/_key_sources.py#L10-L34)）：支持字面量、`$ENV`/`${ENV}` 环境变量引用，以及显式开启 `allow_command=True` 时的 `!command` 子进程输出解析。
> * `refresh_google_token()`（[oauth.py](file:///C:/code/agent-lab/src/llm/auth/oauth.py#L16-L50)）：向 `https://oauth2.googleapis.com/token` 发送 `refresh_token` 换取新 `access_token` 并计算毫秒级过期时间。
> * `retrieve_user_quota_summary()`（[quota.py](file:///C:/code/agent-lab/src/llm/auth/quota.py#L24-L36)）：调用 Antigravity 配额接口返回 `list[QuotaBucket]`。

### 27. `CredentialType` — [auth/schema.py](file:///C:/code/agent-lab/src/llm/auth/schema.py#L14-L16)
* **定位**：持久化凭据类型枚举（`str, Enum`）。
* **封装内容**：`API_KEY = "api_key"`、`OAUTH = "oauth"`。

### 28. `ApiKeyCredential` — [auth/schema.py](file:///C:/code/agent-lab/src/llm/auth/schema.py#L19-L37)
* **定位**：可持久化的 API Key 凭据模型（Pydantic `BaseModel`，`extra="forbid"`）。
* **对外封装的功能**：
  * 字段：`type="api_key"`、`key: SecretStr`、`base_url`（可选端点绑定）、`env: dict[str, str]`（`repr=False`）。
  * 方法 `resolve_key(allow_command=False, timeout=10.0)`：将存储的字面量、`$VAR` 或 `!cmd` 解析为实际明文密钥。
* **内部实现细节**：
  * 通过 `@field_serializer("key")` 和 `@field_serializer("env")` 实现默认脱敏序列化（输出 `"**********"`）；仅当 `model_dump(context={"persist_secrets": True})` 时才输出真实密钥供安全落盘。

### 29. `OAuthCredential` — [auth/schema.py](file:///C:/code/agent-lab/src/llm/auth/schema.py#L40-L59)
* **定位**：可持久化的 Google OAuth 凭据模型（Pydantic `BaseModel`，`extra="forbid"`）。
* **对外封装的功能**：
  * 字段：`type="oauth"`、`access: SecretStr`、`refresh: SecretStr`、`expires: int`（Unix 毫秒，`<= 0` 表示不跟踪过期）、`project_id`（默认 `"aicode-consumers"`）、`email`、`client_id`、`client_secret: SecretStr | None`、`base_url`。
  * 方法 `is_expired(buffer_ms=300_000)`：判断是否已过期或即将于 5 分钟内过期。
* **内部实现细节**：
  * 与 `ApiKeyCredential` 一致，对 `access`、`refresh`、`client_secret` 使用 `persist_secrets` 上下文控制脱敏/明文序列化。

### 30. `AuthStore` — [auth/schema.py](file:///C:/code/agent-lab/src/llm/auth/schema.py#L65-L69)
* **定位**：本地 `auth.json` 凭据库根文档模型（Pydantic `BaseModel`，`extra="forbid"`）。
* **对外封装的功能**：
  * `version: int = 1`
  * `active_profiles: dict[str, str]`（各供应商当前激活的 profile 名）
  * `providers: dict[str, dict[str, Credential]]`（按 `provider -> profile -> ApiKeyCredential | OAuthCredential` 组织的凭据表）
* **内部实现细节**：通过联合类型 `Credential = Annotated[ApiKeyCredential | OAuthCredential, Field(discriminator="type")]` 实现多态反序列化。

### 31. `AuthStoreError` — [auth/manager.py](file:///C:/code/agent-lab/src/llm/auth/manager.py#L20-L21)
* **定位**：凭据库读写/格式异常（继承自 `RuntimeError`）。
* **对外封装的功能**：表示凭据文件损坏、版本不支持、旧字段冲突、并发刷新期间账号变更等持久化层错误，且刻意屏蔽 Pydantic 原始校验细节以防泄露密钥。

### 32. `AuthManager` — [auth/manager.py](file:///C:/code/agent-lab/src/llm/auth/manager.py#L83-L268)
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

### 33. `AntigravityCredentials` — [auth/antigravity.py](file:///C:/code/agent-lab/src/llm/auth/antigravity.py#L21-L32)
* **定位**：Antigravity 运行时凭据数据类（`@dataclass`）。
* **对外封装的功能**：
  * 封装 `access_token`、`refresh_token`、`expires_at`、`project_id`、`email`、`auth_file_path`、`client_id`、`client_secret`、`profile`、`provider`。
* **内部实现细节**：对敏感字段 `access_token`、`refresh_token`、`client_secret` 标记 `repr=False`，防止打印对象时泄露敏感信息。

### 34. `AntigravityAuthResolver` — [auth/antigravity.py](file:///C:/code/agent-lab/src/llm/auth/antigravity.py#L75-L176)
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

### 35. `QuotaBucket` — [auth/quota.py](file:///C:/code/agent-lab/src/llm/auth/quota.py#L12-L21)
* **定位**：Antigravity 配额桶数据类（`@dataclass`）。
* **对外封装的功能**：
  * 字段：`bucket_id`、`display_name`、`remaining_fraction`（0~1 剩余比例）、`reset_time`。
  * 属性 `remaining_percent`：将 `remaining_fraction` 钳制在 `[0.0, 1.0]` 后四舍五入为 `0~100` 的整数百分比。
