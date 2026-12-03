# Agent Lab 离线学习笔记

> 本文档是一份面向 **Agent Lab** 仓库的自包含、可完全离线阅读与实操的系统学习笔记。无需联网或配置真实 API Key，配合仓库内自带的模拟脚本与测试套件即可完成从架构原理到源码细节的完整掌握。

---

## 0. 离线学习路线与环境准备

### 0.1 推荐阅读顺序（4 阶段）

建议按以下顺序由表及里阅读源码，避免一开始陷入细节：

1. **阶段一：建立端到端体感（约 20 分钟）**
   - 先运行并精读 [trace_tool_flow.py](examples/trace_tool_flow.py)，亲眼看到一次多轮工具调用从 HTTP SSE 帧 → `StreamEvent` → `Agent` 事件流 → JSONL 落盘的全貌。
   - 对照阅读 [architecture.md](architecture.md) 掌握全局分层。
2. **阶段二：吃透 `llm` 适配层（约 40 分钟）**
   - 顺序：`src/llm/config.py` → `src/llm/models.py` → `src/llm/events.py` → `src/llm/stream.py` → `src/llm/providers/_chat_completions.py` → `src/llm/providers/openai.py` & `deepseek.py` → `src/llm/client.py`。
   - 重点关注：**统一消息模型**、**终态归一化（`TurnOutcome`）** 与 **`StreamAccumulator` 的 Never-Throw 契约**。
3. **阶段三：吃透 `core` 运行时核心（约 90 分钟）**
   - 顺序：`src/core/events.py` → `src/core/hooks.py` → `src/core/agent.py` → `src/core/loop.py` → `src/core/retry.py` → `src/core/tools/core.py` & `src/core/registry.py` → `src/core/tool_history.py`。
   - 重点关注：**双层循环（ReAct + Steer + Follow-up）**、**并发/串行工具调度** 与 **三阶段历史拓扑自愈**。
4. **阶段四：进阶工程机制与生态（约 60 分钟）**
   - 顺序：`src/core/context.py` → `src/core/session/session.py` & `entries.py` & `storage.py` → `src/core/ecosystem.py` → `eval/policies.py`。
   - 重点关注：**非破坏性上下文压缩（KV-Cache 友好）**、**JSONL 分支树 + SHA-256 乐观锁** 与 **长程上下文消融策略**。

### 0.2 离线验证命令（无需网络与 API Key）

前提：Python `>= 3.11`，仓库已完成 `uv sync --locked`。

```powershell
# 1. 安装健康检查
uv run --locked --offline agent-lab

# 2. 运行全部单元测试与核心运行时自检套件
uv run --locked --offline pytest -q tests src/core/checks

# 3. 运行本地端到端工具流追踪示例（模拟 SSE + 临时会话）
uv run --locked --offline python -X utf8 docs/examples/trace_tool_flow.py
```

---

## 1. 全局心智模型与分层架构

### 1.1 为什么分成 `llm` / `core` / `eval` 三层？

Agent Lab 的架构核心是**单向依赖、职责隔离**：

```mermaid
flowchart TD
    App["应用层 (core.main / eval / 业务代码)"] --> Agent["core.agent.Agent"]

    subgraph Core["core 运行时层（有状态调度）"]
        Agent --> Hooks["HookRegistry (5 大拦截点)"]
        Agent --> Eco["AgentEcosystem (Plugins/Skills/Subagents/Memory/TaskStore)"]
        Agent --> Loop["core.loop.run_agent_loop (双层循环 + 重试)"]
        Loop --> Queue["MessageQueue (steer / follow_up)"]
        Loop --> Ctx["ContextManager & tool_history (非破坏性压缩与自愈)"]
        Loop --> Reg["ToolRegistry (并发/串行批处理 + 写锁守卫)"]
        Agent --> Sess["core.session.Session (JSONL 分支树 + 乐观锁)"]
        Ctx -.-> Bridge["ContextSessionBridge"]
        Bridge -.-> Sess
    end

    subgraph LLM["llm 适配层（无状态协议转换）"]
        Facade["llm.client.LLM (统一门面)"] --> Registry["PROVIDER_REGISTRY"]
        Registry --> OpenAI["OpenAIProvider"]
        Registry --> DeepSeek["DeepSeekProvider"]
        OpenAI --> Wire["_chat_completions.message_to_wire"]
        DeepSeek --> Wire
        OpenAI --> StreamAcc["StreamAccumulator (Never-Throw 事件流)"]
        DeepSeek --> StreamAcc
        OpenAI --> Creds["CredentialManager & llm.auth"]
        DeepSeek --> Creds
    end

    Loop --> Facade
```

理解各层边界最好的方法是记住它们**不做什么**：
- **`llm` 层**：只管单次模型请求/响应转换、流式事件聚合与凭据管理。**无会话状态，不知道 Agent 循环的存在**。
- **`core` 层**：管理 Agent 生命周期、双层循环、工具调度、上下文视图压缩、会话持久化与扩展生态。**不感知具体上游厂商（OpenAI / DeepSeek）的线协议差异**。
- **`eval` 层**：复用 `Agent.prompt_stream()` 在 τ-bench Retail 环境中对比不同上下文策略（`full` / `rolling` / `epoch`），**不侵入运行时核心逻辑**。

### 1.2 五大核心设计哲学

阅读源码时，会反复看到以下 5 条贯穿全仓的设计原则：
1. **流式层 Never-Throw**：`StreamAccumulator.stream()` 将所有网络异常、解析错误和取消信号统一转为 `StreamErrorEvent`，上层循环无需用复杂的 `try/except` 包裹异步生成器。
2. **终态门控唯一性**：工具执行**仅**由完整助手消息的 `metadata["stop_reason"] == "tool_calls"` 触发，防止截断、拒答或半截流误触发工具副作用。
3. **历史拓扑严格配对**：每一条 `assistant(tool_calls)` 后面必须紧跟同 ID 的 `role="tool"` 结果；即使发生异常、中断或 Hook 阻断，也要合成错误 `tool` 消息维持闭合。
4. **视图与存储分离（非破坏性）**：`ContextManager` 只构造发往模型的请求视图，绝不修改 `Agent.messages` 或 `Session` 中保存的完整分支历史。
5. **只追加与显式安全边界**：会话以只追加 JSONL 树存储，支持无损 `rewind` / `fork`；Python 扩展（`ExtensionManager`）绝不自动扫描默认目录，仅加载显式传入路径。

---

## 2. `llm` 适配层精读

### 2.1 `Config` 与 `LLM` 门面（`src/llm/config.py`, `src/llm/client.py`）

- **`Config`**：不可变（`frozen=True`）且禁止未知字段（`extra="forbid"`）的 Pydantic 模型，确保配置拼写错误在构造阶段即暴露。
  - `api_key` 使用 `SecretStr`，防止日志或异常栈意外打印明文密钥。
  - `temperature` 范围为 `[0.0, 2.0]`，`timeout >= 1`，`max_retries >= 0`。
- **`LLM(config, *, credentials=None)`**：
  - 按 `config.provider` 从 `PROVIDER_REGISTRY` 路由（目前支持 `"openai"` 和 `"deepseek"`）。
  - **门面 vs 直接构造 Provider 的密钥差异**：
    - 通过 `LLM(Config(...))` 构造且未传 `credentials` 时，**强制要求 `config.api_key` 非空**（否则抛 `ValueError`），避免门面调用方隐式吃到意外环境变量。
    - 直接构造 `OpenAIProvider` / `DeepSeekProvider` 时，允许通过环境变量或注入 `CredentialManager` 解析密钥。

### 2.2 统一数据模型（`src/llm/models.py`）

| 模型 | 核心设计要点 |
| :--- | :--- |
| `Message` | `role` 限定为 `system` / `developer` / `user` / `assistant` / `tool`；`content` 为 `str` 或 `list[ContentBlock]`；扩展状态统一放 `metadata`（如 `stop_reason`, `tool_calls`, `usage`, `reasoning_content`, `tool_call_id`）。 |
| `ImageContent` | 自动将 `"image/jpg"` 归一化为 `"image/jpeg"`；要求内联 `data` 或磁盘 `asset_path` 至少存在其一，支持按需水合与内容去重。 |
| `ToolCall` | `args` 严格校验 JSON 可序列化（拒绝 `NaN`/`Inf`、循环引用、非字符串键）。反序列化外部 wire 数据时若 JSON 损坏，**不直接抛异常**，而是写入 `error` 与 `raw_arguments`，交给上层温和报错或历史回放（`to_history_wire_dict()`）。 |
| `Response` | `extra="forbid"`；通过 `outcome` 属性和 `to_message()` 方法将上游响应转换为带标准 `stop_reason` 的 `Message`。 |

### 2.3 终态归一化：`TurnOutcome`

各家模型的 `finish_reason` 命名和组合不完全一致，`normalize_finish_reason(reason, has_tool_calls, has_refusal=...)` 将其统一为 8 种 `TurnOutcome`：

| `TurnOutcome` | 常见上游来源 | 关键优先级说明 |
| :--- | :--- | :--- |
| `refusal` | 含 `refusal` 内容 | **优先级高于 `completed` 和 `tool_calls`**，一旦模型拒答就不应执行工具。 |
| `tool_calls` | `tool_calls`，或 `stop` 且携带工具调用 | 唯一允许触发工具执行的终态。 |
| `completed` | `stop`（无工具调用、无拒答） | 正常文本回复结束。 |
| `length` | `length` / `max_tokens` | 输出截断，触发主循环的截断保护逻辑。 |
| `content_filter` | `content_filter` | 安全过滤中止。 |
| `aborted` | `aborted` / 主动取消 | 用户或系统取消。 |
| `provider_error` | `insufficient_system_resource` 等 | 服务端资源或协议异常。 |
| `unknown` | 缺失或无法识别的值 | 兜底未知终态。 |

### 2.4 `StreamAccumulator` 的 Never-Throw 状态机（`src/llm/stream.py`）

`StreamAccumulator` 负责把底层碎片化的 `StreamChunk` 聚合为高阶不可变 `StreamEvent`（`StreamStartEvent`、`TextDeltaEvent`、`ThinkingDeltaEvent`、`RefusalDeltaEvent`、`ToolCallDoneEvent`、`StreamDoneEvent`、`StreamErrorEvent`）。

源码中有三个非常值得学习的设计细节：
1. **延迟发射 `ToolCallDoneEvent`**：在 `stream()` 消费底层块时传入 `_emit_tool_events=False` 暂缓触发工具完成事件，**直到整个流无错关闭且确认最终 `stop_reason == "tool_calls"` 后**，才为无 `error` 的工具调用逐一发射 `ToolCallDoneEvent`。这样可彻底避免流中途断线或截断时误报工具完成。
2. **协作式取消轮询（`next_chunk()`）**：`CancellationToken` 没有原生绑定到底层 HTTP socket，因此当传入 `signal` 时，`stream()` 用 `asyncio.wait({pending}, timeout=0.1)` 每 0.1 秒检查一次取消状态，既不阻塞响应又能在取消时及时取消挂起的 `anext(source)` 并关闭底层流。
3. **Never-Throw 包装（`fail()`）**：任何异常或取消都会保留已收到的 `content` 和 `tool_calls`，打上 `stop_reason="cancelled"` 或 `"error"` 封装成 `StreamErrorEvent` 产出。

### 2.5 OpenAI 与 DeepSeek 协议差异速查

`DeepSeekProvider` 继承自 `OpenAIProvider`，两者共用 `_chat_completions.message_to_wire` 与 `_usage()`，核心差异集中在以下几点：

| 维度 | `OpenAIProvider` (`openai`) | `DeepSeekProvider` (`deepseek`) |
| :--- | :--- | :--- |
| 默认环境变量 | `OPENAI_API_KEY` | `DEEPSEEK_API_KEY`（不回退 OpenAI 密钥，且清除 OpenAI SDK 的 `organization`/`project`/`_custom_headers`） |
| 默认端点 | `Config.base_url`（或 `https://api.openai.com/v1`） | `Config.base_url or "https://api.deepseek.com"` |
| Token 上限字段 | `Config.max_tokens` → `max_completion_tokens` | 统一转为 `max_tokens`（禁止两者同传） |
| `reasoning_content` | 接收但不回传历史 | 接收且**历史回传时写回请求体**（兼容 DeepSeek R1/思考模式多轮工具调用） |
| 角色与多模态 | 图片仅限 `user`；保留 `developer` 与 `refusal` | 图片支持 `user`/`tool`；`developer` 转 `system`；`refusal` 合并入 `content` |
| 禁用参数 | 拒绝旧版 `functions`/`function_call` | 额外拒绝 `deepseek_web_search` / `deepseek_read_url` |

### 2.6 凭据与认证子系统（`src/llm/credentials.py`, `src/llm/auth/`）

- **`CredentialManager`**（线程安全 `RLock`）的 4 级解析优先级：
  1. 构造时显式传入的 `api_key`
  2. 运行时 `set()` 写入的内存密钥
  3. `AuthManager` 持久化凭据库（`$AGENT_LAB_HOME/auth.json` 或 `~/.agent-lab/auth.json`，支持多 Profile、`$ENV`、`!command` 及 Google OAuth 自动刷新）
  4. 环境变量（`OPENAI_API_KEY` / `DEEPSEEK_API_KEY`）
- **关键安全约束**：Google OAuth 凭据必须绑定自定义网关 `base_url`（通过 `_check_endpoint` 校验），严禁发送到官方 OpenAI/DeepSeek 端点，防止令牌泄露给第三方官方服务。

---

## 3. `core` 运行时主循环与控制流

### 3.1 `Agent` 门面：`prompt_stream()` vs `run()`（`src/core/agent.py`）

- `prompt_stream(user_input)` 是唯一的核心异步事件流入口：
  1. 延迟执行 `initialize()` 加载扩展；
  2. 触发 `UserInputHook`（可改写输入或阻断）；
  3. 从 `Session` 同步当前分支历史并执行 `clean_provider_context()`；
  4. 触发 `AgentStartHook`（可仅针对本次运行临时改写 `system_prompt` 或阻断）；
  5. 驱动 `run_agent_loop()`，边产出不可变 `Event`，边将每条完型的 `assistant` 和 `tool` 消息原子写入 `Session`。
- `await agent.run(user_input)` 是对 `prompt_stream()` 的薄封装：
  - `end_turn` / `refusal` / `content_filter` → 返回 `final_text`
  - `cancelled` → 返回 `"(cancelled)"`
  - `blocked` → 返回 `final_text or "(blocked)"`
  - `error` / `max_turns` → 抛出 `RuntimeError`

### 3.2 双层循环模型（`src/core/loop.py`）

Agent Lab 的主循环设计借鉴了 ReAct 与异步任务队列的结合，采用**内外双层循环**：

```mermaid
flowchart TD
    Start["用户输入 -> pending_messages"] --> Outer{"外层循环 (Follow-up)"}
    Outer --> Inner{"内层循环 (ReAct + Steer)<br/>has_more_tools 或 pending_messages 非空"}
    Inner --> Budget{"iterations < max_turns (默认32)?"}
    Budget -- 否 --> EndMax["AgentEnd(stop_reason='max_turns')"]
    Budget -- 是 --> Prepare["ContextManager.prepare() -> 请求视图<br/>+ BeforeModelCallHook"]
    Prepare --> CallLLM["_assistant_turn()<br/>流式调用 LLM + AutoRetry"]
    CallLLM --> CheckStop{"检查 assistant.metadata.stop_reason"}
    CheckStop -- "tool_calls" --> ExecTools["_execute_tools_turn()<br/>ToolCallHook -> execute_batch -> ToolResultHook"]
    ExecTools --> CheckSteer["检查 MessageQueue.drain_steering()<br/>注入插话到 pending_messages"]
    CheckSteer --> Inner
    CheckStop -- "length (无工具)" --> Cont{"续写次数 < 3?"}
    Cont -- 是 --> InjectCont["注入续写提示 -> pending_messages"] --> Inner
    Cont -- 否 --> InnerEnd["内层循环结束"]
    CheckStop -- "completed / refusal / content_filter / error / cancelled" --> InnerEnd
    InnerEnd --> CheckFollowUp{"未达 max_turns 且<br/>MessageQueue 有 follow_up?"}
    CheckFollowUp -- 是 --> PopFollowUp["按 followup_mode 取出后续任务<br/>(如 BackgroundRunner 通知)"] --> Outer
    CheckFollowUp -- 否 --> Done["AgentEnd(final_text, iterations, stop_reason)"]
```

**区分 `steer()` 与 `follow_up()` 的关键场景**：
- **`steer()`（轮间插话）**：在工具执行完毕、下一轮模型推理开始前注入。适合用户在 Agent 干活中途实时纠偏（例如“先别改那个文件，换个方案”）。
- **`follow_up()`（宏任务接力）**：等当前内层 ReAct 循环彻底自然结束后再拉起新一轮。适合后台任务完成后通过 `BackgroundRunner` 投递 `<task_notification>` 唤醒 Agent 继续处理。

### 3.3 截断保护与异常配对兜底

在 `core/loop.py` 中，对非正常终态做了极其严谨的防御：
1. **异常/中断时残留 `tool_calls`**：如果模型以 `cancelled`、`refusal`、`content_filter` 或 `error` 结束，但助手消息中已解析出部分 `tool_calls`，主循环**绝不执行工具**，而是调用 `_synthesize_interrupted_tool_calls()` 为每个 `tool_call.id` 合成错误 `role="tool"` 消息并落盘，避免下一轮请求因孤立 `tool_call_id` 触发 Provider 400 报错。
2. **`length` 截断双分支**：
   - 若截断时携带 `tool_calls`：参数大概率不完整，不执行工具，而是合成报错 `role="tool"` 提示模型重发完整参数。
   - 若截断时无 `tool_calls`：最多自动注入 `3` 次续写提示（`MAX_LENGTH_CONTINUATIONS = 3`），尝试把长回答接完。

### 3.4 自动重试机制（`src/core/retry.py`, `src/core/loop.py`）

单轮模型调用失败时，必须**同时满足 4 个条件**才会重试：
1. 未触发用户取消信号；
2. **尚未向下游发射任何流式内容（`not has_emitted_output`）**——这是极易被忽略的工程细节：如果已经吐出半截文本给 UI 了再重试，用户会看到重复/错乱输出；
3. `AutoRetryPolicy.is_retryable(exc)` 为真（429 / 5xx / 连接超时可重试；401 / 403 / 400 / 配额耗尽等立即 Fail-Fast）；
4. 当前尝试次数未超过 `max_retries`（默认 `3`）。

退避策略：优先遵守上游响应头 `retry-after-ms` / `retry-after`，否则指数退避加抖动；等待睡眠期间通过 `CancellationToken.add_callback` 实现零延迟取消唤醒，并配对发射 `AutoRetryStart` / `AutoRetryEnd` 事件。

### 3.5 事件系统与 5 大 Hook 拦截点（`src/core/events.py`, `src/core/hooks.py`）

- **事件（只读观察）**：全为 `@dataclass(frozen=True)`，分 4 组：
  - 运行与轮次：`AgentStart`、`AgentEnd`、`TurnStart`、`TurnEnd`
  - 消息流：`MessageStart`、`MessageUpdate`、`MessageEnd`
  - 工具执行：`ToolExecutionStart`、`ToolExecutionUpdate`、`ToolExecutionEnd`
  - 运维与生态：`ContextCompacted`、`ToolsChanged`、`AutoRetryStart`、`AutoRetryEnd`
- **Hooks（主动拦截/改写/阻断）**：返回 `HookResult`，任一 Hook 返回 `block=True` 即短路：
  1. `UserInputHook`：输入进入循环前（改写 `updated_input` 或阻断）。
  2. `AgentStartHook`：同步历史后、进循环前（临时改写本次 `system_prompt` 或阻断）。
  3. `BeforeModelCallHook`：每次模型调用前（替换请求视图 `messages` 或阻断）。
  4. `ToolCallHook`：每个工具执行前（**注意：回调抛出未捕获异常时默认 Fail-Closed 安全阻断**）。
  5. `ToolResultHook`：工具完成后（改写结果、错误态或设置 `terminate=True` 提前结束本轮）。

---

## 4. 工具系统与历史拓扑自愈

### 4.1 `@tool` 装饰器与严格校验（`src/core/tools/core.py`）

- 未提供 `raw_schema` 时，基于函数类型注解自动生成 Pydantic 严格模型（`extra="forbid"`）。
  - 缺少参数类型注解或包含 `*args` / `**kwargs` 会直接抛出 `TypeError`，在定义期就消灭模糊 Schema。
- **框架保留注入参数**（自动从 JSON Schema 中剔除，由运行时透明注入）：
  - `on_update`：工具上报流式进度（转为 `ToolExecutionUpdate` 事件）
  - `signal`：`CancellationToken` 协作式取消信号
  - `tool_call_id`：当前调用 ID
- **`ToolResult` 输出截断**：保留合法多模态 `list[ContentBlock]`，纯文本默认按 `50KB` / `2000` 行截断，防止单次工具返回撑爆内存。

### 4.2 并发/串行批处理与 `_unfinished_writes` 守卫（`src/core/registry.py`）

`ToolRegistry.execute_batch` 对一批工具调用采用“全安全才并发，一不安全全串行”的保守策略：
- **并发路径**：批次内**全部**工具均已注册且 `is_parallel_safe == True` → `asyncio.gather` 并发执行；一旦出现取消或异常，收敛取消未完成任务。
- **串行路径**：只要包含任意未知工具或 `is_parallel_safe == False` 的工具 → 严格按模型输出顺序逐个执行，每步前检查取消状态。

> **高频坑点剖析：为什么需要 `_unfinished_writes`？**
> Python 无法强行杀死正在线程池（`run_in_executor`）中执行的同步函数。假设一个同步写工具（如写文件/改数据库）触发了超时或取消，协程已经返回错误给模型，但底层工作线程仍在后台写盘。如果下一轮模型立刻重调该工具（甚至扩展将其注销后又注册了同名工具），就会发生数据竞争。
> 因此 `ToolRegistry._unfinished_writes` 会持续追踪这些尚未退出的写工具工作线程，在 `has_unfinished_worker` 变为 `False` 前，拒绝新的调用（返回 `"Tool '...' is still running"`）。

### 4.3 三阶段历史拓扑自愈引擎（`src/core/tool_history.py`）

在每次把历史送进模型前，都会执行 `clean_provider_context(messages)`：
1. 先剥离无正文、无 `tool_calls` 且 `stop_reason` 为 `error` / `aborted` / `cancelled` 的空失败助手消息；
2. 再通过 `repair_tool_history()` 三阶段状态机修复拓扑：
   - **Phase 1（预留就近配对）**：检查每个 `assistant` 第 `offset` 个工具调用在 `msg_idx + offset` 位置是否已有匹配 `tool_call_id` 的结果，先锁定它们，防止后续同名 ID 误抢夺。
   - **Phase 2（贪心匹配或补齐中断）**：对未配对的调用，优先在调用位置之后查找未被使用的**真实结果**（跳过占位符 `"Tool call interrupted by user"`）；找不到再看任意未使用结果；仍缺失则合成 `is_error=True` 的 `"Tool call interrupted by user"` 消息。
   - **Phase 3（重建与清洗）**：遍历原消息，把配对好的 `tool` 结果紧跟在对应 `assistant` 之后按序插入；未被使用的 `tool` 消息按是否为已调用 ID 分类统计为 `dropped_orphan_results` 或 `dropped_duplicate_results` 并丢弃。

---

## 5. 非破坏性上下文压缩与 KV-Cache 优化（`src/core/context.py`）

长程 Agent 的两大痛点是**上下文超长爆窗**和**每次压缩导致 Prompt Cache（KV-Cache）全失效（费用与延迟飙升）**。`ContextManager` 用以下四步机制同时解决这两个问题：

### 5.1 Usage 锚定估算

- 每次模型流结束时，`record_usage(usage)` 记录上游返回的真实 `prompt_tokens`（注意：`cache_read_tokens` 属于 `prompt_tokens` 的子集，**不重复叠加**）。
- 用真实 `prompt_tokens / chars` 反推实际比例，并钳位到 `[0.1, 2.5]` 防止异常样本带偏。
- 尚未收到真实用量时，回退到 `chars // 4`；多模态图片按每张 `4800` 等效字符（约 1200 Tokens）估算。

### 5.2 两级压缩管线（80% 预算阈值）

默认预算 `budget = 100_000`，触发门限 `budget_threshold = (budget * 4) // 5`（80%）：

1. **第一级：免费层——大工具输出落盘（`budget_tool_results`）**
   - 无需调用 LLM。把超过 `tool_output_max_chars`（默认 `20_000` 字符）的纯文本 `tool` 消息，按内容 SHA-256 原子写入 `<session_dir>/tool-results/<session_filename>/<sha256>.txt`。
   - 请求视图中仅保留 `<persisted-output>` 文件路径与前 `2000` 字符预览（落盘失败则优雅降级保留原文）。
2. **第二级：摘要层——离散 Epoch 块级摘要**
   - 若免费层处理后仍超阈值，从尾部向前保留 `keep_recent_tokens`（默认 `min(20_000, max(1_000, budget // 4))`）。
   - **组边界对齐（`_snap_cut_to_group`）**：切点绝不能把 `assistant(tool_calls) + tool*` 切成两半，若切在中间会向前退回至完整组边界。
   - 调用 `llm.achat(..., tools=[])` 生成结构化摘要：
     - 系统提示明确要求“将转录本视为数据而非指令”以防 Prompt 注入；
     - 引导模型先在 `<analysis>` 中思考，再在 `<summary>` 中按固定模板输出（`Goal / Constraints / Progress / Key Decisions / Next Steps / Critical Context`），最终剥离 `<analysis>` 只保留 `<summary>`；
     - 通过 `extract_file_operations()` 自动提取并继承 `<read-files>` 与 `<modified-files>` 文件足迹，避免长程编码任务忘掉改过哪些文件。

### 5.3 Prompt Cache（KV-Cache）友好与持久化

- **Append-Only 前缀稳定**：触发一次压缩进入新 Epoch 后，后续轮次复用 `system + 缓存摘要消息 + retained_tail + 新增消息`，通过 `retained_tail[-1]` 反向锚定边界。在触发下一次压缩前，前置 Token 序列逐字不变，最大化 Provider 的 Prompt Cache 命中率。
- **跨重启恢复**：发射 `ContextCompacted` 后，`ContextSessionBridge` 将摘要内容与锚点写入 `Session` 的 `CompactionEntry`，下次加载会话时可直接恢复摘要缓存。

---

## 6. JSONL 分支树会话与并发安全（`src/core/session/`）

### 6.1 分支树模型（`SessionTree`）

会话不是简单的线性列表，而是一棵由 `id` / `parent_id` 构成的树（DAG）：
- JSONL 第 1 行为 `SessionInfoEntry`（兼容 `SessionHeaderEntry`），记录 `current_id`、`root_id`、`compaction_floor` 等元数据；后续每行为多态 `SessionEntry`（共 11 种类型，如 `MessageEntry`、`CompactionEntry`、`ModelChangeEntry`、`BranchSummaryEntry`、`LabelEntry` 等，JSON 字段采用 camelCase）。
- **`rewind(entry_id)`**：仅把 `current_id` 指针移回历史节点（不可早于 `compaction_floor`），**不删除旧分支**；继续对话会在该节点下长出新枝。
- **`add_summary_cache()`**：追加 `CompactionEntry` 并推进 `compaction_floor`，**不移动 `current_id`**。

### 6.2 并发与崩溃安全三板斧

1. **跨进程文件锁**：所有写操作统一走 `Session._edit()`，先获取同目录 `.{name}.lock`（基于 `filelock`）。
2. **SHA-256 乐观锁**：`Session.load()` 记录文件全文 SHA-256 为 `_revision`。每次写入前重新校验磁盘哈希与 `_revision` 一致；若已被其他实例修改则抛出 `SessionConflictError`，防止静默覆盖。
3. **原子替换 + 内存回滚**：写快照时先写同目录临时文件、`fsync`，再 `os.replace` 原子替换（内置针对 Windows 防病毒/句柄占用导致 `PermissionError` 的退避重试）；若中途任何环节异常，完整回滚内存树状态。
4. **崩溃尾行容忍**：加载 JSONL 时，若进程崩溃导致最后一行写入撕裂（半截 JSON），允许容忍忽略尾行；但若**非尾行**损坏则抛出 `ValueError` 并指出行号。

### 6.3 多模态图片 Assets 与目录兼容

- **图片去重与水合（`assets.py`）**：落盘时自动提取消息中的 Base64 图片，按 SHA-256 存入 `<session_dir>/images/<sha256>.<ext>`，JSONL 中只记录 `asset_path` 和元信息；读取或跨目录 `fork` 时透明水合回 Base64 并复制资产。
- **目录兼容（`core/paths.py`, `store.py`）**：新会话写入 `<workspace>/.agent-lab/sessions/`，但 `SessionStore` 同时兼容读取、分叉、删除历史目录 `<workspace>/.my_agent_core/sessions/`。

---

## 7. 扩展生态与 τ-bench 评测体系

### 7.1 `AgentEcosystem` 的 6 大扩展（`src/core/ecosystem.py`）

构造 `Agent` 时，`AgentEcosystem.from_workspace()` 统一探测并装配扩展，将只读说明段落拼接到基础 `system_prompt`：

| 组件 | 默认扫描/启用条件 | 核心机制与安全边界 |
| :--- | :--- | :--- |
| **Plugins** | `.agents/plugins` | 兼容 Claude Code 插件清单（`.claude-plugin/plugin.json`），汇总插件内置技能与子代理目录。 |
| **Skills** | `.agents/skills` + 插件目录 | 解析 `SKILL.md` 注入 `<available_skills>`，支持 `agent.invoke_skill()` 按名调用。 |
| **Subagents** | `.agents/agents` + 插件目录 | 注册内置 `task` 工具。子代理在隔离的 `subagents/agent-<id>-<uuid>.jsonl` 运行，使用 `AgentEcosystem.empty()` 且**过滤掉 `task`/`memory`/`todo`** 防递归失控，取消令牌与父 Agent 联动。 |
| **Memory** | 显式传入 `memory_dir` 或 `.agent-lab/memory` 已存在 | 启动时**冻结** `MEMORY.md`/`USER.md` 快照注入 `<MEMORY_CONTEXT>`（防中途修改破坏 Prompt Cache），并注册 `memory` 工具。 |
| **TaskStore** | 显式传入 `task_store` 或 `.agent-lab/tasks.json` 已存在 | 注册 `todo` 工具管理 DAG 任务看板，并自动挂载 `TaskGuardHook`，在无工具调用即将结束时提醒未完成的 `in_progress` 任务。 |
| **Extensions** | **仅当显式传入 `extension_dirs`** | 绝不自动扫描默认目录（防止打开不可信仓库时静默执行任意 Python 代码），首次 `initialize()` 加载并通过 `ExtensionAPI` 注册事件、Hooks、工具与命令。 |

### 7.2 `eval` 长程上下文消融策略（`eval/policies.py`）

`eval` 模块在 τ-bench Retail 长程任务（如 `>= 20` 轮）中对比三种上下文策略：
- **`full`**：完整历史直传（对照基线，易爆窗或成本高）。
- **`rolling`**：固定字符估算，超阈值后随窗口滑动不断重写摘要（前缀高频变化，Prompt Cache 命中率低）。
- **`epoch`**：Agent Lab 默认方案——Usage 校准 + 大工具输出落盘预览 + 离散 Epoch 块级摘要，在保证任务成功率（Pass@1）的同时显著提升公共前缀比例与 Cache 命中率。

---

## 8. 端到端走查与离线动手实验

### 8.1 逐帧走查 `docs/examples/trace_tool_flow.py`

运行 `uv run --locked --offline python -X utf8 docs/examples/trace_tool_flow.py` 后，可以对照输出观察一次 2 轮工具调用的完整生命周期：

1. **HTTP Mock 拦截**：脚本用 `httpx.MockTransport` 替换了 `AsyncOpenAI` 的底层传输层，使真实的 `OpenAIProvider` 和 `StreamAccumulator` 全链路跑通而无需联网。
2. **第 1 轮（工具调用生成）**：
   - `HTTP request 1` 携带 `system`、`user("37 乘以 19 等于多少？")` 以及 `multiply` 的 JSON Schema。
   - 模拟服务端分 2 个 SSE 帧吐出 `arguments` 碎片（`'{"a":37,'` 和 `'"b":19}'`），再发 `finish_reason="tool_calls"` 与 `usage` 帧。
   - `StreamAccumulator` 聚合成完整 `assistant` 消息，`Agent` 产出 `MessageEnd` 并落盘。
3. **工具调度与执行**：
   - 主循环确认 `stop_reason == "tool_calls"`，先后发射 `ToolExecutionStart` → 执行 `multiply(a=37, b=19)` 得 `703` → `ToolExecutionEnd` → 构造 `role="tool"` 消息并落盘。
4. **第 2 轮（汇总回答）**：
   - `HTTP request 2` 尾部已带上 `{"role": "tool", "content": "703", "tool_call_id": "call-multiply"}`。
   - 模拟服务端流式返回 `"37 × 19 "` 和 `"= 703。"`，以 `finish_reason="stop"` 结束。
   - `Agent` 发射 `AgentEnd(final_text="37 × 19 = 703。", iterations=2, stop_reason="end_turn")`。
5. **JSONL 落盘检查**：脚本末尾逐行打印临时会话文件，可清晰看到第 1 行 `session_info` + 后续 4 行 `message`（user → assistant(tool_calls) → tool → assistant）的 `id` / `parentId` 链条。

### 8.2 五个离线动手实验

| 实验编号 | 实验目标 | 离线运行命令 / 练习方式 |
| :--- | :--- | :--- |
| **实验 1** | 验证流式聚合 Never-Throw 与取消行为 | `uv run --locked --offline pytest -v tests/test_stream.py` |
| **实验 2** | 观察并发/串行工具调度与写工具超时守卫 | `uv run --locked --offline pytest -v src/core/checks/test_tools.py` |
| **实验 3** | 体验 JSONL 分支 `rewind`、`fork` 与乐观锁冲突 | `uv run --locked --offline pytest -v src/core/checks/test_session.py` |
| **实验 4** | 观察双层循环、Hooks、压缩与历史自愈 | `uv run --locked --offline pytest -v src/core/checks/test_agent_runtime.py` |
| **实验 5** | 动手改造练习（基于 `src/core/checks/fakes.py`） | 尝试编写一个最小脚本：用 `FakeLLM` 模拟先返回 `tool_calls`、挂载一个 `ToolCallHook` 阻断该工具，观察主循环如何合成错误 `tool` 消息并进入下一轮。 |

---

## 9. 核心不变式速查与自测思考题

### 9.1 改代码前必查的 6 条不变式

1. **工具门控**：只有 `metadata.stop_reason == "tool_calls"` 才允许执行工具。
2. **工具配对**：每条 `assistant(tool_calls)` 后必须紧跟同 ID 的 `role="tool"` 消息（含异常、阻断、截断、取消）。
3. **非破坏视图**：`ContextManager.prepare()` 不得原地修改 `Agent.messages` 或破坏 `Session` 历史。
4. **会话锁与回滚**：所有写入走 `_edit()` 文件锁 + SHA-256 乐观锁，失败必须回滚内存状态；兼容读取 `.my_agent_core/`。
5. **凭据与扩展安全**：密钥用 `SecretStr`；Google OAuth 禁止发往官方端点；`ExtensionManager` 绝不自动加载默认目录。
6. **流式 Never-Throw**：`StreamAccumulator.stream()` 对外永不抛异常，统一转 `StreamErrorEvent`。

### 9.2 离线自测思考题（合上源码试着回答）

1. **为什么 `StreamAccumulator` 在收到工具调用块时不立即发射 `ToolCallDoneEvent`，而要等到流结束？**
   > 参考要点：如果流在中途断线、超时、被取消或因 `length` 截断，参数可能是残缺的；等到流无错关闭且确认 `stop_reason == "tool_calls"` 后再发射，能保证下游看到的工具调用都是完整且经终态确认的。

2. **如果模型已经输出了一半正文（`TextDeltaEvent`），随后网络断开，`AutoRetryPolicy` 会重试吗？为什么？**
   > 参考要点：不会。重试条件要求 `not has_emitted_output`，否则已推送给前端/调用方的半截文本会与重试后的新输出拼在一起导致内容重复错乱。

3. **`steer()` 和 `follow_up()` 的触发时机有什么本质区别？**
   > 参考要点：`steer()` 在内层循环的工具执行结束后立即注入（用于轮间实时纠偏）；`follow_up()` 在内层循环自然结束后由外层循环拉起（用于宏任务接力，如后台进程完成通知）。

4. **为什么同步写工具超时后，即使被注销并重新注册同名工具，仍然可能被拒绝执行？**
   > 参考要点：Python 无法强杀线程池中的同步函数。`ToolRegistry._unfinished_writes` 会持续追踪尚未退出的旧工具实例，在其后台工作线程退出前阻止新的调用，避免底层状态竞争。

5. **`repair_tool_history()` 为什么要分三阶段，专门设计 Phase 1“预留就近配对”？**
   > 参考要点：如果历史中出现重复的 `tool_call_id`（例如异常重试或手工拼接历史），直接贪心匹配可能导致前面的未配对调用抢走后面已经正常就近配对的结果。Phase 1 先锁定所有合法就近配对，再让 Phase 2 处理剩余孤立调用。

6. **为什么 `ContextManager` 在采用离散 Epoch 摘要而不是每次滑动窗口重算摘要时，Prompt Cache 命中率更高？**
   > 参考要点：Provider 的 Prompt Cache 依赖请求前缀的字节级精确匹配。每次滑动窗口重写摘要都会改变消息列表开头，导致整段缓存失效；离散 Epoch 在下次触发阈值前保持 `system + 摘要 + retained_tail` 前缀不变，仅在尾部追加新消息，从而最大化缓存复用。

7. **`Session.rewind(entry_id)` 会删除被回退掉的旧消息吗？它受什么边界限制？**
   > 参考要点：不会删除。JSONL 会话是只追加分支树，`rewind` 只是把 `current_id` 指针移回历史节点，新对话会在其下长出新分支。受 `compaction_floor` 限制，不能回退到已确认压缩底线之前的节点。

8. **为什么 `MemoryStore` 在 `Agent` 启动时要“冻结” `MEMORY.md`/`USER.md` 快照注入提示词，而不是每轮动态重新读取文件内容拼入 `system_prompt`？**
   > 参考要点：如果工具在对话中途修改了记忆文件且每轮动态改写 `system_prompt`，会导致整条会话最前端的系统提示发生变化，瞬间击穿 Provider 的 Prompt Cache。启动冻结快照既能让模型看到已有记忆，又能维持本轮会话前缀稳定。
