# Agent Lab 离线学习笔记

完成依赖同步后，本文的示例和测试可离线运行，无需模型密钥。查接口见 [模块参考](module-reference.md)，复习可用 [面试练习](agent-lab-interview.md)。

---

## 0. 离线学习路线与环境准备

### 0.1 推荐阅读顺序（4 阶段）

建议按以下顺序由表及里阅读源码，避免一开始陷入细节：

1. **阶段一：建立端到端体感（约 20 分钟）**
   - 先运行并精读 [trace_tool_flow.py](examples/trace_tool_flow.py)，亲眼看到一次多轮工具调用从 HTTP SSE 帧 → `StreamEvent` → `Agent` 事件流 → JSONL 落盘的全貌。
   - 对照阅读 [architecture.md](architecture.md) 掌握全局分层。
2. **阶段二：吃透 `llm` 适配层（约 40 分钟）**
   - 顺序：`src/llm/config.py` → `src/llm/models.py` → `src/llm/events.py` → `src/llm/stream.py` → `src/llm/providers/_chat_completions.py` → `src/llm/providers/openai.py` & `deepseek.py` → `src/llm/client.py`。
   - 重点关注 **统一消息模型**、**终态归一化（`TurnOutcome`）** 与 [2.4 流式工具调用的组装与转发](#stream-accumulator)。
3. **阶段三：吃透 `core` 运行时核心（约 90 分钟）**
   - 顺序：`src/core/events.py` → `src/core/hooks.py` → `src/core/agent.py` → `src/core/loop/runner.py` → `src/core/retry.py` → `src/core/tools/core.py` & `src/core/registry.py` → `src/core/tool_history.py`。
   - 重点关注：**双层循环（ReAct + Steer + Follow-up）**、**并发/串行工具调度** 与 **三阶段历史拓扑自愈**。
4. **阶段四：进阶工程机制与生态（约 60 分钟）**
   - 顺序：`src/core/context/manager.py` → `src/core/session/session.py` & `entries.py` & `storage.py` → `src/core/ecosystem.py` → `eval/policies.py`。
   - 重点关注：**非破坏性上下文压缩（KV-Cache 友好）**、**JSONL 分支树 + SHA-256 乐观锁** 与 **长程上下文消融策略**。

### 0.2 离线验证命令（无需网络与 API Key）

前提：Python `>= 3.11`，仓库已完成 `uv sync --locked`。

```powershell
# 1. 安装健康检查
uv run --locked --offline agent-lab --help
uv run --locked --offline agent-lab-web --help

# 2. 运行全部单元测试与核心运行时套件
uv run --locked --offline pytest -q tests

# 3. 运行本地端到端工具流追踪示例（模拟 SSE + 临时会话）
uv run --locked --offline python -X utf8 docs/examples/trace_tool_flow.py
```

---

## 1. 全局心智模型与分层架构

### 1.1 为什么分成 `llm` / `core` / `eval` 三层？

Agent Lab 的架构核心是**单向依赖、职责隔离**：

```mermaid
flowchart TD
    App["应用层 (CLI / Web / core.main / eval)"] --> Agent["core.agent.Agent"]

    subgraph Core["core 运行时层（有状态调度）"]
        Agent --> Hooks["HookRegistry (5 大拦截点)"]
        Agent --> Eco["AgentEcosystem (Plugins/Skills/Subagents/Memory/TaskStore)"]
        Agent --> Loop["core.loop.run_agent_loop (双层循环 + 重试)"]
        Loop --> Queue["MessageQueue (steer / follow_up)"]
        Loop --> Ctx["ContextManager & tool_history (非破坏性压缩与自愈)"]
        Loop --> Reg["ToolRegistry / scheduler (依赖图与工作区锁)"]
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
        OpenAI --> StreamAcc["StreamAccumulator 聚合响应并发送事件"]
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
1. **流式错误处理**　`StreamAccumulator.stream()` 将普通请求异常和协作式取消转为 `StreamErrorEvent`。单个调用的参数解析错误保存在 `ToolCall.error` 中。
2. **终态门控唯一性**：工具执行**仅**由完整助手消息的 `metadata["stop_reason"] == "tool_calls"` 触发，防止截断、拒答或半截流误触发工具副作用。
3. **历史拓扑严格配对**：每一条 `assistant(tool_calls)` 后面必须紧跟同 ID 的 `role="tool"` 结果；即使发生异常、中断或 Hook 阻断，也要合成错误 `tool` 消息维持闭合。
4. **视图与存储分离（非破坏性）**：`ContextManager` 只构造发往模型的请求视图，绝不修改 `Agent.messages` 或 `Session` 中保存的完整分支历史。
5. **会话与扩展**　常规消息追加到 JSONL 会话树，`rewind` 和 `fork` 保留原分支。Python 扩展仅从显式指定的目录加载。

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

<a id="stream-accumulator"></a>
### 2.4 读懂 `stream.py`，从工具参数碎片到完整消息

模型想计算 **37 × 19**，先发来 `{"a":37,`，再发来 `"b":19}`。此时拼起来已经是完整的 JSON。如果下一帧是 `finish_reason="length"`，乘法还会执行吗？

**不会。** 参数可以实时展示，工具执行要等调度器看到完整助手消息的 `metadata["stop_reason"] == "tool_calls"`。理解这一点的关键，是分清谁接收片段、谁组装参数、谁决定执行。

#### 2.4.1 先找入口

| 阅读位置 | 输入 | 输出 |
|---|---|---|
| [OpenAI 与 DeepSeek 共用的 `_stream_chunk()`](../src/llm/providers/openai.py#L72) | 一帧 SDK 数据 | 一个 `StreamChunk`，其中可带多个 `ToolCallDelta` |
| [`StreamAccumulator.feed()`](../src/llm/stream.py#L96) | 一个块 | 更新本次请求的状态，返回零到多个事件 |
| [`finish_response()`](../src/llm/stream.py#L163) | 全部已收片段 | 组装工具参数，得到完整 `Response` |
| [`finish()`](../src/llm/stream.py#L189) | 最终响应 | 调用 `Response.to_message()`，返回 `StreamDoneEvent` |
| [`stream()`](../src/llm/stream.py#L226) | 异步块序列 | 驱动上述过程，按顺序向上层交付事件 |

**旧版读者注意**　原来在 Provider 的 `_StreamState` 里做的拼接已移到 `stream.py`。OpenAI 和 DeepSeek 的底层流逐帧返回增量，末尾可能只有用量。以前取 `chunks[-1].response` 的写法会漏掉聚合步骤。

- 只要完整响应时，为每次请求创建一个 `StreamAccumulator(model=请求模型名)`，在循环里调用 `acc.feed(chunk)`，正常读完后调用 `acc.finish_response()`。不要在收到第一个结束标记时提前调用，它会缓存结果并清空片段。
- 需要事件时，消费 `llm.astream_events(...)`。[Provider.astream_events()](../src/llm/provider.py#L108) 已经创建了聚合器并把 `achat_stream()` 交给它。直接处理异步块时也可用下文的 `acc.stream(source())`。

#### 2.4.2 用两个交错的调用看懂 `feed()`

再加一道 **2 × 3**。假设同一轮的两次乘法使用索引 4 和 1。先看每一片被放到了哪里。

| 到达顺序 | 工具 index | 本片 ID / 名称 | 本片 arguments | 更新后的对应缓冲区 |
|---|---:|---|---|---|
| 1 | 4 | c4 / multiply | `{"a":37,` | 4 → `['{"a":37,']` |
| 2 | 1 | c1 / multiply | 未提供 | 1 → `[]` |
| 3 | 1 | 省略 | `{"a":2,"b":3}` | 1 → `['{"a":2,"b":3}']` |
| 4 | 4 | 省略 | `"b":19}` | 4 → `['{"a":37,', '"b":19}']` |

[`ToolCallDelta`](../src/llm/models.py#L350) 是输入数据，`index` 必填且非负，`id`、`name` 和 `arguments` 都可以省略。同一轮靠 `index` 找到缓冲区，后续消息靠 `id` 把工具结果配回原调用。两个工具同名也不会混淆。

[`_ToolCallBuffer.append()`](../src/llm/stream.py#L47) 为每个索引维护独立的参数列表。ID 和名称可分段追加，和已累计值完全相同的重复标识会跳过。参数只要不为 `None` 就按到达顺序追加，重复字符也要保留。这里的 `field(default_factory=list)` 让每个缓冲区都有自己的列表。

每片追加后，[`feed()`](../src/llm/stream.py#L118) 立即生成一个 [`ToolCallDeltaEvent`](../src/llm/events.py#L59)。第 2 片只有标识和名称，事件仍会发出，`delta=""`。事件的 `id` 和 `name` 来自当前片段。尚未组装的 `_fragments` 不会写入 `partial.metadata["tool_calls"]`。

正文的处理更直接。连续收到「我来」和「计算」时，第二个 `TextDeltaEvent` 的 `delta` 是「计算」，[`_snapshot()`](../src/llm/stream.py#L80) 生成的 `partial.content` 是「我来计算」。同一块里的推理、拒答、正文和工具片段按这个顺序处理。首块处理前还会产生一次 `StreamStartEvent`。

#### 2.4.3 为什么先构造最终消息，却最后才发出它？

读 [`stream()` 主循环](../src/llm/stream.py#L264) 时，注意内外两层迭代。外层用 `await anext(source)` 等待下一块，内层用普通 `for` 遍历 `feed()` 已返回的列表。每次 `yield` 交出一个事件，消费方请求下一项时再继续。

1. 读取时传 `_emit_tool_events=False`，只推迟 **完成事件**。`ToolCallDeltaEvent` 仍按到达顺序发出，例子中是 **4、1、1、4**。
2. 哪怕已收到 `finish_reason="stop"`，也继续读。该帧自身的 `chunk.outcome` 可能是 `completed`，它看不到前面的工具片段。下一帧还可能带来用量或拒答内容。
3. 读到 `StopAsyncIteration` 后，聚合器尝试关闭源流，检查取消，再调用 `done = self.finish()`。其中 `finish_response()` 按索引排序，调用 [`buffer.build()`](../src/llm/stream.py#L56) 拼接字符串，由 [`ToolCall._parse_arguments()`](../src/llm/models.py#L153) 解析 JSON 并要求顶层是对象。
4. 本例原始原因是 `stop`，有工具调用且无拒答，整轮[归一化](../src/llm/models.py#L281)为 `tool_calls`。此时才为 `error is None` 的调用发出 `ToolCallDoneEvent`。通过 `_call_indices` 保留原索引，顺序是 **1、4**。事件中深拷贝了调用和最终消息，修改事件参数不会污染最终结果。
5. 再次检查取消，最后 `yield done`。所以第一个工具完成事件的 `partial` 就已经可以包含最后一帧的用量。若在两个完成事件之间取消，后续会收到 `StreamErrorEvent`，本轮不会再发 `StreamDoneEvent`。

自定义流仍可提供完整 `tool_calls` 或 `Response`。显式完整响应优先于未拼完的片段，后到的用量可更新它。没有显式响应时，块中的非空模型名会覆盖初始化时的请求模型名。直接调用 `feed()` 且只有完整调用时，满足终态条件就可能得到工具完成事件。对于分片输入，手动调用 `finish()` 只返回整条消息的完成事件，逐个转发工具完成事件是 `stream()` 的工作。

#### 2.4.4 离线实验，预测事件顺序

在仓库根目录用 PowerShell 运行下方代码。它从统一的 `StreamChunk` 开始模拟，调用实际聚合器，不访问模型服务，也不会执行乘法。

```powershell
@'
import asyncio
from llm.events import StreamDoneEvent, StreamErrorEvent, ToolCallDeltaEvent, ToolCallDoneEvent
from llm.models import StreamChunk, ToolCallDelta
from llm.stream import StreamAccumulator

async def source(case):
    yield StreamChunk(content="", tool_call_deltas=[
        ToolCallDelta(index=4, id="c4", name="multiply", arguments='{"a":37,'),
        ToolCallDelta(index=1, id="c1", name="multiply"),
    ])
    yield StreamChunk(content="", tool_call_deltas=[
        ToolCallDelta(index=1, arguments='{"a":2,"b":3}'),
        ToolCallDelta(index=4, arguments='"b":19}'),
    ])
    yield StreamChunk(content="", finish_reason="length" if case == "length" else "stop")
    if case == "disconnect":
        raise RuntimeError("disconnected")
    yield StreamChunk(content="", usage={"total_tokens": 7})

async def main():
    for case in ("normal", "length", "disconnect"):
        print(case)
        acc = StreamAccumulator(model="demo")
        async for event in acc.stream(source(case)):
            if isinstance(event, ToolCallDeltaEvent):
                print("  delta", event.index, repr(event.delta))
            elif isinstance(event, ToolCallDoneEvent):
                print("  call", event.index, event.tool_call.args)
            elif isinstance(event, StreamDoneEvent):
                print("  done", event.message.metadata["stop_reason"], event.usage)
            elif isinstance(event, StreamErrorEvent):
                print("  StreamErrorEvent", event.stop_reason, event.exc)
            else:
                print(" ", type(event).__name__)

asyncio.run(main())
'@ | uv run --locked --offline python -X utf8 -
```

三组都会先看到一次 `StreamStartEvent` 和四次 `delta`。观察最后几行的区别。

| 情况 | 工具完成事件 | 终态 |
|---|---|---|
| `normal` | 先 1，参数为 2 和 3，再 4，参数为 37 和 19 | `done tool_calls {'total_tokens': 7}` |
| `length` | 无，即使两组 JSON 都能解析 | `done length {'total_tokens': 7}` |
| `disconnect` | 无，即使已经读到 `stop` | `StreamErrorEvent error disconnected` |

#### 2.4.5 分清参数错误、流错误和取消

| 发生了什么 | 聚合器如何处理 |
|---|---|
| 参数为 `[1]` 或残缺的 JSON，ID 和名称齐全 | 当前调用带有 `error` 和 `raw_arguments`，保留在最终消息中，跳过它的完成事件。同轮其他合法调用仍可发出完成事件。 |
| 工具终态下缺少 ID 或名称 | `ToolCall` 校验失败，`stream()` 转为 `StreamErrorEvent`。若因 `length` 等非工具终态结束，则在组装时跳过缺标识的片段。 |
| 读取中断或协作式取消 | [`fail()`](../src/llm/stream.py#L198) 保留已有正文、元数据和已组装的调用。仅存在于 `_fragments` 的参数不会被临时拼成调用写入错误消息。 |
| 源流完全为空 | 补发开始事件，再发 `StreamDoneEvent`，默认终态为 `unknown`。 |

为什么要单独写 [`next_chunk()`](../src/llm/stream.py#L244)？若只在循环体内检查取消，模型一直不返回下一片，检查也一直不会发生。传入 `signal` 时，聚合器为当前的 `anext(source)` 创建一个任务，每次最多等 0.1 秒就再看取消信号。超时后继续等待**同一个任务**。退出时取消并等待未完成的读取任务，外层 `finally` 尝试调用 `source.aclose()`。外部直接调用 `Task.cancel()` 引发的 `asyncio.CancelledError` 仍可向外传播。

#### 2.4.6 为什么在 Agent 的输出里看不到四次 delta？

[`model_turn.py`](../src/core/loop/model_turn.py#L83) 只把正文、推理和工具完成事件转成 `MessageUpdate`，没有为 `ToolCallDeltaEvent` 和 `RefusalDeltaEvent` 单独转发更新。要观察工具参数片段，直接看 LLM 事件流。要跟踪实际执行，看下面这条路径。

```text
ToolCallDoneEvent → MessageUpdate（展示单个调用）
StreamDoneEvent   → MessageEnd（交付完整助手消息）
                  → runner 检查 stop_reason 和调用列表
                  → tool_turn 检查调用错误、取消和执行条件
                  → 执行或返回同 ID 的失败结果
```

[`runner.py`](../src/core/loop/runner.py#L200) 对已经写入助手消息的调用维持历史配对。截断时走失败结果分支，其他异常终态也会补齐结果。正常进入 [`tool_turn.py`](../src/core/loop/tool_turn.py#L142) 后，单个调用仍可能因参数错误而被跳过。

**面试简答**　Provider 把每一帧转成统一的增量。聚合器按工具索引分别缓存参数，同时发出进度事件。等源流读完，它才解析参数、汇总用量、确定终态，并依次交付合法调用和完整消息。运行时依据完整消息决定是否进入工具轮次，因此即使参数已经拼完，后续的拒答、截断或断线也能阻止执行。

<details>
<summary>自测　只有 ID 的片段会被丢弃吗？第一个工具完成后还能取消吗？参数错误会让同轮所有工具失败吗？</summary>

1. 只要有索引，只有 ID 也会产生增量事件，参数增量为空字符串。
2. 可以。发送下一条工具完成事件和整条消息的完成事件前都会检查取消。
3. 单个调用的 JSON 参数错误会保存在该调用上。同轮其他合法调用仍可继续。工具终态下缺少必需的 ID 或名称则会导致整轮组装失败。

</details>

对照 [聚合器测试](../tests/test_stream.py) 中的 `test_interleaved_fragments_preserve_indices_and_wait_for_usage` 和 `test_cancel_at_eof_or_between_tool_events_stops_dispatch`。继续看 [乘法跟踪示例](examples/trace_tool_flow.py)，可以跟到工具结果进入第二次请求。

### 2.5 OpenAI 与 DeepSeek 供应商差异速查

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
  5. 驱动 `run_agent_loop()`，边产出不可变 `Event`，在通知订阅者之前将用户、助手和工具消息写入 `Session`。无工具调用的取消回复会被跳过。
- `await agent.run(user_input)` 是对 `prompt_stream()` 的薄封装：
  - `end_turn` / `refusal` / `content_filter` → 返回 `final_text`
  - `cancelled` → 返回 `"(cancelled)"`
  - `blocked` → 返回 `final_text or "(blocked)"`
  - `error` / `max_turns` → 抛出 `RuntimeError`

### 3.2 双层循环模型（`src/core/loop/runner.py`）

同一次运行内，内层处理工具、截断续写和补充要求，外层处理后续追问。两层共用轮次上限。下图省略了各阶段的取消检查和钩子。

```mermaid
flowchart TD
    Start["写入用户消息"] --> Budget{"还有模型轮次额度？"}
    Budget -- 否 --> EndMax["AgentEnd: max_turns"]
    Budget -- 是 --> Prepare["构造请求视图并调用模型"]
    Prepare --> CheckStop{"完整助手消息的 stop_reason"}
    CheckStop -- "tool_calls 且有调用" --> ExecTools["审批、执行、写入配对结果"]
    ExecTools --> Decide{"工具要求终止？"}
    Decide -- 否 --> More["需要下一轮"]
    Decide -- 是 --> EndTurn["本轮已有最终结果"]
    CheckStop -- "length 且有调用" --> Fail["补齐错误结果"] --> More
    CheckStop -- "length 无调用" --> Cont{"续写次数小于 3？"}
    Cont -- 是 --> Inject["写入续写提示"] --> More
    Cont -- 否 --> EndTurn
    CheckStop -- "正常结束且无调用" --> EndTurn
    CheckStop -- "拒答、过滤、错误或中止" --> Stop["补齐残留调用的结果并结束运行"]
    More --> Steer["轮次允许时取出补充要求"] --> Budget
    EndTurn --> Extra{"有额度且有补充要求或后续追问？"}
    Extra -- 是 --> Next["先取 steer，没有时取 follow_up"] --> Budget
    Extra -- 否 --> Done["AgentEnd: end_turn"]
```

- `steer()` 可以在当前运行中调整方向。主循环先写完本轮工具结果，再检查补充要求。纯文本轮次结束时也会检查。
- `follow_up()` 等内层循环自然结束后才被取出。后台进程完成通知也可以走这条队列。

### 3.3 截断保护与异常配对兜底

在 `core/loop/runner.py` 中，对非正常终态做了极其严谨的防御：
1. **异常/中断时残留 `tool_calls`**：如果模型以 `cancelled`、`refusal`、`content_filter` 或 `error` 结束，但助手消息中已解析出部分 `tool_calls`，主循环**绝不执行工具**，而是调用 `_synthesize_interrupted_tool_calls()` 为每个 `tool_call.id` 合成错误 `role="tool"` 消息并落盘，避免下一轮请求因孤立 `tool_call_id` 触发 Provider 400 报错。
2. **`length` 截断双分支**：
   - 若截断时携带 `tool_calls`：参数大概率不完整，不执行工具，而是合成报错 `role="tool"` 提示模型重发完整参数。
   - 若截断时无 `tool_calls`：最多自动注入 `3` 次续写提示（`MAX_LENGTH_CONTINUATIONS = 3`），尝试把长回答接完。

### 3.4 自动重试机制（`src/core/retry.py`, `src/core/loop/model_turn.py`）

单轮模型调用失败时，必须**同时满足 4 个条件**才会重试：
1. 未触发用户取消信号；
2. **尚未向下游发射任何流式内容（`not has_emitted_output`）**——这是极易被忽略的工程细节：如果已经吐出半截文本给 UI 了再重试，用户会看到重复/错乱输出；
3. `AutoRetryPolicy.is_retryable(exc)` 为真（429 / 5xx / 连接超时可重试；401 / 403 / 400 / 配额耗尽等立即 Fail-Fast）；
4. 当前尝试次数未超过 `max_retries`（默认 `3`）。

退避策略：优先遵守上游响应头 `retry-after-ms` / `retry-after`，否则指数退避加抖动；等待睡眠期间通过 `CancellationToken.add_callback` 唤醒等待。每次退避前发出 `AutoRetryStart`，重试成功或最终失败时发出 `AutoRetryEnd`。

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

- 未提供 `raw_schema` 和 `params_model` 时，基于函数类型注解自动生成 Pydantic 参数模型（`extra="forbid"`）。
  - 缺少参数类型注解或包含 `*args` / `**kwargs` 会直接抛出 `TypeError`，在定义期就消灭模糊 Schema。
- **框架保留注入参数**（自动从 JSON Schema 中剔除，由运行时透明注入）：
  - `on_update`：工具上报流式进度（转为 `ToolExecutionUpdate` 事件）
  - `signal`：`CancellationToken` 协作式取消信号
  - `tool_call_id`：当前调用 ID
- **`ToolResult` 输出截断**：保留合法多模态 `list[ContentBlock]`，纯文本默认按 50 KiB / 2,000 行截断，防止单次工具返回撑爆内存。

### 4.2 批量调度与工作区锁

假设模型按顺序请求读取 `a.py`、写入 `a.py` 和读取 `b.py`。当工具声明了单文件资源且两个文件互不关联时，前两项必须按顺序执行，第三项可以和第一项并行。结果仍按输入顺序返回。

1. [ToolRegistry](../src/core/registry.py) 根据 `file_resource` 和 `is_parallel_safe` 得到目标路径和读写方式。没有可靠路径时扩大到工作区级锁。
2. [调度器](../src/core/scheduler/) 按资源冲突和显式依赖构建有向无环图。资源冲突要求前项结束，`requires` 要求前项成功。就绪节点可以并行，单个注册表默认最多并发 8 个调用。
3. 同一进程、同一工作区的 Agent 默认共享 [WorkspaceLockManager](../src/core/scheduler/resources.py)。同步函数超时或取消后，底层线程可能仍在运行。管理器跟踪尚未结束的读写线程，在它们退出前拒绝冲突访问。更换工具名或重新注册工具都不会消除冲突。

用 `uv run --locked --offline python -X utf8 docs/examples/trace_tool_flow.py --plan` 观察显式数据依赖。`product` 引用 `A.data` 和 `B.data`，需要等两者都成功。计划协议和失败处理见 [execute_plan](module-reference.md#execute_plan)。

### 4.3 三阶段历史拓扑自愈引擎（`src/core/tool_history.py`）

在每次把历史送进模型前，都会执行 `clean_provider_context(messages)`：
1. 先剥离无正文、无 `tool_calls` 且 `stop_reason` 为 `error` / `aborted` / `cancelled` 的空失败助手消息；
2. 再通过 `repair_tool_history()` 三阶段状态机修复拓扑：
   - **Phase 1（预留就近配对）**：检查每个 `assistant` 第 `offset` 个工具调用在 `msg_idx + offset` 位置是否已有匹配 `tool_call_id` 的结果，先锁定它们，防止后续同名 ID 误抢夺。
   - **Phase 2（贪心匹配或补齐中断）**：对未配对的调用，优先在调用位置之后查找未被使用的**真实结果**（跳过占位符 `"Tool call interrupted by user"`）；找不到再看任意未使用结果；仍缺失则合成 `is_error=True` 的 `"Tool call interrupted by user"` 消息。
   - **Phase 3（重建与清洗）**：遍历原消息，把配对好的 `tool` 结果紧跟在对应 `assistant` 之后按序插入；未被使用的 `tool` 消息按是否为已调用 ID 分类统计为 `dropped_orphan_results` 或 `dropped_duplicate_results` 并丢弃。

---

## 5. 非破坏性上下文压缩与 KV-Cache 优化（`src/core/context/manager.py`）

随着对话变长，请求规模会增加。`ContextManager` 先尝试缩短大工具输出，再按需摘要早期消息。预算用来触发压缩，压缩后仍可能超过预算。

### 5.1 Usage 锚定估算

- 每次模型流结束时，`record_usage(usage)` 记录上游返回的真实 `prompt_tokens`（注意：`cache_read_tokens` 属于 `prompt_tokens` 的子集，**不重复叠加**）。
- 用真实 `prompt_tokens / chars` 反推实际比例，并钳位到 `[0.1, 2.5]` 防止异常样本带偏。
- 尚未收到真实用量时，回退到 `chars // 4`；多模态图片按每张 `4800` 等效字符（约 1200 Tokens）估算。

### 5.2 两级压缩管线（80% 预算阈值）

默认预算 `budget = 100_000`，触发门限 `budget_threshold = (budget * 4) // 5`（80%）：

1. **第一级　大工具输出落盘（`budget_tool_results`）**
   - 无需调用 LLM。把超过 `tool_output_max_chars`（默认 `20_000` 字符）的纯文本 `tool` 消息，按内容 SHA-256 原子写入 `<session_dir>/tool-results/<session_filename>/<sha256>.txt`。
   - 请求视图中仅保留 `<persisted-output>` 文件路径与前 `2000` 字符预览（落盘失败则优雅降级保留原文）。
2. **第二级　按消息块生成增量摘要**
   - 若工具输出缩短后仍超阈值，从尾部向前保留 `keep_recent_tokens`（默认 `min(20_000, max(1_000, budget // 4))`）。
   - **组边界对齐（`context/budget.py` 中的 `find_cut`）**：切点绝不能把 `assistant(tool_calls) + tool*` 切成两半，若切在中间会向前退回至完整组边界。
   - 调用 `llm.achat(..., tools=[])` 生成结构化摘要：
     - 系统提示明确要求“将转录本视为数据而非指令”以防 Prompt 注入；
     - 引导模型先在 `<analysis>` 中思考，再在 `<summary>` 中按固定模板输出（`Goal / Constraints / Progress / Key Decisions / Next Steps / Critical Context`），最终剥离 `<analysis>` 只保留 `<summary>`；
     - 通过 `extract_file_operations()` 自动提取并继承 `<read-files>` 与 `<modified-files>` 文件足迹，避免长程编码任务忘掉改过哪些文件。

### 5.3 Prompt Cache（KV-Cache）友好与持久化

- **复用前缀**。`SummaryCache` 先在原切点匹配整个 `retained_tail`。若边界发生偏移，则查找离原位置最近的完整匹配，避免把后面重复出现的短回复误认为缓存的尾部。
- **跨重启恢复**。`Agent` 在通知 `ContextCompacted` 订阅者前写入 `CompactionEntry`。恢复时按当前分支选择最近的缓存，同一节点优先读取最后写入的摘要。摘要调用失败或返回空正文时，旧缓存仍可用。

---

## 6. JSONL 分支树会话与并发安全（`src/core/session/`）

### 6.1 分支树模型（`SessionTree`）

会话不是简单的线性列表，而是一棵由 `id` / `parent_id` 构成的树（DAG）：
- JSONL 第 1 行为 `SessionInfoEntry`（兼容 `SessionHeaderEntry`），记录 `current_id`、`root_id`、`compaction_floor` 等元数据；后续每行为多态 `SessionEntry`（共 11 种类型，如 `MessageEntry`、`CompactionEntry`、`ModelChangeEntry`、`BranchSummaryEntry`、`LabelEntry` 等，JSON 字段采用 camelCase）。
- **`rewind(entry_id)`**：仅把 `current_id` 指针移回历史节点（不可早于 `compaction_floor`），**不删除旧分支**；继续对话会在该节点下长出新枝。
- **`add_summary_cache()`**：追加 `CompactionEntry` 并推进 `compaction_floor`，**不移动 `current_id`**。

### 6.2 并发写入与崩溃恢复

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
- **`rolling`** 以固定字符比例估算请求，首次超阈值后，近期窗口起点每次前移都会更新摘要。
- **`epoch`** 按实际用量校准估算，优先把长工具输出替换为文件预览，仍超阈值时才尝试更新摘要。

[固定轨迹回放](../eval/replay-results.md) 中，`epoch` 相比 `rolling` 的估算总 token 减少了 5.93%，公共前缀增加了 4.74 个百分点。回放固定了模型决策，也没有供应商缓存用量，无法据此推断在线任务成功率或缓存命中率。

---

## 8. 端到端走查与离线动手实验

### 8.1 逐帧走查 `docs/examples/trace_tool_flow.py`

运行 `uv run --locked --offline python -X utf8 docs/examples/trace_tool_flow.py` 后，可以对照输出观察一次 2 轮工具调用的完整生命周期：

1. **HTTP Mock 拦截**：脚本用 `httpx.MockTransport` 替换了 `AsyncOpenAI` 的底层传输层，使真实的 `OpenAIProvider` 和 `StreamAccumulator` 全链路跑通而无需联网。
2. **第 1 轮（工具调用生成）**：
   - `HTTP request 1` 携带 `system`、`user("37 乘以 19 等于多少？")` 以及 `multiply` 和 `execute_plan` 的 JSON Schema。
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
| **实验 1** | 验证工具片段聚合、流式终态与取消行为 | `uv run --locked --offline pytest -v tests/test_stream.py` |
| **实验 2** | 观察依赖调度、计划与跨 Agent 锁 | `uv run --locked --offline pytest -v tests/core/test_scheduler.py tests/core/test_model_plan.py tests/core/test_workspace_locks.py` |
| **实验 3** | 体验 JSONL 分支 `rewind`、`fork` 与乐观锁冲突 | `uv run --locked --offline pytest -v tests/core/test_session.py` |
| **实验 4** | 观察双层循环、Hooks、压缩与历史自愈 | `uv run --locked --offline pytest -v tests/core/test_agent_runtime.py` |
| **实验 5** | 动手改造练习（基于 `tests/core/fakes.py`） | 尝试编写一个最小脚本：用 `FakeLLM` 模拟先返回 `tool_calls`、挂载一个 `ToolCallHook` 阻断该工具，观察主循环如何合成错误 `tool` 消息并进入下一轮。 |

---

## 9. 核心不变式速查与自测思考题

### 9.1 改代码前必查的 6 条不变式

1. **工具门控**：只有 `metadata.stop_reason == "tool_calls"` 才允许执行工具。
2. **工具配对**：每条 `assistant(tool_calls)` 后必须紧跟同 ID 的 `role="tool"` 消息（含异常、阻断、截断、取消）。
3. **非破坏视图**：`ContextManager.prepare()` 不得原地修改 `Agent.messages` 或破坏 `Session` 历史。
4. **会话锁与回滚**：所有写入走 `_edit()` 文件锁 + SHA-256 乐观锁，失败必须回滚内存状态；兼容读取 `.my_agent_core/`。
5. **凭据与扩展安全**：密钥用 `SecretStr`；Google OAuth 禁止发往官方端点；`ExtensionManager` 绝不自动加载默认目录。
6. **流式异常与取消**　普通请求异常和协作式取消通过 `StreamErrorEvent` 交付，外部任务取消仍可向外传播。

### 9.2 离线自测思考题（合上源码试着回答）

1. **为什么 `StreamAccumulator` 在收到工具调用块时不立即发射 `ToolCallDoneEvent`，而要等到流结束？**
   > 参考要点：如果流在中途断线、超时、被取消或因 `length` 截断，参数可能是残缺的；等到流无错关闭且确认 `stop_reason == "tool_calls"` 后再发射，能保证下游看到的工具调用都是完整且经终态确认的。

2. **如果模型已经输出了一半正文（`TextDeltaEvent`），随后网络断开，`AutoRetryPolicy` 会重试吗？为什么？**
   > 参考要点：不会。重试条件要求 `not has_emitted_output`，否则已推送给前端/调用方的半截文本会与重试后的新输出拼在一起导致内容重复错乱。

3. **`steer()` 和 `follow_up()` 的触发时机有什么本质区别？**
   > 参考要点：`steer()` 在轮次结束且还有额度时取出，下一轮前注入（用于轮间实时纠偏）；`follow_up()` 在内层循环自然结束后由外层循环拉起（用于宏任务接力，如后台进程完成通知）。

4. **为什么同步写工具超时后，即使被注销并重新注册同名工具，仍然可能被拒绝执行？**
   > 参考要点：Python 无法强杀线程池中的同步函数。`WorkspaceLockManager` 追踪未退出线程占用的资源，在工作线程退出前阻止与其冲突的调用，避免底层状态竞争。

5. **`repair_tool_history()` 为什么要分三阶段，专门设计 Phase 1“预留就近配对”？**
   > 参考要点：如果历史中出现重复的 `tool_call_id`（例如异常重试或手工拼接历史），直接贪心匹配可能导致前面的未配对调用抢走后面已经正常就近配对的结果。Phase 1 先锁定所有合法就近配对，再让 Phase 2 处理剩余孤立调用。

6. **为什么要复用已有摘要？如何验证缓存效果？**
   > 摘要不变时，相邻请求可以共享更长的前缀。回放可以比较前缀长度。要判断缓存是否命中，还需检查在线请求返回的 `cache_read_tokens` 和 `prompt_tokens`。

7. **`Session.rewind(entry_id)` 会删除被回退掉的旧消息吗？它受什么边界限制？**
   > 参考要点：不会删除。JSONL 会话是只追加分支树，`rewind` 只是把 `current_id` 指针移回历史节点，新对话会在其下长出新分支。受 `compaction_floor` 限制，不能回退到已确认压缩底线之前的节点。

8. **为什么 `MemoryStore` 在 `Agent` 启动时要“冻结” `MEMORY.md`/`USER.md` 快照注入提示词，而不是每轮动态重新读取文件内容拼入 `system_prompt`？**
   > 参考要点：如果工具在对话中途修改了记忆文件且每轮动态改写 `system_prompt`，会导致整条会话最前端的系统提示发生变化，瞬间击穿 Provider 的 Prompt Cache。启动冻结快照既能让模型看到已有记忆，又能维持本轮会话前缀稳定。
