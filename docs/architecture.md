# 架构与数据流

本文档说明 Agent Lab 的整体分层架构，以及一次用户输入如何经过 Hooks、上下文视图、LLM 流式适配器、工具调度器和 JSONL 会话持久化，最终形成完整回复与可恢复的历史记录。

## 1. 整体分层架构

Web v0.2 由 `Projects` 校验服务端授权范围与目录身份，每个项目独立装配 `WebAgentService`。工作台取得完整目标快照后切换视图，旧 SSE 连接仅退订。项目内继续通过会话 ID 定位运行态，审批在对应项目内解析。

`WebModels` 将模型元数据与最近项目分别存放在 `~/.agent-lab/web/<启动项目ID>/models.json` 和 `projects.json`。环境变量与临时密钥不会写入文件，Windows 可选 DPAPI 密文。模型连接按需建立，聊天和摘要启动时固定配置，任务上下文在多轮推理期间保持同一客户端。历史只记录模型名。测试连接有独立的最小请求，不读取会话。

Agent Lab 的应用层和评测框架共用 Agent 运行时。下图展示各层的调用关系。

```mermaid
flowchart TD
    App["应用层 (CLI / Web / core.main / eval / 自定义应用)"] --> Agent["core.agent.Agent"]

    subgraph Core["core 运行时层"]
        Agent --> Hooks["HookRegistry (5 大拦截点)"]
        Agent --> Eco["AgentEcosystem (Plugins / Skills / Subagents / Memory / TaskStore)"]
        Agent --> Ext["ExtensionManager (Python 扩展)"]
        Agent --> Loop["core.loop.run_agent_loop (双层循环 + 重试)"]
        Loop --> Queue["MessageQueue (steer / follow_up) & BackgroundRunner"]
        Loop --> Ctx["ContextManager & tool_history (非破坏性压缩与修复)"]
        Loop --> Reg["ToolRegistry & Tool (@tool / 并发与串行调度)"]
        Agent --> Sess["core.session.Session (JSONL 分支树 + 乐观锁 + Assets)"]
        Agent --> Bridge["ContextSessionBridge"]
        Bridge -.-> Ctx
        Bridge -.-> Sess
    end

    subgraph LLM["llm 适配层"]
        Facade["llm.client.LLM (统一门面)"] --> Registry["PROVIDER_REGISTRY"]
        Registry --> OpenAI["OpenAIProvider"]
        Registry --> DeepSeek["DeepSeekProvider"]
        OpenAI --> Wire["_chat_completions.message_to_wire"]
        DeepSeek --> Wire
        OpenAI --> StreamAcc["StreamAccumulator (Never-Throw 事件流)"]
        DeepSeek --> StreamAcc
        OpenAI --> Creds["CredentialManager & llm.auth (AuthManager / OAuth)"]
        DeepSeek --> Creds
    end

    Loop --> Facade
```

各层职责边界：
- **`llm` 层**：负责模型配置、统一消息/内容模型、OpenAI 与 DeepSeek 的 Chat Completions 协议转换、流式事件聚合以及凭据/OAuth 管理。该层无会话状态，也不感知 Agent 循环。
- **`core` 层**：负责 Agent 生命周期、事件广播、Hook 拦截、ReAct + Steer + Follow-up 双层调度、工具校验与执行、上下文预算与摘要压缩、JSONL 会话树持久化，以及插件/技能/子代理/记忆/任务看板生态。
- **`agent_lab` 与 `web` 层**：编码助手产品层，包含工作区文件/检索/Shell 工具集（`agent_lab.tools`）、审批门禁（`agent_lab.approval`）、交互式 CLI（`agent_lab.cli`）、按 `session_id` 隔离运行态的 FastAPI/SSE 后端（`agent_lab.web`）以及对应的 React 前端（`web/`）。
- **`eval` 层**：基于 `Agent.prompt_stream()` 驱动 τ-bench Retail 基准回放与在线消融评测，对比 `full` / `rolling` / `epoch` 三种上下文策略。

---

## 2. 一次输入的端到端数据流

调用 `async for event in agent.prompt_stream(user_input)` 时，系统按如下时序执行：

```mermaid
sequenceDiagram
    participant App as 调用方 / 订阅者
    participant Agent as core.agent.Agent
    participant Hooks as HookRegistry
    participant Loop as core.loop
    participant Ctx as ContextManager
    participant LLM as llm.client.LLM
    participant Tools as ToolRegistry
    participant Sess as core.session.Session

    App->>Agent: prompt_stream(user_input)
    Agent->>Agent: initialize() 延迟加载扩展
    Agent->>Hooks: UserInputHook (可改写或阻断)
    Agent->>Sess: 同步完整分支历史 + clean_provider_context()
    Agent->>Hooks: AgentStartHook (可临时改写 system_prompt 或阻断)
    Agent->>Loop: run_agent_loop(...)
    Loop-->>App: AgentStart, MessageStart/End (user)

    loop 外层循环 (Follow-up) / 内层循环 (ReAct + Steer)
        Loop-->>App: TurnStart(iteration)
        Loop->>Ctx: prepare(messages) -> 请求视图
        opt 触发压缩
            Loop-->>Agent: ContextCompacted
            Agent->>Sess: ContextSessionBridge.write_compaction()
            Agent-->>App: ContextCompacted
        end
        Loop->>Hooks: BeforeModelCallHook (可替换视图或阻断)
        Loop->>LLM: astream_events(view, tools, signal)
        LLM-->>Loop: StreamStart / Delta / ToolCallDone / StreamDone
        Loop-->>App: MessageStart / MessageUpdate* (assistant)
        Loop-->>Agent: MessageEnd (assistant)
        Agent->>Sess: add_message(assistant) 保存完整消息
        Agent-->>App: MessageEnd (assistant)
        Loop->>Ctx: record_usage(usage)

        alt metadata.stop_reason == "tool_calls"
            Loop-->>App: ToolExecutionStart (按序 Preflight)
            Loop->>Hooks: ToolCallHook (审查/阻断)
            Loop->>Tools: execute_batch(calls, signal, on_update)
            Tools-->>App: ToolExecutionUpdate*
            Loop->>Hooks: ToolResultHook (改写结果/错误态/terminate)
            Loop-->>App: ToolExecutionEnd, MessageStart (tool)
            Loop-->>Agent: MessageEnd (tool)
            Agent->>Sess: add_message(tool)
            Agent-->>App: MessageEnd (tool)
        end
        Loop-->>App: TurnEnd
    end

    Loop-->>App: AgentEnd(final_text, iterations, stop_reason)
```

> `await agent.run(user_input)` 是对 `prompt_stream()` 的薄封装：正常结束返回 `final_text`；`cancelled` 返回 `"(cancelled)"`；`blocked` 返回 `final_text or "(blocked)"`；`error` 或 `max_turns` 抛出 `RuntimeError`。

---

## 3. 主循环、重试与截断保护

`core/loop/runner.py` 采用**双层循环**结构：

1. **内层循环（微观 ReAct + Steer）**：只要上一轮触发了有效工具调用（`has_more_tools`）或存在待注入的 `pending_messages`（来自初始输入、工具执行后的 `steer()` 插话或截断续写提示），就继续下一模型轮次，直到达到 `max_turns`（默认 `32`）、命中终止信号或某工具返回 `terminate=True`。
2. **外层循环（宏观 Follow-up）**：内层循环自然结束后，若尚未达到 `max_turns` 且 `MessageQueue` 中有通过 `follow_up()` 排队的后续任务（例如 `BackgroundRunner` 投递的 `<task_notification>`），则按 `followup_mode`（`"one-at-a-time"` 或 `"all"`）取出并重启内层循环。

### 3.1 工具执行判定与异常配对

- 模型流通过 `StreamAccumulator`（`llm/stream.py`）聚合成完整的 `assistant` `Message`，并将归一化终态写入 `metadata["stop_reason"]`。
- **仅当 `metadata["stop_reason"] == "tool_calls"`** 时，主循环才会执行 `metadata["tool_calls"]`。
- **异常与中断配对保证**：
  - 若模型以 `cancelled` / `refusal` / `content_filter` / `error` 提前结束但助手消息中仍残留 `tool_calls`，主循环调用 `_synthesize_interrupted_tool_calls()` 为每个 `tool_call.id` 合成错误 `role="tool"` 消息并落盘，避免下轮请求因孤立 `tool_call_id` 被 Provider 拒绝。
  - 若模型因 `length` 截断且携带 `tool_calls`，不会执行残缺工具，而是生成报错 `role="tool"` 引导模型重发完整参数。
  - 若模型因 `length` 截断且无 `tool_calls`，主循环最多自动注入 `3` 次续写提示（`MAX_LENGTH_CONTINUATIONS = 3`）。

### 3.2 自动重试（`core/retry.py`）

单轮模型调用发生异常时，仅在同时满足以下条件时触发自动重试：
1. 未收到用户取消信号；
2. 尚未向下游发射任何流式输出（`not has_emitted_output`），避免重复输出半截文本；
3. `AutoRetryPolicy.is_retryable(exc)` 为真（对 401/403/400/配额耗尽等立即 Fail-Fast，对 429/5xx/连接超时等可重试）；
4. 重试次数未超过 `max_retries`（默认 `3`）。

重试延迟优先尊重响应头 `retry-after-ms` / `retry-after`，否则采用指数退避（`base_delay_ms * 2^(attempt-1)` + 抖动，封顶 `max_delay_ms`），期间通过 `CancellationToken` 回调实现零延迟取消唤醒，并发射 `AutoRetryStart` / `AutoRetryEnd` 事件。

---

## 4. 工具调度与历史拓扑自愈

### 4.1 并发与串行批处理（`core/registry.py` & `core/tools/core.py`）

- 批次内**所有**工具均已注册且 `is_parallel_safe == True` 时，`ToolRegistry.execute_batch` 使用 `asyncio.gather` 并发执行，任一取消或异常时收敛所有未完成任务。
- 只要批次中包含任一未知工具或 `is_parallel_safe == False` 的工具，**整批严格按模型输出顺序串行执行**，并在每步前检查取消状态。
- 同步工具运行在线程池（`run_in_executor`）中。若同步写工具因超时或取消脱离当前轮次但工作线程仍在后台运行，`Tool` 与 `ToolRegistry._unfinished_writes` 会持续追踪该未完成工作线程，在线程退出前作为注册表级写屏障阻止后续工具调用（哪怕原工具已被注销或替换），防止并发读写破坏共享状态。

### 4.2 历史清洗与三阶段修复（`core/tool_history.py`）

每次构造模型请求视图前，均会经过 `clean_provider_context(messages)`：
1. 过滤掉无内容、无 `tool_calls` 且 `stop_reason` 为 `error` / `aborted` / `cancelled` 的空失败助手消息；
2. 执行三阶段状态机 `repair_tool_history()`：
   - **Phase 1**：保留紧邻 `assistant(tool_calls)` 之后且 `tool_call_id` 匹配的就近配对；
   - **Phase 2**：为未配对调用查找后续真实结果（优先非中断占位结果），仍缺失则合成 `"Tool call interrupted by user"` 错误 `tool` 消息；
   - **Phase 3**：将配对结果紧跟对应 `assistant` 之后保序重排，丢弃孤儿与重复的 `tool` 消息。

---

## 5. 非破坏性上下文压缩管线

`core.context` 对外提供 `ContextManager`。`prepare(messages)` 返回新的请求列表，压缩不改写 `Agent.messages` 或会话中的原始消息。默认策略按以下顺序构造视图。

| 步骤 | 模块 | 规则 |
| --- | --- | --- |
| 恢复前缀 | [cache.py](../src/core/context/cache.py) | 拼接当前 system 消息、旧摘要、保留尾部和新增消息。先在 `covered_count` 处匹配完整尾部，偏移时选择最近的完整匹配。工具预览无法与原文逐字匹配时沿用记录的边界 |
| 估算用量 | [budget.py](../src/core/context/budget.py) | 默认按序列化字符数除以 4 估算，忽略图片 Base64，每张图另计 4,800 字符。用上轮 `prompt_tokens` 校准后，比例限制在每字符 0.1 至 2.5 个 token。缓存命中量已含在 `prompt_tokens` 中 |
| 缩短工具输出 | [storage.py](../src/core/context/storage.py) | 估算超过预算的 80% 时，将超过 20,000 字符的纯文本工具结果按 SHA-256 写入 `<session_dir>/tool-results/<session_filename>/`。视图保留路径和前 2,000 字符。写入失败时保留原文 |
| 选择切点 | [manager.py](../src/core/context/manager.py) 和 `budget.py` | 仍超阈值时，从完整历史末尾向前保留近期消息。默认窗口为 `min(20_000, max(1_000, budget // 4))`。切点回退到完整工具调用组的开头，只有边界前进时才生成增量摘要 |
| 生成摘要 | [summary.py](../src/core/context/summary.py) | 用 `llm.achat(..., tools=[])` 处理上次摘要和本次移出的消息。图片用 `[image]` 代替。剥离 `<analysis>` 后提取摘要正文，再补充读写文件清单 |

例如，第一次压缩保留了最近两条消息。下次压缩若只移出其中一条，摘要模型会收到上次的摘要和这一条消息。其余消息继续保留在请求尾部。未找到合法切点、摘要调用异常或正文为空时，自动压缩沿用当前视图。预算是触发阈值，无法保证每次都能压到阈值以下。

### 手动压缩和持久化

`Agent.compact(instructions)` 不检查预算，直接从完整历史重新生成摘要。找不到合适切点时会摘要全部非 system 消息。没有可摘要的消息或生成失败时保留旧缓存，不产生新的压缩事件。

自动和手动压缩都由 `Agent._publish()` 调用 `ContextSessionBridge.write_compaction()`。写入成功后，Agent 清除 `pending_compaction`，再通知订阅者。恢复会话时从当前叶子向根查找最近的缓存。同一节点有多份摘要时使用最后追加的一份。

---

## 6. JSONL 会话树与乐观锁持久化

`core/session/` 将会话建模为带父子指针的 DAG（`SessionTree`），序列化为每行一条 JSON 对象的 JSONL 文件：

- **文件格式**：首行为 `SessionInfoEntry`（兼容 `SessionHeaderEntry`），记录 `current_id`、`root_id`、`compaction_floor` 等会话元数据；后续每行为带 `id` 和 `parent_id` 的多态 `SessionEntry`。
- **分支与回退**：`rewind(entry_id)` 仅移动 `current_id` 指针（不可早于 `compaction_floor`）并追加一条 `LeafEntry`，不删除原有分支；`add_summary_cache()` 追加 `CompactionEntry` 并更新 `compaction_floor`，不改变 `current_id`。
- **增量追加与崩溃安全**：
  - `Session.load()` 计算文件全文 SHA-256 存入 `_revision`（新建会话为 `None`）。
  - 每次写操作通过 `_edit()` 获取 `.{name}.lock` 跨进程文件锁并校验磁盘当前 SHA-256 与 `_revision` 一致（否则抛出 `SessionConflictError`）：常规 `add_message()`、`add_summary_cache()`、`rewind()` 与普通 `append_entry()` 先在内存序列化再以 `O(1)` 方式 `O_APPEND` 追加至文件末尾并 `fsync`；新建文件、`save()` 与 `reset()` 则写入同目录临时文件、`fsync` 并原子 `os.replace`（含 Windows 瞬态权限冲突重试）；中途失败完整回滚内存状态。
  - 加载时允许容忍崩溃导致的撕裂尾行，但非尾行损坏会抛出 `ValueError`。
  - `SessionStore.delete()` 删除 `.jsonl` 时同步清理 `.lock`、`tool-results/<filename>/` 及归属该会话的 `subagents/` 子代理会话。
- **图片 Assets**：消息中的 Base64 图片在落盘时按内容 SHA-256 存入 `<session_dir>/images/<sha256>.<ext>`，JSONL 中仅保留 `asset_path` 与尺寸/摘要元数据；读取与 `fork` 时透明水合回 Base64。
- **目录约定**：新会话默认写入 `<workspace>/.agent-lab/sessions/`；`SessionStore` 同时读取 `<workspace>/.my_agent_core/sessions/`，确保旧版会话可无缝打开、分叉与删除。

---

## 7. 扩展生态装配

构造 `Agent` 时，`AgentEcosystem.from_workspace()`（`core/ecosystem.py`）统一协调各类扩展，并将只读说明段落注入基础 `system_prompt`：

1. **Plugins（`PluginManager`）**：默认扫描 `<workspace>/.agents/plugins`，兼容 Claude Code 插件清单结构（`.claude-plugin/plugin.json` 等），提取插件携带的技能与子代理目录。
2. **Skills（`SkillManager`）**：扫描 `<workspace>/.agents/skills` 与插件技能目录中的 `SKILL.md`，以 `<available_skills>` 注入提示词，支持 `agent.invoke_skill()` 按名调用。
3. **Subagents（`SubagentManager` & `SubagentTaskManager`）**：扫描 `<workspace>/.agents/agents` 与插件代理目录中的 `*.md`，注册内置 `task` 工具。子代理在隔离的 `subagents/agent-<id>-<uuid>.jsonl` 会话中运行，使用 `AgentEcosystem.empty()` 隔离生态并过滤掉 `task`/`memory`/`todo` 工具，自动继承父 Agent 的 `ToolCallHook`/`ToolResultHook` 安全门禁与重试策略，取消信号与父 Agent 联动。
4. **Memory（`MemoryStore`）**：当显式传入 `memory_dir` 或 `.agent-lab/memory`（兼容 `.my_agent_core/memory`）已存在时启用，启动时冻结 `MEMORY.md`/`USER.md` 快照注入 `<MEMORY_CONTEXT>` 并注册 `memory` 工具。
5. **TaskStore（`TaskStore` & `TaskGuardHook`）**：当显式传入 `task_store` 或 `.agent-lab/tasks.json` 已存在时启用，注册 `todo` 工具，并通过 `TaskGuardHook` 在无工具调用结束轮次时提醒尚未完成的 `in_progress` 任务。
6. **Extensions（`ExtensionManager`）**：**不自动探测默认目录**，仅在显式传入 `extension_dirs` 时于首次 `initialize()` 加载其中的 Python 扩展，通过 `ExtensionAPI` 注册事件监听、Hooks、工具与命令。
