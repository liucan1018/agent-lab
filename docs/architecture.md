# 架构与数据流

从 [离线追踪示例](examples/trace_tool_flow.py) 出发，本文说明一条输入如何变成模型请求、工具调用和可恢复的会话记录。字段和返回值见 [接口参考](module-reference.md)，修改入口和测试见 [开发指南](development.md)。

## 1. 整体分层架构

CLI、[Web 工作台](#web-runtime)、演示和评测共用 `core.agent.Agent`。运行时负责调度，`llm` 负责协议转换。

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
        Loop --> Reg["ToolRegistry / Tool"]
        Reg --> Scheduler["core.scheduler (依赖图与工作区锁)"]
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
        OpenAI --> StreamAcc["StreamAccumulator (片段聚合与终态)"]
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

下图展示 `agent.prompt_stream(user_input)` 正常完成一次普通工具调用的顺序。为便于阅读，省略部分事件转发。`Agent._publish()` 先处理持久化，再通知订阅者，最后由生成器将事件交给调用方。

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
    Loop-->>App: AgentStart, MessageStart (user)
    Loop-->>Agent: MessageEnd (user)
    Agent->>Sess: add_message(user)
    Agent-->>App: MessageEnd (user)

    loop 外层循环 (Follow-up) / 内层循环 (ReAct + Steer)
        Loop-->>App: TurnStart(iteration)
        Loop->>Ctx: prepare(messages)
        Loop->>Loop: clean_provider_context(view)
        opt 触发压缩
            Loop-->>Agent: ContextCompacted
            Agent->>Sess: ContextSessionBridge.write_compaction()
            Agent-->>App: ContextCompacted
        end
        Loop->>Hooks: BeforeModelCallHook (可替换视图或阻断)
        Loop->>LLM: astream_events(view, tools=schemas, signal=signal)
        LLM-->>Loop: StreamStart / Delta / ToolCallDone / StreamDone
        Loop-->>App: MessageStart / MessageUpdate* (assistant)
        opt 返回了用量
            Loop->>Ctx: record_usage(usage)
        end
        Loop-->>Agent: MessageEnd (assistant)
        Agent->>Sess: add_message(assistant) 保存完整消息
        Agent-->>App: MessageEnd (assistant)

        opt metadata.stop_reason == "tool_calls"
            Loop-->>App: ToolExecutionStart (按调用顺序)
            Loop->>Hooks: ToolCallHook (审查/阻断)
            Loop->>Tools: execute_batch(calls, signal=signal)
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

`MessageUpdate` 用于展示增量。`MessageEnd` 到达时，Agent 保存用户、助手和工具消息，跳过系统消息以及没有工具调用的已取消助手消息。只需要最终文本时，`await agent.run(user_input)` 会消费完整事件流，再根据 [AgentEnd.stop_reason](module-reference.md#agent-end) 返回或抛错。

---

## 3. 主循环、重试与截断保护

[runner.py](../src/core/loop/runner.py) 在同一次运行中维护两层循环，共用 `max_turns`（默认 32）。计数按模型轮次递增，单轮请求的重试不另计轮次。

1. **内层循环**在工具结果写入后继续请求模型。返回 `terminate=True` 的结果会停止工具驱动的续轮。普通轮次结束且仍有轮次额度时，循环检查 `steer()` 队列，即使本轮只有文本回复，也能在下一轮接收补充要求。
2. **外层循环**在内层自然结束且仍有额度时检查 `follow_up()` 队列。后台进程通知也可通过这条路径接入。两种队列默认每次取一条，设置对应的 `steering_mode` 或 `followup_mode` 为 `"all"` 可一次取完。

拒答、内容过滤、错误、阻断和取消会直接结束运行。仍需进入下一轮但已耗尽额度时返回 `max_turns`。

### 3.1 工具执行判定与异常配对

- OpenAI 和 DeepSeek 的 Provider 将每帧转换为 `StreamChunk`。工具调用通过 `tool_call_deltas` 逐段传递。结束标记和用量可以分帧到达，需读完整条流。
- `StreamAccumulator`（`llm/stream.py`）按索引缓存调用片段，实时发出 `ToolCallDeltaEvent`。源流正常结束后，聚合器解析参数、组装 `Response` 并转换成完整的助手消息，将归一化终态写入 `metadata["stop_reason"]`。
- [model_turn.py](../src/core/loop/model_turn.py) 将正文、推理和 `ToolCallDoneEvent` 转成 `MessageUpdate`。参数片段不会单独转发。流读取异常和协作式取消产生 `StreamErrorEvent`，未组装的片段不会写入调用列表。外部任务取消引发的 `asyncio.CancelledError` 可继续向外传播。
- **仅当完整助手消息的 `metadata["stop_reason"] == "tool_calls"` 时**，主循环才进入正常工具执行流程。每个调用还需通过参数检查和工具审批。`ToolExecutionStart` 在这些检查之前发出，截断分支也会发出该事件。
- **异常与中断配对保证**：
  - 若模型以 `cancelled` / `refusal` / `content_filter` / `error` 提前结束但助手消息中仍残留 `tool_calls`，主循环调用 `_synthesize_interrupted_tool_calls()` 为每个 `tool_call.id` 合成错误 `role="tool"` 消息并落盘，避免下轮请求因孤立 `tool_call_id` 被 Provider 拒绝。
  - 若模型因 `length` 截断且携带 `tool_calls`，不会执行残缺工具，而是生成报错 `role="tool"` 引导模型重发完整参数。
  - 若模型因 `length` 截断且无 `tool_calls`，主循环最多自动注入 `3` 次续写提示（`MAX_LENGTH_CONTINUATIONS = 3`）。

### 3.2 自动重试（`core/retry.py`）

单轮模型调用发生异常时，仅在同时满足以下条件时触发自动重试：
1. 未收到用户取消信号；
2. 尚未向调用方发出正文、推理或完整工具调用更新（`not has_emitted_output`）；
3. `AutoRetryPolicy.is_retryable(exc)` 为真（对 401/403/400/配额耗尽等立即 Fail-Fast，对 429/5xx/连接超时等可重试）；
4. 重试次数未超过 `max_retries`（默认 `3`）。

重试延迟优先尊重响应头 `retry-after-ms` / `retry-after`，否则采用指数退避（`base_delay_ms * 2^(attempt-1)` + 抖动，封顶 `max_delay_ms`），等待期间可由 `CancellationToken` 回调唤醒。每次退避前发出 `AutoRetryStart`，重试成功或最终失败时发出 `AutoRetryEnd`。

---

<a id="tool-scheduling"></a>

## 4. 工具调度与历史配对

### 4.1 并发与串行批处理（`core/registry.py` & `core/tools/core.py`）

- 每个 `ToolRegistry(max_concurrency=8)` 限制本地并发数。同一进程内，`Agent` 按 `session.workspace` 的规范路径自动共享 `WorkspaceLockManager`，支持不同事件循环上的不同 Agent。也可以向 Agent 或独立注册表传入同一个 `lock_manager`。独立注册表默认隔离。跨进程和外部编辑器不受此锁约束。
- `core/scheduler/resources.py` 定义冲突规则，批内 DAG 和跨 Agent 排队共用。读读兼容，路径相同或存在祖先关系且至少一方写入时互斥。冲突请求按到达顺序等待，其他文件可并行。完成后按输入顺序返回结果。取消批次会回收正在执行的任务。
- `read_file`、`write_file`、`edit_file` 声明单文件资源。自定义工具可用 `@tool(file_resource=lambda args: root / args["path"], is_parallel_safe=True)` 声明读取，写入省略 `is_parallel_safe`。解析器应为纯函数，返回实际目标的绝对 Path。涉及多个文件或其他共享状态时请保留工作区级保护。
- 无文件声明、路径解析失败、多硬链接文件和 Web 检查点写入均使用工作区级锁。目录搜索等并行安全工具共享读取，Shell 和未知写操作独占。内置 `task` 仅独占父注册表，子 Agent 在实际调用工具时申请同一工作区的锁。
- Python 调用方可用 `await registry.execute_batch(calls, requires={2: [0, 1]})` 要求第三项仅在前两项均成功后执行。依赖使用从零开始的批内下标，失败会沿显式依赖传播。越界或循环依赖会在派发前为整批返回错误。普通模型工具批次自动推断资源顺序，模型还可通过 `execute_plan` 声明成功依赖和结果引用。
- 同步工具取消或超时后，管理器跟踪仍在执行的线程，直到其真正退出。所有共享此管理器的 Agent 都会拒绝与该线程冲突的调用，即使原工具被注销或替换。未声明文件的写工具仍触发全局写屏障。

#### 模型执行计划（`core/scheduler/model_plan.py`）

主循环向模型提供 [execute_plan 工具协议](module-reference.md#execute_plan)。模型在一轮中单独发出一次计划调用。只有完整响应的 `stop_reason` 为 `tool_calls` 时，运行时才允许执行。

1. 外层计划先经过工具调用钩子。编译器检查计划结构、工具可用性、节点 ID、引用语法和依赖环。允许前向引用。按显式依赖和引用做稳定拓扑排序，多个就绪节点优先选择声明靠前的节点。
2. 在拓扑顺序上补充资源顺序边。含引用的节点在规划时按工作区读或写保守估计，可能减少并行度。资源顺序边只要求执行结束，`depends_on` 和 `$ref` 要求前置成功。
3. 执行器复用有界就绪队列。任一节点完成就检查后继。就绪节点先解析实际参数，再进入工具审批、改参、资源重算、锁申请和工具校验。节点审批串行进行，审批期间不持有计划级工作区锁。实际调用遵守当前注册表、只读模式、Web 检查点和共享锁。
4. 节点经过结果钩子后才向后继提供数据。节点失败时跳过依赖它成功的分支，其他分支可继续。取消会传递到执行中的工具，终止标记阻止后续节点启动。计划不提供事务回滚，已完成的写入可能保留。
5. 子节点事件使用 `外层调用ID:节点ID`。只有外层调用写入一对 assistant/tool 历史，工具结果为按声明顺序排列的 JSON 汇总。未派发的跳过节点可在汇总中查看。

依赖图在派发前确定，运行时动态解锁后继并填充参数。若任务需要模型理解上游内容、选择新工具或生成新的改动，请将结果交回下一轮模型调用。

### 4.2 历史清洗与三阶段修复（`core/tool_history.py`）

恢复当前分支时，Agent 先清洗一次历史。每个模型轮次在 `prepare()` 后、`BeforeModelCallHook` 前对请求视图再次调用 `clean_provider_context()`。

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
  - 每次写操作通过 `_edit()` 获取 `.{name}.lock` 跨进程文件锁并校验磁盘当前 SHA-256 与 `_revision` 一致（否则抛出 `SessionConflictError`）：常规 `add_message()`、`add_summary_cache()`、`rewind()` 与普通 `append_entry()` 只序列化新增条目，追加至文件末尾并 `fsync`。版本校验仍需读取整个文件。新建文件、`save()` 与 `reset()` 则写入同目录临时文件、`fsync` 并原子 `os.replace`（含 Windows 瞬态权限冲突重试）。写入失败时回滚内存状态。
  - 文件能按 UTF-8 解码时，加载器可以忽略最后一条无法解析的记录。文件头或中间条目损坏会抛出 `ValueError`。
  - `SessionStore.delete()` 删除 `.jsonl` 后尝试清理 `.lock`、`tool-results/<filename>/` 及归属该会话的 `subagents/` 子代理会话。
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

<a id="web-runtime"></a>

## 8. Web 工作台与会话事件流

### 项目、模型和运行态

[Projects](../src/agent_lab/web/projects.py) 校验授权根、目录身份和权限，为每个打开的项目装配独立的 [WebAgentService](../src/agent_lab/web/service.py)。服务按会话 ID 管理 Agent、任务、审批请求和事件流。切换项目只切换前端视图和订阅，旧任务仍在原工作区运行。同一会话不能同时运行两次对话，可写项目同一时间只能有一个 Agent 模式的写任务。

同一服务的项目共享 [WebModels](../src/agent_lab/web/models.py)。模型配置和最近项目分别存放在 `~/.agent-lab/web/<启动项目ID>/models.json` 和 `projects.json`。环境变量密钥与临时密钥不会写入配置文件，Windows 可选 DPAPI 加密存储。任务启动时确定模型客户端，切换配置影响后续任务。

### 从计划到撤销

- `ask` 和 `plan` 限制工作区工具，只允许浏览、搜索和读取。`plan` 还会生成带版本的计划，[PlanManager](../src/agent_lab/web/plans.py) 在执行前校验项目归属、版本和文件基线。工作台计划可跨请求修订，`execute_plan` 只调度当前模型轮次的工具。
- `agent` 按服务端策略审批文件操作和命令。[CheckpointManager](../src/agent_lab/web/checkpoints.py) 在受管文件首次写入前保存原件，按任务计算净差异。撤销时复核磁盘指纹，Shell 的副作用不在恢复范围内。
- [telemetry.py](../src/agent_lab/web/telemetry.py) 记录任务进度、补充要求的送达状态、后续任务队列和用量。Web 队列每项有独立任务 ID 和检查点。运行时的 `follow_up()` 则复用同一次 Agent 运行。
- [sessions_v04.py](../src/agent_lab/web/sessions_v04.py) 提供标题、搜索、导出和分支校验。会话分支与回退只改变对话历史，撤销工作区文件需使用任务检查点。

### 断线续传

[SessionEventStream](../src/agent_lab/web/event_stream.py) 为同一会话的所有订阅者保留最近 2,000 条事件。每个读者单独维护游标，任务结束时固定已有读者的结束序号，避免把下一项排队任务混入旧连接。

任务发生变化、客户端序号超过当前序号或落后于回放窗口时，服务端发送 `resync_required`。客户端重新读取消息快照，以 `event_seq` 续订。游标取最近一次 `message_end` 序号与窗口首条序号减一的较大值。已淘汰且尚未持久化的增量无法重放，完整消息以落盘后的快照为准。具体参数见 [Web API](module-reference.md#web-api)。
