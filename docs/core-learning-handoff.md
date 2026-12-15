# Agent Lab · Core 学习会话交接

截至 2026-12-15。本文是可独立阅读的教学上下文摘要，保留了学习目标、实际答题表现、源码证据和续讲位置。原始逐字聊天记录未附在内。

## 给接手 Agent 的指令

请用中文继续带我学习 Agent Lab 的 Python `src/core`，目标是应对 AI Agent 开发实习面试。**直接从第二章 2.4「流式响应与异步生成器转发」开始**，用下面的乘法案例衔接 2.3。不要重新制定学习计划或从第一章重讲。先讲一个具体问题，再结合源码、执行顺序、设计取舍、面试回答和自测。除非我要求，否则学习过程中无需改项目代码。

我喜欢自己先想、再对答案，曾明确说不想打很多字。自测请直接附折叠答案，或把答案集中放在题目后面，不用每次等我提交答案才能继续。遇到 Python 难点可单独拆解。适时整理独立 Markdown 复习笔记。不要把已讲解等同于已掌握，也不要替我声称项目中的功能都是我亲自实现的。

## 当前断点和下一课

上一课刚讲完事件体系。最后留下的问题是 **工具调用参数也会流式返回，为什么不能收到部分参数就执行？完整调用如何组装？**

建议以这段教学示例开场。它用来说明参数拼接，并非抓包原文。

~~~text
同一次 multiply 调用的 arguments 分片
第 1 片   {"a":37,
第 2 片   "b":19}
拼接后    {"a":37,"b":19}
~~~

请带我从以下几个位置逐步追踪。重点区分参数拼接完成、单个 ToolCallDoneEvent、整条助手消息结束、运行时决定执行工具这几个时点。

1. [LLM 流式聚合](../src/llm/stream.py) 和 [LLM 事件](../src/llm/events.py)。从 StreamAccumulator 追到供应商适配代码，核实调用索引、ID、参数片段如何关联，JSON 在哪里解析，多个调用交错、非法参数或流中断如何处理。
2. [模型轮次](../src/core/loop/model_turn.py)。讲清 TextDeltaEvent、ThinkingDeltaEvent、ToolCallDoneEvent 如何变成 MessageUpdate，StreamDoneEvent 如何对应完整消息，以及 async for 和 yield 如何转发。
3. [调度循环](../src/core/loop/runner.py) 与 [工具执行](../src/core/loop/tool_turn.py)。以完整助手消息的 metadata.stop_reason == "tool_calls" 作为正常工具轮次判断，再检查参数、权限和取消等条件。不要仅凭看到 tool_calls 或 JSON 可解析就执行。解释截断分支和补齐结果的原因。
4. [Agent 入口](../src/core/agent.py)。追踪 prompt_stream 如何向上层暴露事件，以及 run 如何消费完整事件流。2.5 再串起整个生命周期，接着进入第三章。

以上是下一课要核实的阅读路线。若接手环境无仓库，可先用本文案例讲概念，明确哪些是示意，避免编造项目实现。若有仓库，请先读 AGENTS.md 和当前源码，工作区可能有未提交改动，保留已有内容。

## 学习目标和进度

目标是能脱离源码介绍架构、定位关键实现、手写简化 Agent Loop，并回答异常恢复、成本、并发和设计取舍的追问。

| 章节 | 已经讲到哪里 |
|---|---|
| 01 整体架构 | 已讲并答题。LLM 决策、运行时调度、工具执行、上下文、会话、终态与最大轮次 |
| 02.1 消息结构 | 已讲。多工具场景的消息计数经纠正后答对 |
| 02.2 Protocol | 已讲并答题。补讲了同步生成器、协程、异步生成器、事件循环、gather |
| 02.3 Event | 已讲。看过 Event 基类、14 种事件、一次真实的模拟运行轨迹，尚未独立答题验证 |
| 02.4–02.5 | 下一课讲流式转发，再完整走读事件生命周期 |
| 03–07 | Agent 生命周期、Loop 调度、模型轮次、Function Calling 与工具执行、工具历史和异常恢复 |
| 08–10 | 上下文管理与压缩、会话持久化和分支、取消重试及消息队列 |
| 11–14 | Hooks 与插件、Memory 和 Skills、SubAgent 与后台任务、项目复盘和模拟面试 |

## 我的答题记录与薄弱点

- 能解释 Core 的职责、同名多次调用需要 ID、独立查询可以并发，以及依赖关系或写冲突会限制并发。能提出最大轮次、连续失败限制和错误反馈。后两项的具体策略要区分项目现状与优化建议。
- 曾把会话历史叫作消息队列。已纠正为 Session 维护可恢复的完整分支，Context 组织当前模型请求，可压缩或修复，MessageQueue 管理运行中的 steering 和 follow-up。系统提示和用户消息可以在同一次请求中分属不同角色。
- 曾误算三座城市的工具调用。已能答对第一轮 2 个调用、第二轮 3 个调用、第三轮总结，共 3 个模型轮次、5 次工具执行、9 条消息。顺序为 user → assistant → tool × 2 → assistant → tool × 3 → assistant。前提是全部正常，无额外消息，不计请求中另加的 system。工具失败或中断也要保留同 ID 的结果，结果数不等于成功数。
- 理解 Protocol 的解耦和测试价值。曾误以为协议自动校验客户端。静态检查关注签名，runtime_checkable 的 isinstance 主要查成员存在性，不严格核对签名。上层仍可以标注抽象协议类型。
- **异步是最需要回访的薄弱点。** 曾把协程函数调用结果答成 int、异步生成器说成线程安全对象、把 async for 写成 await for，并以为 await 异步生成器会拿到第一项。已讲过正确用法，用户直接看了答案，尚未独立验证。可以在 2.4 中用两行代码做快速回忆。

## 已经建立的代码理解

- 对含 return、没有 yield 的 async def，调用得到协程对象，await 后取得结果。含 yield 的 async def 调用得到异步生成器，使用 async for 或 await anext(g)。依次 await 通常串行，gather 可以并发，返回结果按传参顺序排列。异步不保证线程安全。
- LLMProtocol 的 achat 等待完整 Response，achat_stream 直接提供 AsyncIterator[StreamChunk]。协议里的普通 def 声明可由含 yield 的 async def 实现。读取真实调用路径时注意区分 LLM 层 StreamEvent 和 Core 层 Event。
- 教学版 prompt_stream 逐个 yield 文本，run 拼接字符串。真实 Agent.prompt_stream 产生 Event，Agent.run 消费至流结束，捕获 AgentEnd，等 finally 清理后按终态返回或抛错。
- [Core 事件定义](../src/core/events.py) 使用 frozen dataclass。timestamp 由 field(init=False) 和 __post_init__ 中的 object.__setattr__ 注入。冻结是浅层的，嵌套列表或字典仍可能变动。default_factory=list 为不同实例生成独立列表。
- Agent 是一次运行，Turn 是一轮调度，Message 是消息，ToolExecution 是工具执行过程。MessageUpdate.message 表示当前消息状态，chunk 表示增量。增量也可能带推理或工具信息。UI 逐段追加文本时避免重复追加累计内容。
- Event 用于通知事实，Hook 可以参与审批与拦截。异步生成器不会自动广播给多个订阅者。工具的 is_error 和 terminate 是独立概念。

## 已验证的案例

仓库位于 Windows 的 `C:\code\agent-lab`。上一位 Agent 使用 [模拟工具示例](examples/trace_tool_flow.py) 跑过「37 乘以 19 等于多少？」。模拟响应和临时会话，无需真实 API Key。默认输出只打印部分事件，下面是额外跟踪每个事件类型得到的顺序。

~~~text
AgentStart
  MessageStart → MessageEnd                                  user
  TurnStart(1)
    MessageStart → MessageUpdate → MessageEnd                assistant 请求 multiply
    ToolExecutionStart → ToolExecutionEnd                    结果 703
    MessageStart → MessageEnd                                tool
  TurnEnd
  TurnStart(2)
    MessageStart → MessageUpdate × 2 → MessageEnd            assistant 最终回答
  TurnEnd
AgentEnd
~~~

本例 1 次用户输入、2 次模型请求、1 次工具执行、4 条会话消息、19 个 Core 事件。调用 ID 为 call-multiply。两条助手消息的 stop_reason 依次为 tool_calls、completed，AgentEnd 的 stop_reason 是 end_turn，iterations 为 2。事件总数随分片、重试和工具进度变化。

在仓库根目录可运行以下任一命令。

~~~powershell
uv run --locked --offline python -X utf8 docs/examples/trace_tool_flow.py
.\.venv\Scripts\python.exe -X utf8 docs/examples/trace_tool_flow.py
~~~

## 已有资料

- [第一份复习笔记](core-interview-review-01.md) 覆盖第一章、2.1、2.2 和异步编程，附可运行的简化 Agent 和自测答案。该笔记的代码已跑过。2.3 尚未另存为复习笔记。
- [仓库指南](../AGENTS.md) · [架构与数据流](architecture.md) · [模块参考](module-reference.md) · [开发指南](development.md)
