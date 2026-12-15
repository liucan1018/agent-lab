# Agent Lab 实习面试学习笔记

**方向：Python 后端 / AI Agent 开发 · 2026-12-15 工作区版**

下文的实验使用模拟模型，运行步骤见 [离线实验](#lab)。项目已有能力、个人做过的工作、建议改进的方案，面试时要分别陈述。

> **先答再往下看**　模型吐出 `{"a":37,"b":19}`，这时 JSON 能解析。你会立刻执行乘法吗？如果把工具换成写文件，你还会做同样的选择吗？

| 你现在想练什么 | 入口 | 过关标准 |
|---|---|---|
| 接上次的异步课 | [01 流式组装](#stream) · [02 一次运行](#trace) | 能从碎片讲到第二次请求 |
| 面试开场、白板画图 | [03 项目陈述](#pitch) · [04 主循环](#loop) | 两分钟讲清职责和退出条件 |
| 解释工具正确性 | [05 调用与修复](#tools) · [06 调度与 DAG](#dag) | 能推演失败、并发和超时 |
| 深挖长会话 | [07 预算与压缩](#context) · [08 存储](#session) | 能画切点，能推演两个写者 |
| 回答工程追问 | [09 重试与取消](#retry) · [10 扩展](#extensions) · [11 Web](#web) | 能说出每个机制的适用范围 |
| 讲数据、动手验证 | [12 评测](#eval) · [13 实验](#lab) · [14 模拟面试](#mock) | 能复现实验、限定结论、独立作答 |

<a id="stream"></a>
## 01　流式响应与异步生成器（接上次 2.4）

### 1.1 先跟踪一段交错的参数

假设模型同一轮提出两次乘法。以下是为了练习而构造的分片，省略无关字段。先自己填出两个槽位最后的字符串。

| 到达顺序 | tool index | id | name | arguments 增量 |
|---|---:|---|---|---|
| 1 | 0 | c1 | multiply | `{"a":37,` |
| 2 | 1 | c2 | multiply | `{"a":2,` |
| 3 | 1 | — | — | `"b":3}` |
| 4 | 0 | — | — | `"b":19}` |

[openai.py](../src/llm/providers/openai.py) 的 `_stream_chunk()` 把工具片段转换为 `ToolCallDelta`。[stream.py](../src/llm/stream.py) 的 `StreamAccumulator.feed()` 按索引分配独立缓冲区。后续片段可以省略 ID 和名称，参数按到达顺序追加。流结束时，`finish_response()` 按索引排序，构造完整调用。结果是 c1 接收 37、19，c2 接收 2、3。若所有片段共用一条字符串，两组 JSON 会互相穿插。

- **choice.index** 表示哪个候选回答。这里流式实现只处理单候选。一个候选里依然可以有多个工具。
- **工具 index** 解决本次流里「接到哪一段后面」。下一轮可以重新从 0 开始。
- **调用 id** 解决跨消息「这个结果回答哪次请求」。两个调用名称相同，靠名称无法配对。
- **工具 name** 用于注册表查找实现。它无法证明参数正确，也不表达执行权限。

[models.py](../src/llm/models.py) 的 `ToolCall._normalize_wire_dict` 调用 `_parse_arguments`。线上的 arguments 常为 JSON 字符串，内部使用字典。合法 JSON 数组 `[37,19]` 仍不符合这里要求的对象结构。解析失败会记录 error 与 raw_arguments，不能把用于占位的空字典当作成功解析的无参调用。即使得到字典，也还没验证乘法的 a、b 类型和必填项。

### 1.2 四个容易混淆的时点

| 时点 | 现在知道什么 | 还缺什么 |
|---|---|---|
| 参数恰好可以解析 | 一个片段前缀符合语法 | 流可能还没结束，可能拒答或截断 |
| `ToolCallDoneEvent` | 聚合器报告一个完整调用 | 由上层消费整条消息、执行调度策略 |
| `StreamDoneEvent` → `MessageEnd` | 有统一的 assistant 消息、终态和可用的 usage | 运行循环判断应走哪条路径 |
| 工具派发 | 完整消息获准进入工具轮次 | 具体调用仍受参数、审批、资源锁、取消等限制 |

在 [`StreamAccumulator.stream()`](../src/llm/stream.py#L264) 中，四次 `ToolCallDeltaEvent` 按 0、1、1、0 到达。即使索引 1 的参数先拼完，也要继续读完可能晚到的用量。若整轮终态为 `tool_calls` 且两个调用都合法，聚合器按 0、1 发出 `ToolCallDoneEvent`，最后才交付 `StreamDoneEvent`。可用 [2.4 节的离线实验](study-notes.md#stream-accumulator) 对比正常结束、截断和断线。

**容易失分的反例**　原始 `finish_reason="stop"` 且带调用怎么办？看 `normalize_finish_reason`。本项目对普通完成原因结合 has_tool_calls 归一化，可能得到 `tool_calls`。若原始原因缺失则为 `unknown`。拒答信号也会影响归一化。调度器读完整消息的 `metadata.stop_reason`，不在业务层猜测原始字符串。

### 1.3 Python 逐行拆解

```python
import asyncio

async def value():
    return 703

async def chunks():
    yield "37 × 19 "
    await asyncio.sleep(0)
    yield "= 703"

async def forward():
    async for part in chunks():
        yield part

async def main():
    c = value()                 # 协程对象，此时还没得到整数
    g = forward()               # 异步生成器，还没拉取任何一项
    print(await c)              # 703
    print(await anext(g))       # 37 × 19
    async for rest in g:        # 从上次暂停处继续
        print(rest)             # = 703

asyncio.run(main())
```

调用含 yield 的 async def 得到异步生成器。每次请求下一项时，生成器执行到 yield 暂停，并保留局部变量。下游再拉取，它才从暂停处继续。耗尽后再 `await anext(g)` 会引发 StopAsyncIteration，async for 自动处理它。写成 `await g` 不成立。await 等待可等待对象，遇到尚未完成的操作时，事件循环有机会运行其他任务。它不会自动开线程，也不保证两个 await 并发。

**在项目里找同构关系**　[model_turn.py](../src/core/loop/model_turn.py) 优先使用 `astream_events`，否则用聚合器包装 `achat_stream`。它一边 async for 消费，一边向外 yield。

| LLM 层输入 | Core 层处理 | UI 应如何理解 |
|---|---|---|
| StreamStartEvent | 暂存 MessageStart，避免失败重试重复开头 | 开始一条消息 |
| TextDeltaEvent | MessageUpdate 的 chunk.content | 只追加增量 |
| ThinkingDeltaEvent | chunk.metadata 中的 reasoning_content | 与正文分开展示 |
| ToolCallDeltaEvent | 仅在 LLM 事件流提供 | 可观察参数生成进度，片段可能无法解析 |
| ToolCallDoneEvent | MessageUpdate 的 chunk.tool_calls | 可展示调用意图 |
| StreamDoneEvent | 记录可用 usage，给出 MessageEnd | 用最终消息校准显示 |
| StreamErrorEvent | 决定重试或给出错误消息 | 不能把已显示片段当最终成功 |

例如两次 partial 分别是「你」「你好」，两次 delta 分别是「你」「好」。把 partial 逐个追加会显示「你你好」。这是一道能从前端现象定位到事件字段的排障题。

<details><summary>自测：第一次 anext 后暂停在哪里？如果我只取第一条事件就退出，会得到最终答案吗？</summary>

forward 暂停在 yield part，chunks 暂停在第一次 yield。手动消费一项没有驱动后续模型和工具流程。应用需要完整消费或明确取消并妥善关闭流。需要提前退出时可考虑 contextlib.aclosing，不能假定 break 等于完整运行或业务回滚。

</details>

<a id="trace"></a>
## 02　把 37 × 19 从输入追到磁盘（接上次 2.5）

[追踪脚本](examples/trace_tool_flow.py) 在本地模拟 HTTP 与流式响应，走实际适配和调度路径。下面是普通模式的逻辑顺序，省略部分字段和更新，补上脚本可能未打印的生命周期事件。

```text
AgentStart
  MessageStart → MessageEnd(user)
  TurnStart(1)
    请求 1   [system, user] + tools
    MessageStart → MessageUpdate(调用) → MessageEnd(assistant, call-multiply)
    ToolExecutionStart → ToolExecutionEnd(703)
    MessageStart → MessageEnd(tool, tool_call_id=call-multiply)
  TurnEnd
  TurnStart(2)
    请求 2   [system, user, assistant(调用), tool("703")] + tools
    MessageStart → MessageUpdate("37 × 19 ") → MessageUpdate("= 703。")
                 → MessageEnd(assistant, completed)
  TurnEnd
AgentEnd(iterations=2, stop_reason=end_turn, final_text="37 × 19 = 703。")
```

**为什么模型还要再请求一次？** 第一次响应只给出调用意图。Python 计算出 703 后，模型并不知道本地结果。下一次请求把调用和观察结果一并发回，模型才有依据形成自然语言答案。若工具明确要求 terminate，循环也有直接采用结果的路径。

**三种计数**　这个例子有 2 个模型轮次、1 次真实工具执行、4 条非 system 历史消息。示例新建的 JSONL 还有 1 行 session_info，共 5 行。第二次 HTTP 请求中有 4 条消息，包含 system，尚未包含最终回答。两个“4”的组成不同。

**通用推导**　单条初始 user、每轮一条 assistant、没有插话和续写提示、不算 system 时，历史条数 = 1 + 模型轮数 + 顶层工具结果数。若第 1 轮调用 2 次，第 2 轮调用 3 次，第 3 轮总结，结果为 9 条。即使有一次审批拒绝，只要仍生成错误配对，条数不变。请求重试、摘要、计划内部节点要另计。

**一个源码细节**　[Agent.prompt_stream](../src/core/agent.py) 从循环拿到事件，先 `await self._publish(event)`，再 yield 给调用方。MessageEnd 一般先写 Session，再通知订阅者。system 不按普通消息保存，取消且无工具调用的 assistant 片段也会跳过。订阅者异常被隔离，但异步订阅者会被逐个等待，慢回调仍可能增加延迟。runner 对 assistant 的 append 在转发事件后继续执行，调试时不要假定任意暂停点的内存列表和已落盘内容已同步。

<a id="pitch"></a>
## 03　开场怎么讲，白板怎么画

### 30 秒版本

> Agent Lab 是一个 Python 编码助手运行时，有 CLI 和 Web 两种入口。模型可以提出工具调用，运行时负责验证、调度、回填结果并决定是否继续。我会用一次乘法说明流式消息如何变成可执行调用，再讲两个复杂场景：多个工具如何避免写冲突，以及长会话怎样在保留原始记录的同时控制模型输入。

### 90 秒版本

> 用户发出任务后，Agent 把输入、可用工具和历史组织成请求。OpenAI 和 DeepSeek 的差异在适配层处理，核心循环接收统一的消息和事件。流式增量用于展示，只有完整助手消息确认工具轮次后才进入工具路径。执行结果按调用 ID 回填，失败或中断也要留下对应记录，否则下轮请求可能缺少上下文。
>
> 工具多时，调度器需要分清数据依赖和文件冲突。两个独立读可以并发，依赖上游数据的操作要等上游成功。长会话则保留可恢复的分支历史，按预算生成模型视图，先尝试缩短大工具输出，再考虑摘要。可以用模拟流、临时会话和故障测试验证这些约束。我的具体工作是【填入自己实际完成并能复现的部分】。

### 白板画四层，旁边画两条支路

```text
CLI / React 工作台 ── FastAPI 服务（Web 路径）
              ↓
Agent      生命周期、订阅、持久化、取消
              ↓                         ↘ Session：保存分支
Loop       组织模型轮次与工具轮次          ↘ Context：构造本轮输入
         ↙                    ↘
LLM / Provider                ToolRegistry / Scheduler
统一模型协议                    校验、权限配合、并发和资源互斥
         ↘                    ↙
          assistant 调用 → tool 观察 → 下一轮
```

| 面试官指着图问 | 在哪里查 | 抓住一句话 |
|---|---|---|
| 为什么能换模型 | [client](../src/llm/client.py) · [注册表](../src/llm/providers/registry.py) · [协议](../src/core/types.py) | 上层依赖统一行为，适配器承担参数和事件差异 |
| 为什么能离线测 | [FakeLLM](../tests/core/fakes.py) | 依次返回预设响应，保存请求，便于断言下一轮看到了什么 |
| 为什么有两种入口 | [CLI](../src/agent_lab/cli.py) · [服务](../src/agent_lab/web/service.py) | 应用组织交互、身份和审批，复用核心执行流程 |
| 哪些状态会跨请求 | [Agent](../src/core/agent.py) · [Session](../src/core/session/session.py) | 内存运行状态、磁盘历史和模型可见内容有不同寿命 |

**适配细节**　[OpenAI](../src/llm/providers/openai.py) 与 [DeepSeek](../src/llm/providers/deepseek.py) 共用 Chat Completions 基础实现。后者处理 assistant 的 reasoning_content 回放及 max_completion_tokens 到 max_tokens 的转换，同时提供两个限制会报错。门面常规构造要求 Config.api_key，直接构造 Provider 可走环境变量或凭据管理。新增供应商时先对齐 Message、ToolCall、Response、流式终态与错误，再注册路由。测试至少覆盖普通文本、交错工具、非法参数、usage 尾包和中断。

**Python 追问**　Protocol 通过结构化类型描述调用方要用的方法。FakeLLM 无须继承某个具体 SDK。静态检查可检查签名，运行时可检查协议的 isinstance 主要看成员存在性，无法证明返回事件顺序正确。行为契约仍要靠测试。

<a id="loop"></a>
## 04　主循环能否自己写出来

### 4.1 把一次运行分成三个尺度

- **Run** 从 prompt_stream 启动到 AgentEnd。Agent 拒绝同实例同时处理第二个 prompt，避免两个运行共同改写 messages、信号和队列。finally 释放当前信号。
- **Turn** 对应一次主模型决策及其后续工具处理。在 [runner.py](../src/core/loop/runner.py) 搜 `iteration += 1`。模型请求前就计数，因此请求被 Hook 拦截也可能计入一轮。
- **Attempt** 在一次模型轮次内部尝试请求。两次瞬时失败后成功，可能已有三次 HTTP 尝试，但只进入了一个 Turn。摘要和子代理也会产生额外模型调用。

内层 while 负责工具反馈和待注入消息。正常轮次结束后，在还有轮次预算时读取 steering。内层不再需要继续时，外层才检查 follow-up。想象用户说「刚才的计算改用整数」和「算完再给我出道题」，前者要改变当前任务的下一步，后者适合等当前任务自然结束。两者都无法修改已经发送出去的那次 HTTP 请求。

### 4.2 面试白板伪代码

以下只保留核心控制流，省略流式事件、订阅、Hook、持久化和双层队列。假定 calls 已标准化且有合法 ID，execute_checked 返回成功或失败的配对消息。

```python
async def loop(history, limit):
    continuations = 0
    for _ in range(limit):
        view = clean(await prepare(history))
        msg = await model(view)
        history.append(msg)
        reason, calls = outcome_and_calls(msg)

        if reason == "length" and calls:
            history.extend(fail_all(calls, "truncated"))
            continuations = 0
            continue
        if reason == "length" and continuations < 3:
            continuations += 1
            history.append(continue_prompt())
            continue
        if reason == "tool_calls" and calls:
            results = await execute_checked(calls)
            history.extend(results)
            continuations = 0
            if any_terminate(results):
                return terminating_answer(msg, results)
            continue
        if calls or reason not in {"completed", "length"}:
            history.extend(fail_all(calls, reason))
            return finish_with_status(reason)
        return msg.text_content
    raise RuntimeError("turn limit")
```

**白板讲解顺序**　先给出循环的进展条件，再画失败分支，最后加预算。用反例检查代码：若把 `if calls` 放在最前面直接执行，截断的写操作也可能被派发。若错误时只 return，历史可能留下悬空调用。

### 4.3 三套终态不要混用

| 完整 assistant 的归一化状态 | 本轮动作 | 整次运行可能怎样结束 |
|---|---|---|
| completed，无调用 | 采用正文，检查待处理消息 | end_turn |
| tool_calls，有调用 | 处理调用、回填，通常再问模型 | 后续完成、工具 terminate 或触及上限 |
| length，有调用 | 不执行，逐个生成截断错误结果 | 进入下一轮，受总轮数限制 |
| length，无调用 | 插入 user 角色的续写提示，最多连续补 3 次 | 预算耗尽后走普通文本收尾，或先到总上限 |
| refusal / content_filter | 已知调用补失败结果，停止 | 同名终态 |
| aborted / cancelled | 补中断结果，停止 | cancelled |
| provider_error / unknown / error | 无可用重试后停止，需配对的调用补错误 | error |

[Agent.run](../src/core/agent.py) 消费完整事件流才解释 AgentEnd。cancelled 返回 `"(cancelled)"`，blocked 返回阻断说明，error 和 max_turns 抛 RuntimeError，其余返回 final_text。需要判断拒答、过滤、用量或详细错误时保留事件。默认最大轮数 32。若第 32 轮还要求继续，已执行的工具结果可以存在，下一次进入循环前触发上限。第 32 轮恰好正常完成则可成功结束。

<details><summary>自测：用户输入 Hook 在运行开始前阻断，还会有 TurnStart 和持久化的 user 吗？</summary>

不会。准备阶段可直接得到 iterations=0 的 AgentEnd。对照 test_blocked_run_releases_agent_before_returning。BeforeModelCallHook 则在轮次开始后执行，拦截位置决定可观察到哪些事件。

</details>

<a id="tools"></a>
## 05　Function Calling、错误反馈与历史修复

### 5.1 从一个函数到模型能读的定义

```python
from core.tools import tool

@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b
```

1. [Tool](../src/core/tools/core.py) 从签名、类型注解、默认值和文档生成参数模型及描述。框架保留参数不会暴露给模型。缺少注解或使用不支持的可变参数会在建模阶段报错。
2. Pydantic 的 create_model 构造模型，extra="forbid" 排除额外字段。必填和默认值来自函数签名。禁止额外字段不代表所有类型都采用严格模式，数值字符串是否转换要看具体校验规则。
3. [ToolRegistry](../src/core/registry.py) 按名称注册并生成 schema。模型看到的是工具描述与参数结构，本地 Python 函数由运行时调用。
4. [工具轮次](../src/core/loop/tool_turn.py) 处理调用、审批、进度和结果。注册表查找目标并管理执行资源，Tool 负责参数绑定、校验和实际调用。文件权限、工作区范围等业务约束要另行检查。
5. ToolResult 可以含 data、error、terminate 等信息。工具执行事件供界面显示；进入模型历史的结果带 role=tool、tool_call_id、is_error 等字段。模型可依据错误修改下一次决策。

**两个 JSON 层次**　HTTP 中的 `function.arguments` 本身是字符串，需要解析。结果消息的 content 也可承载序列化文本。不要对一个已经是字典的内部 args 重复 json.loads，也不要将 UI 的进度片段写成多条最终结果。

### 5.2 历史修复推演

假设故障恢复后读到下列顺序。只写角色和 ID。

```text
user → assistant[A,B] → tool[B] → tool[B 重复] → tool[X] → user
```

[repair_tool_history](../src/core/tool_history.py) 匹配调用出现位置与可用结果，缺失的 A 合成中断错误，B 保留一条匹配结果，孤立的 X 和多余结果丢弃，最后按调用顺序重建。用于下一轮的视图如下。

```text
user → assistant[A,B] → tool[A, is_error=True] → tool[B] → user
```

clean_provider_context 还会过滤部分无正文、无调用的失败 assistant 消息。这里修复的是发给模型的副本。若助手消息本身都没有形成可识别调用，不能凭残缺的 JSON 猜一个 ID。

**最值得讲的失败窗口**　写文件已经成功，进程在写入 tool 消息前退出。新进程看到 A 缺结果，只能判断「没有可恢复的完成记录」。合成中断消息能恢复协议，却无法证明文件没改过。盲目重试会重复副作用。改进可以让写操作携带稳定业务幂等键、记录执行状态、比对目标文件指纹，结果不确定时先核对。工具调用 ID 非天然跨重试幂等键。

<details><summary>自测：工具抛错、审批拒绝、参数非法、模型拒答，哪些情况还可能继续问模型？</summary>

前三者若处于已确认工具轮次，一般能用失败的 tool 消息反馈给模型继续决策。模型拒答走运行终态分支。两类路径都要考虑已记录调用的结果配对。判断工具是否真的运行还需看副作用计数或具体执行记录。

</details>

<a id="dag"></a>
## 06　多个工具同时来，如何调度

### 6.1 先区分两类边

| 类型 | 例子 | 前驱失败后 |
|---|---|---|
| 顺序约束 | 写 a 完成后，后面的读 a 才开始 | 解除占用后，读仍可能有意义 |
| 成功依赖 | B 使用 A 返回的文件路径 | A 失败，B 缺少输入，应跳过 |

[planner.py](../src/core/scheduler/planner.py) 用 TopologicalSorter 建图，额外保留 required 集合表达成功依赖。图先 prepare 检查可调度性。[executor.py](../src/core/scheduler/executor.py) 按就绪情况和并发上限启动任务，已结束节点释放后继，结果按输入位置组织。无须等整层中最慢的任务结束。

**手算题**　A 用时 100 ms，B 用时 800 ms，C 只依赖 A，用时 200 ms。并发配额至少 2，无资源冲突或调度开销。串行共 1100 ms，按层等待为 1000 ms，动态就绪为 max(100+200,800)=800 ms。这是理论推导，真实耗时还含排队、I/O、审批等。

### 6.2 批内顺序与跨批互斥

[resources.py](../src/core/scheduler/resources.py) 的 Access 用 shared 和 path 描述资源。两次共享访问可并行。若至少一方独占，路径相同、存在祖先关系或一方范围未知时，会判为冲突。下表假设路径可准确识别且配额充足。

| 先到 | 后到 | 预期 |
|---|---|---|
| 读 a | 读 a | 可并行 |
| 写 a | 读 a | 等写结束 |
| 写 a | 写 b，两个无关文件 | 可并行 |
| 全工作区独占操作 | 读 b | 等待 |
| 写入存在多个硬链接的文件 | 其他文件访问 | 路径级判断不可靠，保守扩大范围 |

同一批的图无法感知另一批或另一 Agent 的活动。注册表还有本地并发配额，使用同一工作区管理器的调用在实际执行前还要获取资源许可。等待后会复查具体文件资源是否变化。管理器池按规范化的 workspace 路径共享，覆盖进程内多个事件循环，不能宣称是分布式锁或能管住外部编辑器。

**超时题**　同步写工具在线程中运行，1 秒时调用方超时，2 秒时线程才完成。若第 1 秒立即释放文件锁，第 1.1 秒启动的第二个写者会与旧线程重叠。这里通过 `on_detach=lease.detach` 关联尚未结束的 worker，冲突访问要继续受到约束。取消等待、底层线程停止、文件回滚是三件事。可对照 [跨 Agent 锁测试](../tests/core/test_workspace_locks.py)。

### 6.3 execute_plan 如何减少模型往返

[model_plan.py](../src/core/scheduler/model_plan.py) 允许模型单独发出一个计划调用。示例脚本的 `--plan` 版本可简化为下列参数。

```json
{
  "tasks": [
    {"id":"A","tool":"multiply","args":{"a":37,"b":1}},
    {"id":"B","tool":"multiply","args":{"a":19,"b":1}},
    {"id":"product","tool":"multiply","args":{"a":{"$ref":"A.data"},"b":{"$ref":"B.data"}}}
  ]
}
```

- A 和 B 独立。product 的两个引用隐式建立成功依赖。引用可沿对象键和列表下标访问，由运行时解析成实际类型。这里得到两个整数。若有顺序需求也可显式声明 depends_on。
- 最多 32 个节点。重复 ID、未知依赖、环、嵌套等结构错误应在产生副作用前发现。运行时才知道的字段缺失可能使部分节点失败，已完成节点不会因此自动回滚。
- 引用解析后再走节点派发与审批，避免审批面对抽象占位符。某节点失败时区分 failed 与下游 skipped，独立节点仍可完成。大结果报告要尽量保持可解析的 JSON。
- 模型提出一个顶层调用，事件里可看到 `call-multiply:A` 等子执行 ID。历史中用一条同顶层 ID 的 tool 结果报告所有节点。模型不曾单独提出三个子调用，额外塞三条 tool 会破坏配对。

| 追踪脚本 | 主模型轮次 | 顶层调用 | 实际乘法次数 | 非 system 消息 |
|---|---:|---:|---:|---:|
| 默认 | 2 | 1 | 1 | 4 |
| --plan | 2 | 1 | 3 | 4 |

这个乘法案例只说明结构，直接乘一次更简洁。计划真正有用的情况是依赖预先已知、下游可机械引用上游字段。若需要读完日志理解原因后才能选修复方案，就保留下一轮模型决策。

<details><summary>自测：为什么不用一次 asyncio.gather 包住所有调用？</summary>

gather 可以并发等待并按传参顺序返回，但不会从引用关系推导先后，也不会自己处理读写冲突、并发额度或失败传播。可用它处理已确认独立的一组任务。对于复杂依赖仍需额外调度逻辑。

</details>

<a id="context"></a>
## 07　长上下文为什么要分成两份

**问题**　用户第 1 轮给了约束，第 20 轮工具返回一大段日志，第 40 轮模型需要继续改代码。全发会挤占窗口，每轮只发最近几条又可能忘记约束。如何保留恢复能力，同时控制模型输入？

| 状态 | 主要保存什么 | 何时使用 |
|---|---|---|
| Agent.messages | 当前运行使用的内存历史，可能含 system | 调度和准备请求 |
| Session | 可恢复的分支、消息及摘要缓存等条目 | 重启、分叉、回退 |
| Context 请求视图 | 系统提示、摘要、近期消息、可能的工具预览 | 本轮发给主模型 |
| MessageQueue | 尚待处理的干预或后续消息 | 在安全点取出 |

### 7.1 按 prepare 的真实顺序走一遍

在 [manager.py](../src/core/context/manager.py) 对照 `prepare`，在 [budget.py](../src/core/context/budget.py) 看估算和切点。

1. 有缓存就用 SummaryCache.build_view 重建前缀与尾部，否则复制列表。列表浅拷贝只隔离列表结构，不能随意修改共享 Message 对象。
2. 估算序列化视图大小。初始约 4 个字符折算 1 token，图片使用等效字符数。收到 usage 后，根据 prompt token 与上次视图字符数的比值校准，限定在 0.1 到 2.5。中英文、代码、图片和工具定义都会带来偏差。
3. 默认触发条件是估算值 **大于** `(budget * 4) // 5`。近期保留目标在未定制时为预算的四分之一，限制在 1,000 到 20,000。阈值留出余量，但无法保证请求一定适配真实窗口。
4. 若超阈值且有结果目录，先尝试把过长工具结果[落盘并换成预览](../src/core/context/storage.py)，重新估算。已经降下来就省掉一次摘要调用。
5. 仍过大时，从完整历史倒推保留尾部。find_cut 遇到 tool 消息会把切点向前移动，尽量把对应 assistant 调用和所有结果留在一起。安全切点没有推进就不做增量摘要。
6. 用旧摘要和新覆盖区间生成[摘要请求](../src/core/context/summary.py)，调用 achat 且 tools=[]，防止摘要阶段再引入业务工具。成功后生成新缓存和 pending_compaction。失败或无有效文本时沿用已有视图，可能仍然超预算。
7. runner 清理工具历史，发布 ContextCompacted 时 Agent 先通过桥接层写入会话，再通知订阅者。最后还有模型调用前 Hook。自动和手动压缩的触发逻辑不同，手动 force_compact 可以从完整历史重做摘要。

### 7.2 手算切点与缓存

假设 budget 为 10,000，阈值是 8,000，近期目标是 2,500。估算刚好 8,000 不触发，8,500 触发。落盘预览后若降到 7,300，就无需摘要。若仍有 8,200，再考虑下列切点。

```text
索引    0       1      2           3       4       5        6       7
原文   system  user   assistant   user    asst[A,B] tool[A] tool[B] asst
错误切点                                                     ↑
可用切点                                    ↑
```

若倒推停在索引 6，直接保留 tool[B] 会失去调用者。向前退到 4，摘要覆盖 [1,4)，保留 [4,8)。新视图为 system、带摘要标记的 user 消息、原来的 4～7。covered_count=4 指向完整历史中的边界，不能解释成摘要含 4 条普通消息。

随后完整历史新增 8、9 两条。若下次安全切点推进到 8，则增量摘要以旧摘要为背景，再处理 [4,8)，保留 8、9。若系统提示有变化或重复出现很多条「好」，只靠一条短消息匹配尾部容易找错位置。[cache.py](../src/core/context/cache.py) 优先尝试原位置，再找最接近预期的完整尾部匹配，预览导致无法逐字匹配时还有回退逻辑。

**面试追问：摘要丢信息怎么办？** 保留原始分支以便核验，近期工具链尽量原样保留，过长输出提供回查路径。摘要仍会遗漏、过时或误述。可以进一步把关键约束做成有来源的结构化字段，在测试中加入跨多轮的约束回忆题。后一句是改进建议。完整历史可恢复也不等于任意外部命令的原始输出都被无损保存，工具自身也有输出限制。

<details><summary>自测：prompt_tokens=1200，其中 cached=800。输入总量是多少？本地摘要缓存能推算厂商缓存命中吗？</summary>

Chat Completions 的该口径下总输入是 1200，命中部分已包含其中。若字段含义和分母都确认，命中比例约 66.7%。本地缓存复用摘要、相邻文本共享前缀、供应商报告缓存命中是三种不同观测。

</details>

<a id="session"></a>
## 08　Session、JSONL 和并发恢复

### 8.1 一份文件为什么能表达一棵树

[session.py](../src/core/session/session.py) 用条目 ID、parentId 和当前节点定位一条分支。JSONL 每行一条记录，除消息还可以保存会话信息、摘要等。恢复时从当前节点沿父指针追溯路径，不能简单把文件所有消息按行号拼给模型。

```text
u1 ─ a1 ─ u2 ─ a2
       └─ u3 ─ a3  ← 当前叶子
```

当前对话走 u1、a1、u3、a3。u2、a2 属于旧路径。若摘要包含了 u2 的决定，把它套在新分支上会污染回答。分叉和回退还要检查允许的压缩边界及工具配对，避免停在请求了工具却没有结果的位置。图片可能由独立资产文件承载，跨目录 fork 还要正确复制资产。

- **rewind** 调整会话位置，之后可接着生成新路径。
- **fork** 从选定位置创建独立会话，适合比较两种后续方案。
- **Web 文件撤销** 依据检查点恢复受管文件。调会话指针不会让磁盘上的源码自动回到过去。

### 8.2 为什么同时用文件锁和版本校验

| 时间 | 进程 A | 进程 B |
|---|---|---|
| t0 | 读版本 H0 | 读版本 H0 |
| t1 | 获取锁，磁盘 H0 与内存一致 | 等待 |
| t2 | 提交 H1，释放锁 | 仍持有基于 H0 的旧树 |
| t3 | — | 拿锁后读出 H1，与预期 H0 不符，抛 SessionConflictError |

文件锁解决「两个写者同时操作」，版本校验解决「一个写者稍后拿着过期状态提交」。若在锁外检查版本，检查和写入之间仍可插入另一次提交。冲突后应重新打开会话，确认分支与待提交动作，再决定怎样合并。直接重放包含外部写入的整个任务可能造成重复副作用。

[Session._edit](../src/core/session/session.py) 在锁内分块读取文件计算 SHA-256，保存原树和元数据等状态，支持增量追加或快照路径，失败时恢复内存状态。常规追加可减少重写量，但版本检查仍需要扫描已有文件。若文件大小是 S，单次版本读取量随 S 线性增长。大量等长消息逐条追加时，累计读取量可能呈平方级增长。要先用不同历史长度测锁等待、哈希耗时和写入延迟，再判断是否值得换用带事务的存储或分段日志。

**目录兼容**　新会话默认放在 `.agent-lab/sessions/`，默认仓库还能读取旧的 `.my_agent_core/sessions/`。验证迁移要同时看路径、图片、分支和摘要恢复。参见 [Session 测试](../tests/core/test_session.py) 和 [回归测试](../tests/test_review_regressions.py)。

<a id="retry"></a>
## 09　重试、取消、插话和任务队列

### 9.1 为什么看到 429 也不一定重试

[模型轮次](../src/core/loop/model_turn.py) 需要同时满足尚未产生对外增量、存在异常对象、策略认定可重试、次数未耗尽，并且没有用户取消。只有 StreamStart 时先暂存开头，一旦文本、思考增量或完整工具调用更新已对外可见，就会设置 has_emitted_output。重新请求可能得到不同答案，直接拼接会制造重复文本或不一致的调用意图。

[AutoRetryPolicy](../src/core/retry.py) 经 Agent 默认启用，最大重试 3 次，初始请求另计。直接调用底层模型轮次且未传策略时回退为 0 次重试。默认退避基准 2、4、8 秒，带抖动，最大延迟 30 秒，有有效 Retry-After 时优先采用并限幅。对于支持覆盖重试策略的客户端，循环传入 max_retries=0，避免 SDK 和上层相乘。

| 故障 | 应如何分析 |
|---|---|
| 首个可见增量前出现临时 503 | 查看策略、次数和取消信号，可能退避重试 |
| 认证失败、余额不足 | 重试同一配置通常无效，应处理配置或额度 |
| 已输出一半正文后断开 | 不静默重放，保留失败语义 |
| 退避期间点击停止 | 取消回调唤醒等待，避免继续发请求 |
| 同步写工具超时 | 检查 worker 与资源占用，不能套用模型请求重试策略 |

### 9.2 用户干预的时间线

```text
请求 1 已发出 ── 收到 steer ── 工具结束 ── TurnEnd ── 取出 steer ── 请求 2
请求 2 给出最终文本 ── 当前内层循环结束 ── 取出 follow-up ── 下一轮
```

这是仍有轮次预算且任务正常推进时的示意。[MessageQueue](../src/core/message_queue.py) 用于待处理输入。Agent.abort 设置取消信号、清空干预队列，并安排后台任务清理。调用 abort 后要等当前运行收尾，不能假设瞬间可在同一实例启动新流。

Web 层另有任务队列。steer 通过 client_request_id 去重，未送达就结束的输入标为 undelivered，避免下一任务误收旧要求。排队的后续任务另建 task_id 和检查点，前项失败或停止时暂停。Core 的 follow_up 可以在同一次运行内继续，Web 的独立排队任务要单独跟踪生命周期。

<details><summary>自测：一个模型轮次先遇到 503，重试后输出一段文本又断流。此时有几轮、几次尝试？还能自动再试吗？</summary>

一轮、两次尝试。已经有可见增量，当前实现不会因还有次数就自动再发。若用户手动重新发起，是新的交互，要考虑之前的工具结果和外部状态。

</details>

<a id="extensions"></a>
## 10　Hook、插件、记忆和子代理

| 需求 | 机制与入口 | 需要注意 |
|---|---|---|
| 展示进度、记录事件 | [subscribe](../src/core/agent.py) | 旁路观察，不适合承担阻断决策 |
| 改写输入、阻断工具、处理结果 | [HookRegistry](../src/core/hooks.py) | 看触发位置和异常策略，工具审批异常要阻止执行 |
| 加载外部 Python 能力 | [Extensions](../src/core/extensions.py) · [Plugins](../src/core/plugins.py) | 扩展目录显式传入，加载代码需要信任来源 |
| 复用领域工作步骤 | [Skills](../src/core/skills.py) | 指令进入模型上下文，权限仍由工具执行层控制 |
| 跨会话复用信息 | [Memory](../src/core/memory.py) · [生态装配](../src/core/ecosystem.py) | 明确来源、更新时机和陈旧风险 |
| 管理有状态的工作项 | [TaskStore](../src/core/task_store.py) | 与待注入的消息队列分开 |
| 委派需要独立推理的任务 | [SubagentTaskManager](../src/core/subagent_tasks.py) | 子任务有独立执行过程和额外用量，要控制工具集合和轮数 |
| 运行较久的子进程 | [BackgroundRunner](../src/core/background.py) | 有界读取输出、完成后加入 follow-up、取消时清理 |

**Hook 顺序题**　前一个 Hook 把参数改写了，后一个审批 Hook 应看什么？应检查即将执行的参数，否则审核结果与实际操作脱节。再问异常是否都阻断，需区分入口。runner 的 before_model_call 回调异常路径会记录警告，工具审批抛异常则有阻止执行的回归测试。不能用一句「所有 Hook 都失败关闭」概括。

**委派题**　模型已经知道三个确定的工具步骤，可考虑 DAG。若还要独立阅读模块、判断证据、返回解释，可考虑子代理。若只需等待测试进程结束，后台任务更直接。子代理会继承父级工具调用和结果 Hook，并按配置过滤工具。委派本身若一直持有子代理也要获取的工作区独占锁，就会出现父等子、子等父锁的死锁风险。[注册表](../src/core/registry.py) 对 delegates 走专门路径，保留父注册表本地互斥，避免替子任务占住工作区锁。

**面试可提出的优化**　给父子任务设置共享费用和总时间预算，记录 parent_task_id 与每个节点的等待时间，对不再需要的任务显式取消。要说明这些是设计建议，独立的 max_turns 不足以限制整棵任务树的总消耗。

<a id="web"></a>
## 11　Web 工作台的三个面试场景

### A　浏览器断线，如何避免重复显示或串任务

先分清两段流。Provider 到 Python 传输模型片段，后端到浏览器传输运行事件，后者还包括审批、任务状态、工具结果等。

1. [前端请求](../web/src/api/client.ts) 通过 fetch 读取流。[FastAPI 路由](../src/agent_lab/web/server.py) 和 [服务层](../src/agent_lab/web/service.py) 负责请求与运行管理。服务端持续下发事件适合 SSE，用户控制操作可通过独立请求提交。高频双向交互可以再考虑 WebSocket。
2. [SessionEventStream](../src/agent_lab/web/event_stream.py) 为事件增加递增的 seq，携带项目、会话和适用的任务 ID。会话共享有界 deque，默认最多 2,000 条，每个订阅者有独立进度和唤醒信号。
3. [前端状态管理](../web/src/store/useAgentStore.ts) 按任务与序号去重。重连通过 task_id 和 after_seq 请求补发。若进度落在窗口之外，处理 resync_required，重新获取会话快照并按新游标订阅。
4. close_run 固定已有读者的 end_seq，使其读完原任务尾部，避免混入下一项任务。内存回放窗口无法保证跨进程重启恢复所有增量。

**算例**　窗口容量 3，已发到 10，只留 8、9、10。客户端已收到 7，可以补齐 8～10。若只收到 6，缺失 7，就需要重同步。看 [慢读者测试](../tests/test_web_event_stream.py)。

### B　只读模式下，如何防止误改项目

在 [应用装配](../src/agent_lab/app.py)、[审批](../src/agent_lab/approval.py) 和 [文件工具](../src/agent_lab/tools/filesystem.py) 看三层分工。ask / plan 模式限制可见工具，ToolCallHook 复核实际调用，受管文件入口再次检查。前端选择不能放宽服务端的 no-shell、只读范围或最低审批策略。用户确认的工作计划和调度器 execute_plan 属于不同层级。确认计划不意味着每个写操作都获得无限授权。

### C　用户点撤销时，文件已被同事修改

[检查点管理](../src/agent_lab/web/checkpoints.py) 在受管工具首次修改前保存原始字节和清单。保存失败或超配额时阻止目标写入。原始字节能保留 CRLF 等差异。假设文件原始指纹 H0，工具修改后 H1，外部编辑后 H2。撤销若期待 H1、实际看到 H2，应报告冲突并保留现状。即使预览时是 H1，真正写入前仍需复查。检查点覆盖受管写入，不能推断任意 Shell 操作都能撤销。删除会话也不会默认还原文件。

**遥测附问**　[telemetry.py](../src/agent_lab/web/telemetry.py) 分开记录主模型、摘要、子代理。用量缺失与实际为零含义不同。汇总时保留 partial 或 missing。没有有效计价配置时保留未知费用。可对照 [v0.3 测试](../tests/test_web_v03.py) 和 [v0.4 测试](../tests/test_web_v04.py)。

<a id="eval"></a>
## 12　怎样讲评测，才经得起追问

数据来自仓库已有的 [τ-bench Retail 回放报告](../eval/replay-results.md)，本笔记未重跑该评测。参见 [评测说明](../eval/README.md)、[策略](../eval/policies.py) 和 [指标](../eval/metrics.py)。报告按第 0 次试验至少 20 个 Agent 轮次筛选 12 个长任务，每任务 4 条试验轨迹，每种策略 48 次，合计 144 次策略运行。模型决策和模拟用户输入固定，工具在环境中重新执行。

| 策略 | 估算总 token，含摘要 | 摘要调用 | 相邻请求公共前缀 | 报告 Pass@1 |
|---|---:|---:|---:|---:|
| A 完整历史 | 7,293,293 | 0 | 93.82% | 35.42% |
| B 滚动摘要 | 6,808,025 | 321 | 82.53% | 35.42% |
| C Epoch | 6,404,072 | 265 | 87.26% | 35.42% |

- C 相对 A 少 889,221，除以 7,293,293，约降 12.19%。相对 B 约降 5.93%。分母始终是正在比较的基线。
- C 比 B 少 56 次摘要，公共前缀比例介于 A 与 B 之间。完整历史前缀稳定，却会不断变长。
- 每组 17/48 成功，约 35.42%。长轨迹子集不能代表全部任务。报告还记录了 5 条与发布奖励不一致的回放，使用重新执行的评分。

**推荐口述**　“已有实验固定了助手决策，便于比较同一批轨迹的输入规模。Epoch 相比完整历史减少约 12.19% 的估算总 token，包含摘要开销。因为策略没有机会改变模型的下一步决策，三组得分相同不能证明在线压缩不损害任务质量。公共前缀比例也不能替代服务商实测缓存命中率。”

**如果给一周做新实验**　固定模型版本、任务集、工具环境与轮次预算，允许模型根据不同视图重新决策。每个任务做多次配对试验，分别记录成功、错误、主模型及摘要实际用量、首个增量延迟、端到端 P50/P95、缓存字段及可追溯的费用。可按任务重采样估计区间。再把「仅预览」「仅摘要」「两者结合」做成消融组，分辨收益来源。这是实验设计建议。

<a id="lab"></a>
## 13　离线实验：用证据回答面试题

在仓库根目录使用 PowerShell。需要 Python 3.11+ 与 uv。首次准备环境用 `uv sync --locked`，已有依赖后执行下列命令。无需真实模型密钥。

### 实验一　比较普通工具与计划

```powershell
uv run --locked --offline python -X utf8 docs/examples/trace_tool_flow.py
uv run --locked --offline python -X utf8 docs/examples/trace_tool_flow.py --plan
```

只看四处。第一次请求中有哪些 schema？第一次 assistant 的调用 ID 是什么？第二次请求里多少条 role=tool？Session 的最后一条 assistant 和 AgentEnd 各用哪个 stop_reason？遮住第 02 和 06 节自行填表，再核对。

### 实验二　只改结束原因，观察真实副作用

将整个 PowerShell 代码块粘贴到仓库根目录执行。复用测试里的 make_agent 和计数工具，使用临时会话。这里直接使用 Response，避免辅助函数 response 在 finish_reason 为 None 时替你补上默认值。

```powershell
@'
import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from core.session import Session
from llm.models import Response, ToolCall
from tests.core.fakes import FakeLLM, response
from tests.core.test_agent_runtime import make_agent, counter_tool

async def trial(reason):
    with TemporaryDirectory() as tmp:
        executions = []
        call = ToolCall(id="c1", name="count", args={})
        first = Response(content="", model="fake", tool_calls=[call],
                         finish_reason=reason)
        llm = FakeLLM([first, response("done")])
        agent = make_agent(Path(tmp), llm, [counter_tool(executions)])
        try:
            events = [e async for e in agent.prompt_stream("count")]
            saved = Session.load(agent.session.path).get_full_history_messages()
            results = [m for m in saved if m.role == "tool"]
            assert len(results) == 1
            meta = results[0].metadata
            assert meta["tool_call_id"] == "c1"
            print(reason, len(executions), len(llm.calls),
                  meta["is_error"], events[-1].stop_reason)
        finally:
            await agent.aclose()

async def main():
    for reason in ("tool_calls", "stop", "length", "refusal", None):
        await trial(reason)

asyncio.run(main())
'@ | uv run --locked --offline python -X utf8 -
```

<details><summary>先预测再看输出。为什么 length 行看起来也正常结束了？</summary>

| 原始原因 | 真正执行次数 | 模型调用次数 | tool.is_error | AgentEnd |
|---|---:|---:|---|---|
| tool_calls | 1 | 2 | False | end_turn |
| stop | 1 | 2 | False | end_turn |
| length | 0 | 2 | True | end_turn |
| refusal | 0 | 1 | True | refusal |
| None | 0 | 1 | True | error |

length 让第一轮调用失效，运行时把失败反馈给模型。第二个模拟回复固定为 done，所以最终是 end_turn。只看最后一句话无法判断工具是否成功。

</details>

### 实验三　按主题读测试

```powershell
uv run --locked --offline pytest -q tests/core/test_agent_runtime.py tests/test_stream.py
uv run --locked --offline pytest -q tests/core/test_model_plan.py tests/core/test_scheduler.py tests/core/test_workspace_locks.py
uv run --locked --offline pytest -q tests/core/test_context.py tests/core/test_session.py
uv run --locked --offline pytest -q tests/test_web_event_stream.py tests/test_web_v03.py tests/test_web_v04.py
uv run --locked --offline pytest -q tests
```

| 选一条测试下断点 | 暂停时观察 | 能回答的追问 |
|---|---|---|
| [test_agent_preserves_history_without_dispatching_unconfirmed_calls](../tests/core/test_agent_runtime.py) | executions 与历史末尾 | 怎么证明没有执行却仍保留配对 |
| [test_dynamic_readiness_no_layer_barrier](../tests/core/test_model_plan.py) | 哪个节点先解除等待 | 为什么按层 gather 会慢 |
| [test_detached_file_worker_across_agents_and_loops](../tests/core/test_workspace_locks.py) | worker 退出前的资源占用 | 取消后为什么还有锁 |
| [test_manual_compaction_persists_latest_summary_before_notification](../tests/core/test_context.py) | 订阅者重新加载的摘要 | 如何证明持久化顺序 |
| [test_stale_session_cannot_overwrite_committed_messages](../tests/core/test_session.py) | 两个实例的 revision | 为什么文件锁仍不够 |
| [test_slow_reader_resync_does_not_interrupt_fast_reader](../tests/test_web_event_stream.py) | 两个不同游标 | 慢浏览器为何不会拖垮快浏览器 |

**每次读测试都写下三个短句**　准备了什么状态？触发了哪个边界？哪条断言能让错误实现暴露？想练独立开发，可另写一个临时测试，让 A 抛错、B 依赖 A、C 独立。断言 A failed、B skipped、C success，并检查 B 的副作用计数仍为零。

<a id="mock"></a>
## 14　模拟面试与最后复习

### 第一轮，给自己 8 分钟，先口答

1. 为什么聊天接口外面还需要 Agent Loop？不用框架能自己写吗？
2. 用 37 × 19 解释一次输入为什么触发两次模型请求。
3. `agent.run("hi")` 和 `agent.prompt_stream("hi")` 分别返回什么对象？
4. 两个同名工具的参数交错到达，执行又逆序完成，怎样不串结果？
5. 看到 tool_calls 数组就执行有什么反例？说出两个。
6. 一次模型调用输出 3 个工具，其中 1 个被拒绝，结果应该有几条？
7. 修改 Session、缩短请求视图、steer 分别影响什么？
8. 如何证明一个工具没有被执行？只看最后回复够吗？

<details><summary>核对要点</summary>

1. 单次模型调用给出决策，运行时执行动作、追加观察并控制下一轮。能写出第 04 节精简版并补终止条件。
2. 第一轮提出调用，Python 返回 703，第二轮模型读结果后组织答案。
3. 前者为协程对象，await 得到文本或 None，部分终态会抛错。后者为异步生成器，用 async for 或 await anext。
4. 流内按 index 分槽，跨消息按调用 ID 配对，调度结果按输入位置整理。
5. length 带调用、refusal 带调用、unknown 带调用均不能直接派发。
6. 合法顶层调用都有 ID 时仍是 3 条，拒绝的那条标为错误。
7. 分别作用于可恢复历史、本轮模型输入和未来安全点的待处理输入。
8. 用有副作用计数的替身工具，在执行、模型请求、事件和持久化四处交叉断言。

</details>

### 第二轮，15 分钟压力追问

<details><summary>① 为何已有最大轮次还要重试限制和超时？</summary>

三个限制约束不同的量。轮次限制模型决策次数，重试限制单轮网络尝试，超时限制某次等待。并发工具、子代理、摘要和后台进程都会影响实际成本。控制任务总耗时还需考虑全局截止时间和预算传播。

</details>

<details><summary>② 如何定位首字延迟变高？</summary>

先拆时间戳，分解上下文准备、摘要、Hook、请求发出至首个模型增量、事件转发和前端渲染。若长历史才慢，优先核对压缩和文件版本扫描。若服务端增量及时、页面滞后，看订阅者和 UI 更新频率。没有测量结果前不承诺具体提升。

</details>

<details><summary>③ 一个工具写完文件后进程崩溃，能保证 exactly-once 吗？</summary>

不能凭 JSONL 配对保证外部副作用恰好一次。描述崩溃窗口、未知结果、幂等键、目标状态核对和人工确认路径。会话写入与外部系统通常不在同一事务里。

</details>

<details><summary>④ 模型经常选错工具，要不要直接换更强模型？</summary>

先分错因。工具名相近就检查描述和选择范围，参数缺失就看 schema 与错误反馈，旧信息干扰就看上下文视图，调度拒绝则看权限与资源。保留固定任务集对比工具选择正确率、参数错误率、成功率、延迟和成本，再决定模型是否是主要瓶颈。

</details>

<details><summary>⑤ 如果部署多个 Web 进程，最先需要重新设计什么？</summary>

会话内存游标、运行实例、审批等待和工作区锁有进程边界。可考虑按会话路由到单一执行者、持久化任务状态、使用共享事件日志和带版本约束的提交。重连游标要有稳定作用域，避免进程重启后误判。这是扩展设计。

</details>

<details><summary>⑥ 为什么不把所有历史都塞进向量库？这和 RAG、ReAct 有什么关系？</summary>

ReAct 可用来描述决策、动作、观察的循环。检索适合找相关资料，工具调用结果配对、当前分支和最新约束仍有严格顺序要求，单靠相似度可能漏掉关键结果。项目这里主要是预算、预览、摘要和尾部保留。若增加检索，可将其作为补充证据并保留来源。

</details>

<details><summary>⑦ 如何讲个人贡献，面试官才有办法验证？</summary>

按实际经历选择动词。读过源码可以说“追踪了”，亲自跑过实验可以说“复现了”，有自己提交的实现与测试再说“实现了”。给出具体文件、输入、观察、失败对照和剩余风险。没有本人基准数据时直接说明数字来自仓库报告。

</details>

### 一个可以亲自做完的项目故事

按实验二亲自跑完并解释结果后，可用以下结构组织，括号内替换为自己的记录。

> 我想验证模型返回工具字段是否一定会导致执行。我构造了同一个计数工具，保持调用 ID 和参数不变，只改变结束原因。分别记录函数调用次数、模型请求数和重新加载后的历史。最容易误判的是【填自己的观察】。我在【具体函数】找到分支原因。这个实验验证了【能证明的范围】，尚未覆盖【例如真实供应商网络中断】。

### 七天复习安排

| 日程 | 主任务 | 当天交付给自己的东西 |
|---|---|---|
| 1 | 01～03，跑普通追踪 | 一张调用图，90 秒录音一次 |
| 2 | 04～05，跑实验二 | 不看源码写出循环和五行终态表 |
| 3 | 06，跑计划追踪 | 手画依赖图，解释一个失败分支和一个锁冲突 |
| 4 | 07～08 | 一张压缩切点图、一张并发写入时序表 |
| 5 | 09～11 | 口述取消、慢读者和撤销冲突各一分钟 |
| 6 | 12～13 | 重算指标，独立增加一个反例或断言 |
| 7 | 14，模拟两轮 | 对照答案，只重讲答错的题 |

**面试前只剩 15 分钟**　先用 2 分钟讲开场，花 4 分钟画乘法流程，3 分钟讲截断与配对，3 分钟讲摘要或锁，最后 3 分钟核对实验数字和个人贡献。每题按 0 分（讲不出）、1 分（能说概念）、2 分（能给源码位置、反例和验证方式）自评。第一轮满分 16，建议至少 13 分并且第 3～6 题没有零分，再练压力追问。这个分数只用于自查。

---

**继续查阅**　[架构与数据流](architecture.md) · [模块与接口参考](module-reference.md) · [开发与交接指南](development.md) · [上次 Core 复习](core-interview-review-01.md) · [学习交接](core-learning-handoff.md)
