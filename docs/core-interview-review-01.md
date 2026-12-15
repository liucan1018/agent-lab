# Agent Lab · Core 实习面试复习笔记 01

**12 月 16 日复习用｜第一章、第二章 2.1–2.2、Python 异步编程**

建议用 15 分钟。先读易错点，再遮住答案口述项目，最后默写两个异步方法。下一课从 [events.py](../src/core/events.py) 开始。

## 1. 先纠正四个易错点

| 容易混淆的地方 | 准确说法 |
|---|---|
| 模型怎么记住我叫张三？ | 运行时把相关历史或摘要放进本次请求。MessageQueue 管理运行中追加的指令和追问。 |
| 同时查三座城市要请求模型几次？ | 如果首轮一次提出三个调用，第二轮总结，就是两次模型请求、三次工具执行、六条会话消息。 |
| 协程函数返回 int？ | 对于仅有 `return 123` 的 `async def a()`，调用 `a()` 得到协程对象，`await a()` 才得到整数。 |
| 能用 `await b()` 拿到第一个 yield 吗？ | 若 b 是异步生成器函数，直接等待会抛出 TypeError。用 `g = b()`，然后 `await anext(g)`，或用 `async for`。异步不保证线程安全。 |

## 2. 用 40 秒介绍项目

> Agent Lab 是一个 Python 异步 Agent 运行时。LLM 层把不同供应商的数据转换成统一类型。Core 层组织上下文、请求模型，并根据完整回复决定下一步。模型提出工具调用后，运行时执行工具，把结果按调用 ID 写回历史，再让模型决定继续操作还是给出答案。运行过程中，应用可以消费事件流展示进度，Session 保存会话分支，支持后续恢复。

### 跟踪一次查天气的请求

| 顺序 | 会话消息角色 | 内容 |
|---|---|---|
| 1 | user | 比较北京、上海、广州的天气 |
| 2 | assistant | 一条消息包含三个 ToolCall，ID 分别为 A、B、C |
| 3 | tool | A 对应北京的结果 |
| 4 | tool | B 对应上海的结果 |
| 5 | tool | C 对应广州的结果 |
| 6 | assistant | 对三个城市进行比较 |

第一次请求带上系统提示词、用户消息和工具定义。第二次请求带上相关上下文，包括上表第 1–5 条消息。单独发一个温度值会丢失用户目标和调用关系。

**计数口诀**　数模型轮次看 assistant，数工具结果看 tool。一次用户输入、每轮一条 assistant、每个调用一条结果、无额外消息时，历史条数 = 1 + 模型轮数 + 工具结果数。此处不计请求时另加的系统提示词、流式分片和事件。重试等复杂路径需单独分析。

### 面试官继续追问时

- **为什么要有调用 ID？** 同一个工具可能被调用多次，结果也可能乱序返回。用 ID 关联请求和结果，失败、中断也要补齐配对。结果消息的数量不一定等于实际执行成功的次数。
- **看到工具参数就能执行吗？** 等完整助手消息，检查 `metadata.stop_reason == "tool_calls"`，再校验调用与参数。截断的流里也可能出现部分参数，过早执行可能产生副作用。
- **为什么结果还要交给模型？** 模型可综合多个结果、修正参数或选择下一步。如果业务只需要工具原始输出，可以设计提前结束路径。
- **能并发吗？** 独立网络查询可以考虑有上限的并发。先创建再读取有依赖，两个写同一文件的操作可能冲突。模型一轮提出多个调用，不代表运行时一定并发执行。
- **怎么防止无限循环？** 项目用 `max_turns` 限制轮次。进一步可考虑重复失败检测、单次工具超时和费用预算。轮次上限无法解除单次工具永久阻塞。

源码入口：[调度循环](../src/core/loop/runner.py) · [模型轮次](../src/core/loop/model_turn.py) · [工具轮次](../src/core/loop/tool_turn.py) · [历史配对](../src/core/tool_history.py)

## 3. 分清历史、上下文与队列

| 模块 | 回答的问题 | 例子 |
|---|---|---|
| [Session](../src/core/session/session.py) | 恢复会话需要保留什么？ | 完整会话分支、消息及其关联 |
| [Context](../src/core/context/manager.py) | 本轮模型要看到什么？ | 系统提示、早期摘要、近期消息 |
| [MessageQueue](../src/core/message_queue.py) | 运行过程中用户又说了什么？ | steering 在安全点转向，follow-up 排队追问 |

长对话会增加输入成本、延迟和超出上下文窗口的风险。可以按 Token 预算压缩请求视图，保留近期细节以及工具配对，同时保留可恢复的完整历史。

## 4. 数据类型与接口

| 类型 | 表示什么 |
|---|---|
| Message | 一条消息，assistant 消息可以包含多个工具调用 |
| ToolCall | 一次工具调用请求，包括 ID、名称和参数 |
| Response | 完整模型响应 |
| StreamChunk | 模型流里的一段数据 |
| Event | 运行时发生的事，例如消息更新、工具开始、Agent 结束 |

**[LLMProtocol](../src/core/types.py) 的价值**　Core 依赖协议声明的行为，便于替换供应商或注入 FakeLLM。实现类无需显式继承协议，但方法签名和数据语义要兼容。供应商格式差异由适配层处理。

**检查边界**　静态类型检查器可以发现签名不兼容。加上 `@runtime_checkable` 后可使用 `isinstance` 做成员检查，但不会完整核对参数和返回值。协议要求 `run(self) -> str` 时，仅提供 `run(self, x: int) -> int` 的类仍可能通过运行时检查。

## 5. Python 异步速查

| 函数体 | 调用 f() 得到 | 如何取值 |
|---|---|---|
| `def f(): return 1` | 整数 1 | 直接调用 |
| `def f(): yield 1` | 生成器 | `next(g)` 或 `for` |
| `async def f(): return 1` | 协程对象 | `await f()` |
| `async def f(): yield 1` | 异步生成器 | `await anext(g)` 或 `async for` |

后三种调用时都不会立即执行函数体。生成器每次遇到 yield 会暂停并保留局部状态。取下一项时才继续，耗尽后分别抛出 StopIteration 或 StopAsyncIteration，循环语句会处理结束信号。

- **执行顺序**　创建协程后，直到等待或调度它才执行。await 遇到需要挂起的等待时，事件循环可以运行其他就绪任务。
- **串行与并发**　依次等待 2 秒和 3 秒约需 5 秒。用 gather 并发等待 4、2、3 秒约需 4 秒。成功时结果按传参顺序排列。单线程也能并发，跨 await 修改共享状态仍可能产生竞态。
- **接口签名**　协议用 `def achat_stream(...) -> AsyncIterator[StreamChunk]` 表达调用后直接拿到异步迭代器。实现可以用 `async def` 配合 yield。获取完整结果则用 `await llm.achat(...)`。

### 手写题参考实现

```python
import asyncio


async def llm_stream():
    for text in ["你好", "，", "我是AI助手"]:
        await asyncio.sleep(0.01)
        yield text


class Agent:
    async def prompt_stream(self):
        async for chunk in llm_stream():
            yield chunk

    async def run(self):
        parts = []
        async for chunk in self.prompt_stream():
            parts.append(chunk)
        return "".join(parts)


async def main():
    agent = Agent()
    async for text in agent.prompt_stream():
        print(text, end="", flush=True)
    print()
    print(await agent.run())


asyncio.run(main())
```

两种调用各启动一次生成过程。教学版拼接字符串。真实的 [Agent.run](../src/core/agent.py) 消费事件流，记录 AgentEnd，等流结束完成清理，再按终态返回文本或抛错。不要把每次 MessageUpdate 都当成独立历史消息。

## 6. 合上笔记自测

1. 第一轮发起两个工具调用，第二轮三个，第三轮总结。按顺序说出所有会话角色。
2. 用户说过姓名，几轮后模型还能答出。Session、Context、MessageQueue 各负责什么？
3. 协程 test 的函数体打印 A 并返回 100。依次执行 `print("B")`、`c = test()`、`print("C")`、`print(await c)`，输出顺序是什么？
4. 异步生成器依次产生 1 和 2。怎样逐个取到这两个值？为什么不能每次重新调用生成器函数？
5. 先依次等待 2、3 秒，再并发等待 4、2、3 秒，每个任务返回自身秒数。总耗时和并发结果是什么？
6. 不看参考实现，默写 prompt_stream 和 run。真实项目为什么需要等事件流消费完再返回？

<details>
<summary>做完再展开核对答案</summary>

1. 共 9 条。user → assistant → tool → tool → assistant → tool → tool → tool → assistant。
2. Session 保留历史，Context 向本轮请求提供姓名所在的消息或摘要，MessageQueue 接收运行期间的追加指令。这次回忆姓名不依赖队列。
3. B → C → A → 100。创建协程时函数体尚未执行。
4. 先建一次 `g = f()`，连续两次 `await anext(g)`。每次调用 f 都会创建独立的新生成器，重新从第一项开始。
5. 约 9 秒，结果为 `[4, 2, 3]`。
6. 外层用 async for 消费并 yield 转发，run 收集并返回。真实项目要让事件流的 finally 完成清理，再处理 AgentEnd 的终态。

</details>
