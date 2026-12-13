# Agent Lab Web 前端

Agent Lab 是一个面向本地代码仓库的中文工作台。前端使用 React 19、TypeScript、Vite 和 Lucide，通过 REST 管理会话、配置与工具，通过 SSE 展示模型输出和审批请求。

![Agent Lab 工作台](../docs/images/agent-lab-web.png)

## v0.2 首次启动

在仓库根目录执行以下命令。需要 Python 3.11+、uv、Node.js 和 npm。没有模型密钥也可启动、查看项目和历史会话。

```powershell
uv sync --locked
Set-Location web
npm ci
npm run build
Set-Location ..
uv run --locked --offline agent-lab-web --provider deepseek
```

打开 [本地工作台](http://127.0.0.1:8000)。右上角的连接指示只代表 Web 服务状态。模型上次测试结果显示在输入框下方。

1. 点击「配置模型」，选择 DeepSeek 或 OpenAI。输入模型名和显示名称。自定义端点使用 Chat Completions 协议，支持 HTTPS 或本机回环 HTTP，填基础地址即可。
2. 选择后端环境变量 `DEEPSEEK_API_KEY` 或 `OPENAI_API_KEY`，也可以输入密钥并选择仅本次服务使用。Windows 还支持用当前用户的 DPAPI 加密保存。系统加密失败时需手动选择其他方式。切换目标端点后须重新选择凭据。环境变量仅可用于启动时绑定的地址。
3. 保存后可点击「测试连接」。测试只发送一条简短消息，请求一个输出 token，无工具和历史，15 秒超时，可取消，可能产生少量费用。跳过测试时会保留未测试标识。测试结果仅在当前服务中有效。
4. 确认项目路径、Git 状态与读写权限，选择「确认并打开」。进入项目不会触发模型请求。

模型配置由同一服务的所有项目共用。保存或切换只影响之后发起的任务。首次启动时会尝试读取所选供应商的启动参数和环境变量。以后优先使用保存的配置，进程内密钥重启后需要重新填写。Web 访问令牌对应 `--auth-token`，在「设置」里单独填写，会保存到浏览器本地存储。请勿将模型密钥填入该字段、消息、附件或 `VITE_*` 变量。

## 多项目与权限

默认仅允许启动工作区及其子目录。要打开其他仓库，可以重复传入 `--allow-root`，将示例路径替换为本机已有目录。

```powershell
uv run agent-lab-web --workspace C:\code\agent-lab --allow-root C:\code\another-repo --no-shell
```

- 点击顶部项目名或「项目管理」。输入绝对路径或相对启动工作区的路径，检查实际目录后再确认。最近项目可固定、移除、重新定位。移除快捷入口会保留原始目录与会话。
- 切换时，原任务在原目录继续运行。侧栏提示待审批的项目，回到对应项目处理。可写项目一次执行一个对话任务，不同项目可以同时运行。草稿和待发送附件按项目、会话隔离，仅保存在当前页面内。
- 只读项目仅提供浏览和查询工具，会话目录不可写时禁用发送和摘要。Web 默认使用 `--approval ask`，文件修改和 Shell 命令需逐次确认。Shell 继承本机用户的系统权限，处理不可信项目时建议使用 `--no-shell`。
- 模型元数据、加密凭据与项目快捷入口在用户主目录 `~/.agent-lab/web/<启动项目ID>/` 下。会话仍归各项目的 `.agent-lab/sessions/` 所有，兼容读取 `.my_agent_core/sessions/`。不同启动工作区各自维护配置。
- 浏览器访问的是后端所在机器的目录。远程使用时请配置 Web 访问令牌并通过可信 HTTPS 连接传输凭据。

## 工作台操作

| 操作 | 使用方式 |
| --- | --- |
| 创建对话 | 点击「新对话」或按 `Alt+N`。发送首条消息后才会创建会话文件 |
| 查找会话 | 按 `Ctrl+K`（macOS 用 `⌘ K`）按名称或 ID 搜索。运行中的会话可以切回并继续接收事件 |
| 插入提示词 | 点击首页的快捷任务，或在空输入框输入 `/` 打开提示词库。选中后可编辑，按 `Enter` 发送，`Shift+Enter` 换行 |
| 附带代码 | 点回形针选择一个不超过 64 KB 的 UTF-8 文本文件。发送时文件名和全文会加入消息，一并写入会话并发送给模型 |
| 查看工具 | 点「工具箱」查看当前可用工具及参数。对话中展开工具卡片查看输出、命令和文件差异 |
| 调整运行设置 | 点击输入框的模型名管理配置。在侧栏「设置」中调整审批策略、Shell 开关和轮次上限。服务端启动时设定的限制仍然适用 |
| 管理上下文 | 顶栏「更多操作」提供压缩和清空操作。清空会删除该会话的历史，执行前会要求确认 |

窄屏设备通过左上角按钮展开导航。`Esc` 关闭弹窗或抽屉。首次打开跟随系统主题，之后记住右上角的手动选择。

## 开发与验证

保留后端运行，在另一个终端进入 `web/`，运行 `npm run dev`。访问 [Vite 开发服务器](http://localhost:5173)，`/api` 请求将代理到 `127.0.0.1:8000`。修改前端后在 `web/` 执行以下检查。

```powershell
npx tsc --noEmit
npm run build
```

## 目录结构与拓展指南

```text
web/src/
├── types/protocol.ts          # 与后端 schemas.py 对齐的强类型协议
├── api/client.ts              # REST + SSE 流式客户端
├── store/useAgentStore.ts     # 集中式状态管理与 SSE 事件归约
├── registry/                  # 核心可拓展注册表
│   ├── toolRenderers.tsx      # 工具结果渲染器注册表（内置 edit_file diff / bash / default）
│   └── panelRegistry.tsx      # 导航面板注册表（会话 / 工具箱 / 设置）
├── components/                # 导航、像素场景、提示词、输入框、对话时间线与弹窗
└── styles/                    # 主题变量、布局、侧栏、输入框、消息和弹窗
```

### 拓展自定义工具渲染器

在 `src/main.tsx` 或自定义扩展模块中调用 `registerToolRenderer`：

```tsx
import { registerToolRenderer } from "./registry";

registerToolRenderer("my_custom_tool", ({ toolCall }) => (
  <div>自定义视图：{toolCall.result}</div>
));
```

### 拓展侧边栏面板（例如 Memory / Tasks / Subagents）

调用 `registerPanel` 添加导航入口，点击后在弹窗中渲染面板。

```tsx
import { registerPanel } from "./registry";

registerPanel({
  id: "tasks",
  label: "任务",
  order: 25,
  render: ({ store }) => <div>当前会话：{store.health?.session_id}</div>,
});
```
