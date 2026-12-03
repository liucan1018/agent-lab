# Agent Lab Web 前端

基于 **React 19 + TypeScript + Vite** 的简洁、可拓展前端工作台，通过 REST + SSE 与 `src/agent_lab/web/` FastAPI 服务通信。

## 快速启动

### 1. 安装依赖（在可联网环境下执行一次）

```powershell
# 仓库根目录：同步 Python 依赖（包含 fastapi、uvicorn）
uv sync

# 前端目录：安装 Node 依赖
cd web
npm install
```

### 2. 开发模式（前后端热重载）

```powershell
# 终端 1：启动 FastAPI 后端（默认监听 127.0.0.1:8000）
uv run agent-lab-web --provider openai

# 终端 2：启动 Vite 前端（默认监听 http://localhost:5173，已配置 /api 代理）
cd web
npm run dev
```

### 3. 生产单进程模式

```powershell
# 构建前端产物至 web/dist
cd web
npm run build

# 启动后端，自动托管 web/dist 静态资源
cd ..
uv run agent-lab-web --provider openai
```

访问 `http://127.0.0.1:8000` 即可使用。

---

## 目录结构与拓展指南

```text
web/src/
├── types/protocol.ts          # 与后端 schemas.py 对齐的强类型协议
├── api/client.ts              # REST + SSE 流式客户端
├── store/useAgentStore.ts     # 集中式状态管理与 SSE 事件归约
├── registry/                  # 核心可拓展注册表
│   ├── toolRenderers.tsx      # 工具结果渲染器注册表（内置 edit_file diff / bash / default）
│   └── panelRegistry.tsx      # 侧边栏面板注册表（内置 会话 / 工具 / 配置）
├── components/                # 纯展示与交互组件
└── styles/                    # CSS Variables 亮/暗主题设计系统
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

调用 `registerPanel` 即可自动出现在侧边栏标签页中：

```tsx
import { registerPanel } from "./registry";

registerPanel({
  id: "tasks",
  label: "任务",
  order: 25,
  render: ({ store }) => <div>当前会话：{store.health?.session_id}</div>,
});
```
