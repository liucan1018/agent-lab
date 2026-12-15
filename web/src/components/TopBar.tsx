import {
  Activity,
  Download,
  Ellipsis,
  FileDiff,
  FolderClosed,
  FolderTree,
  Moon,
  PanelLeftOpen,
  Shrink,
  Sun,
  Trash2,
  Keyboard,
  ChevronRight,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";
import type { AgentStore } from "../store/useAgentStore";

interface TopBarProps {
  store: AgentStore;
  sidebarOpen: boolean;
  rightPanel: "" | "files" | "changes" | "tasks";
  onToggleRightPanel: (panel: "files" | "changes" | "tasks") => void;
  onOpen: () => void;
  onNavigate: (id: string) => void;
  theme: "light" | "dark";
  onToggleTheme: () => void;
}

export function TopBar({
  store,
  sidebarOpen,
  rightPanel,
  onToggleRightPanel,
  onOpen,
  onNavigate,
  theme,
  onToggleTheme,
}: TopBarProps) {
  const [more, setMore] = useState(false);
  const actions = useRef<HTMLDivElement>(null);
  const { health, isStreaming, connectionError } = store;
  const workspace = health?.workspace.split(/[\\/]/).filter(Boolean).pop();
  const current = store.sessions.find((s) => s.id === health?.session_id);
  const title =
    current?.name || store.messages.find((m) => m.role === "user")?.content.split("\n")[0] || "新对话";
  const disabled =
    !health?.session_writable ||
    !health.session_id ||
    !store.messages.length ||
    isStreaming ||
    store.isLoading;

  useEffect(() => {
    if (!more) return;
    const close = (e: Event) => {
      if (!actions.current?.contains(e.target as Node)) setMore(false);
    };
    const escape = (e: KeyboardEvent) => {
      if (e.key === "Escape") setMore(false);
    };
    document.addEventListener("pointerdown", close);
    document.addEventListener("focusin", close);
    document.addEventListener("keydown", escape);
    return () => {
      document.removeEventListener("pointerdown", close);
      document.removeEventListener("focusin", close);
      document.removeEventListener("keydown", escape);
    };
  }, [more]);

  const status = connectionError ? "连接中断" : !health ? "连接中" : "服务已连接";
  return (
    <header className="topbar">
      <div className="breadcrumbs">
        {!sidebarOpen && (
          <button className="icon-btn" aria-label="展开侧边栏" onClick={onOpen}>
            <PanelLeftOpen />
          </button>
        )}
        <FolderClosed className="folder-icon" />
        <button className="workspace-name" onClick={() => onNavigate("projects")} title={health?.workspace}>
          {workspace || "工作区"}
        </button>
        <ChevronRight className="crumb-divider" />
        <strong title={title}>{title}</strong>
      </div>
      <div className="top-actions">
        <span className="connection" title={status} aria-label={status}>
          <i className={connectionError ? "offline" : !health ? "busy" : ""} />
          <span>{status}</span>
        </span>
        <button
          type="button"
          className={"btn btn-ghost top-toggle" + (rightPanel === "files" ? " active" : "")}
          aria-pressed={rightPanel === "files"}
          title="工作区文件浏览器"
          onClick={() => onToggleRightPanel("files")}
        >
          <FolderTree />
          <span>文件</span>
        </button>
        <button
          type="button"
          className={"btn btn-ghost top-toggle" + (rightPanel === "changes" ? " active" : "")}
          aria-pressed={rightPanel === "changes"}
          title="任务变更与安全撤销"
          onClick={() => onToggleRightPanel("changes")}
        >
          <FileDiff />
          <span>变更</span>
          {store.tasks[0]?.summary.written_files ? (
            <small className="top-badge">{store.tasks[0].summary.written_files}</small>
          ) : null}
        </button>
        <button
          type="button"
          className={"btn btn-ghost top-toggle" + (rightPanel === "tasks" ? " active" : "")}
          aria-pressed={rightPanel === "tasks"}
          title="任务进度、队列、用量与上下文"
          onClick={() => onToggleRightPanel("tasks")}
        >
          <Activity />
          <span>任务</span>
          {store.queue?.items.length ? (
            <small className="top-badge">{store.queue.items.length}</small>
          ) : store.isStreaming ? (
            <i className="busy" aria-label="运行中" />
          ) : null}
        </button>
        <button
          className="icon-btn"
          onClick={onToggleTheme}
          title={theme === "dark" ? "切换浅色主题" : "切换深色主题"}
          aria-label="切换主题"
        >
          {theme === "dark" ? <Sun /> : <Moon />}
        </button>
        <div className="more" ref={actions}>
          <button
            className="icon-btn"
            title="更多操作"
            aria-label="更多操作"
            aria-expanded={more}
            onClick={() => setMore(!more)}
          >
            <Ellipsis />
          </button>
          {more && (
            <div className="popover" onClick={() => setMore(false)}>
              <button
                disabled={disabled || !health?.model_configured}
                onClick={() => void store.compactSession()}
              >
                <Shrink />
                压缩上下文
              </button>
              <button
                disabled={!health?.session_id || !store.messages.length}
                onClick={() => onNavigate("export")}
              >
                <Download />
                导出 Markdown
              </button>
              <button onClick={() => onNavigate("keys")}>
                <Keyboard />
                键盘快捷键
              </button>
              <button
                disabled={disabled}
                className="danger"
                onClick={() => {
                  if (window.confirm("确定清空当前会话的全部历史？此操作无法撤销。"))
                    void store.clearSession();
                }}
              >
                <Trash2 />
                清空会话
              </button>
            </div>
          )}
        </div>
      </div>
    </header>
  );
}
