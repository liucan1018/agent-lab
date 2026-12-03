import React from "react";
import type { HealthResponse } from "../types/protocol";

interface TopBarProps {
  sidebarOpen: boolean;
  onToggleSidebar: () => void;
  health: HealthResponse | null;
  isStreaming: boolean;
  theme: "light" | "dark";
  onToggleTheme: () => void;
  onCompact: () => void;
  onClear: () => void;
}

export const TopBar: React.FC<TopBarProps> = ({
  sidebarOpen,
  onToggleSidebar,
  health,
  isStreaming,
  theme,
  onToggleTheme,
  onCompact,
  onClear,
}) => {
  return (
    <header className="topbar">
      <div className="topbar-left">
        {!sidebarOpen && (
          <button type="button" className="btn btn-ghost" onClick={onToggleSidebar} title="展开侧边栏">
            ☰
          </button>
        )}
        <span className="meta-pill">
          <span className={`status-dot ${isStreaming ? "busy" : ""}`} />
          {health ? `${health.provider} / ${health.model}` : "未连接"}
        </span>
        {health && (
          <span className="meta-pill" title={`审批策略：${health.approval}`}>
            审批: {health.approval}
          </span>
        )}
      </div>

      <div className="topbar-right">
        <button
          type="button"
          className="btn"
          disabled={!health || isStreaming}
          onClick={onCompact}
          title="手动压缩当前会话上下文"
        >
          压缩
        </button>
        <button
          type="button"
          className="btn"
          disabled={!health || isStreaming}
          onClick={onClear}
          title="清空当前会话历史"
        >
          清空
        </button>
        <button
          type="button"
          className="btn btn-ghost"
          onClick={onToggleTheme}
          title="切换亮/暗主题"
        >
          {theme === "dark" ? "浅色" : "深色"}
        </button>
      </div>
    </header>
  );
};
