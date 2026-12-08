import React from "react";
import type { HealthResponse } from "../types/protocol";

interface TopBarProps {
  sidebarOpen: boolean;
  onToggleSidebar: () => void;
  sessionTitle: string;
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
  sessionTitle,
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
          <button
            type="button"
            className="icon-btn"
            onClick={onToggleSidebar}
            title="展开侧边栏"
            aria-label="展开侧边栏"
          >
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
              <rect x="3" y="4" width="18" height="16" rx="3" />
              <path d="M9 4v16" />
            </svg>
          </button>
        )}
        <span className="topbar-title" title={sessionTitle}>
          {sessionTitle}
        </span>
        {isStreaming && (
          <span className="meta-pill">
            <span className="status-dot busy" />
            运行中
          </span>
        )}
      </div>

      <div className="topbar-right">
        <button
          type="button"
          className="btn btn-ghost"
          disabled={!health?.session_id || isStreaming}
          onClick={onCompact}
          title="手动压缩当前会话上下文"
        >
          压缩
        </button>
        <button
          type="button"
          className="btn btn-ghost"
          disabled={!health?.session_id || isStreaming}
          onClick={onClear}
          title="清空当前会话历史"
        >
          清空
        </button>
        <button
          type="button"
          className="icon-btn"
          onClick={onToggleTheme}
          title={theme === "dark" ? "切换为浅色主题" : "切换为深色主题"}
          aria-label="切换主题"
        >
          {theme === "dark" ? (
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
              <circle cx="12" cy="12" r="4" />
              <path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41" />
            </svg>
          ) : (
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
              <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z" />
            </svg>
          )}
        </button>
      </div>
    </header>
  );
};
