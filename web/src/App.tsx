import React, { useEffect, useMemo, useState } from "react";
import { ChatTimeline } from "./components/ChatTimeline";
import { Composer } from "./components/Composer";
import { Sidebar } from "./components/Sidebar";
import { TopBar } from "./components/TopBar";
import { useAgentStore } from "./store/useAgentStore";

function getInitialTheme(): "light" | "dark" {
  const saved = window.localStorage.getItem("agent-lab-theme");
  if (saved === "dark" || saved === "light") return saved;
  return window.matchMedia?.("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

export const App: React.FC = () => {
  const store = useAgentStore();
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [theme, setTheme] = useState<"light" | "dark">(getInitialTheme);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    window.localStorage.setItem("agent-lab-theme", theme);
  }, [theme]);

  const activeSessionTitle = useMemo(() => {
    const sid = store.health?.session_id;
    if (!sid) return "新对话";
    const found = store.sessions.find((s) => s.id === sid);
    return found?.name || sid;
  }, [store.health?.session_id, store.sessions]);

  return (
    <div className="app-shell">
      <Sidebar open={sidebarOpen} store={store} onClose={() => setSidebarOpen(false)} />

      <div className="main-pane">
        <TopBar
          sidebarOpen={sidebarOpen}
          onToggleSidebar={() => setSidebarOpen((v) => !v)}
          sessionTitle={activeSessionTitle}
          health={store.health}
          isStreaming={store.isStreaming}
          theme={theme}
          onToggleTheme={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
          onCompact={() => void store.compactSession()}
          onClear={() => void store.clearSession()}
        />

        {(store.connectionError || store.notices.length > 0) && (
          <div className="notice-stack">
            {store.connectionError && (
              <div className="notice-bar error">
                <span>无法连接后端服务：{store.connectionError}（请确认已启动 agent-lab-web）</span>
                <button
                  type="button"
                  className="btn btn-ghost"
                  onClick={() => void store.refreshAll()}
                >
                  重试
                </button>
              </div>
            )}
            {store.notices.map((n) => (
              <div key={n.id} className={`notice-bar ${n.level}`}>
                <span>{n.text}</span>
                <button
                  type="button"
                  className="icon-btn"
                  style={{ width: 22, height: 22 }}
                  onClick={() => store.dismissNotice(n.id)}
                  title="关闭提示"
                >
                  <svg width="12" height="12" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round">
                    <path d="M4 4l8 8M12 4l-8 8" />
                  </svg>
                </button>
              </div>
            ))}
          </div>
        )}

        <ChatTimeline
          messages={store.messages}
          pendingApprovals={store.pendingApprovals}
          workspace={store.health?.workspace}
          onQuickPrompt={(prompt) => void store.sendMessage(prompt)}
          onDecideApproval={(id, approved) => void store.decideApproval(id, approved)}
        />

        <Composer
          health={store.health}
          isStreaming={store.isStreaming}
          disabled={!store.health || store.isLoading}
          onSend={(text) => void store.sendMessage(text)}
          onAbort={() => void store.abort()}
        />
      </div>
    </div>
  );
};

export default App;
