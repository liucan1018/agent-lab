import React, { useEffect, useState } from "react";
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

  return (
    <div className="app-shell">
      <Sidebar open={sidebarOpen} store={store} onClose={() => setSidebarOpen(false)} />

      <div className="main-pane">
        <TopBar
          sidebarOpen={sidebarOpen}
          onToggleSidebar={() => setSidebarOpen((v) => !v)}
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
                <span>无法连接后端服务：{store.connectionError}（请确认已启动 `agent-lab-web`）</span>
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
                  className="btn btn-ghost"
                  style={{ padding: "1px 6px" }}
                  onClick={() => store.dismissNotice(n.id)}
                >
                  ✕
                </button>
              </div>
            ))}
          </div>
        )}

        <ChatTimeline
          messages={store.messages}
          pendingApprovals={store.pendingApprovals}
          onQuickPrompt={(prompt) => void store.sendMessage(prompt)}
          onDecideApproval={(id, approved) => void store.decideApproval(id, approved)}
        />

        <Composer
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
