import { useEffect, useState } from "react";
import { requestJson } from "../api/client";
import type { ProjectList } from "../types/workbench";
import {
  Blocks,
  FolderOpen,
  Cpu,
  Keyboard,
  Library,
  PanelLeftClose,
  Plus,
  Search,
  Settings2,
  Wrench,
} from "lucide-react";
import { getRegisteredPanels } from "../registry";
import type { AgentStore } from "../store/useAgentStore";

interface SidebarProps {
  store: AgentStore;
  onClose: () => void;
  onNavigate: (id: string) => void;
  onSelect: () => void;
  onNew: () => void;
}

export function Sidebar({ store, onClose, onNavigate, onSelect, onNew }: SidebarProps) {
  const [pending, setPending] = useState("");
  const id = store.health?.project_id;
  useEffect(() => {
    if (!id) return;
    let active = true;
    function check() {
      void requestJson<ProjectList>("/projects")
        .then((data) => {
          if (active)
            setPending(
              data.projects
                .filter((p) => p.pending.length)
                .map((p) => p.name + " 有 " + p.pending.length + " 项待确认")
                .join(" · "),
            );
        })
        .catch(() => {});
    }
    check();
    const timer = setInterval(check, 3000);
    return () => {
      active = false;
      clearInterval(timer);
    };
  }, [id]);
  const panels = getRegisteredPanels();
  const Sessions = panels.find((panel) => panel.id === "sessions")?.render;
  return (
    <aside className="sidebar" aria-label="工作台导航">
      <header className="sidebar-header">
        <div className="brand">
          <img src="/mark.svg" alt="" width="30" height="30" />
          Agent Lab
        </div>
        <button className="icon-btn" onClick={onClose} title="收起侧边栏" aria-label="收起侧边栏">
          <PanelLeftClose />
        </button>
      </header>
      <nav className="nav-list">
        <button className="nav-row new-chat" onClick={onNew} disabled={store.isLoading}>
          <Plus />
          <span>新对话</span>
          <kbd>Alt N</kbd>
        </button>
        <button className="nav-row" onClick={() => onNavigate("projects")}>
          <FolderOpen />
          <span>项目管理</span>
        </button>
        {pending && (
          <button className="pending-project" onClick={() => onNavigate("projects")}>
            {pending}
          </button>
        )}
        <button className="nav-row" onClick={() => onNavigate("models")}>
          <Cpu />
          <span>模型配置</span>
        </button>
        <button className="nav-row" onClick={() => onNavigate("search")}>
          <Search />
          <span>搜索会话</span>
          <kbd>{navigator.platform.includes("Mac") ? "⌘ K" : "Ctrl K"}</kbd>
        </button>
        <button className="nav-row" onClick={() => onNavigate("prompts")}>
          <Library />
          <span>提示词库</span>
        </button>
        {panels
          .filter((p) => p.id !== "sessions" && p.id !== "settings")
          .map((panel) => (
            <button key={panel.id} className="nav-row" onClick={() => onNavigate(panel.id)}>
              {panel.id === "tools" ? <Wrench /> : <Blocks />}
              <span>{panel.label}</span>
              {panel.id === "tools" && <small>{store.tools.length}</small>}
            </button>
          ))}
      </nav>
      <div className="recent-label">最近会话</div>
      <div className="sidebar-history">{Sessions && <Sessions store={store} onSelect={onSelect} />}</div>
      <footer className="sidebar-footer">
        <button className="nav-row" onClick={() => onNavigate("settings")}>
          <Settings2 />
          设置
        </button>
        <button
          className="icon-btn"
          onClick={() => onNavigate("keys")}
          title="键盘快捷键"
          aria-label="键盘快捷键"
        >
          <Keyboard />
        </button>
      </footer>
    </aside>
  );
}
