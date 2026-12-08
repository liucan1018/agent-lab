import React, { useMemo, useState } from "react";
import { getRegisteredPanels } from "../registry";
import type { AgentStore } from "../store/useAgentStore";

interface SidebarProps {
  open: boolean;
  store: AgentStore;
  onClose: () => void;
}

function getWorkspaceBasename(path?: string): string {
  if (!path) return "未连接工作区";
  const normalized = path.replace(/[\\/]+$/, "");
  const parts = normalized.split(/[\\/]/);
  return parts[parts.length - 1] || normalized;
}

export const Sidebar: React.FC<SidebarProps> = ({ open, store, onClose }) => {
  const panels = useMemo(() => getRegisteredPanels(), []);
  const [activeId, setActiveId] = useState<string>(() => panels[0]?.id ?? "sessions");

  const activePanel = panels.find((p) => p.id === activeId) ?? panels[0];
  const PanelComponent = activePanel?.render;

  return (
    <aside className={`sidebar ${open ? "" : "collapsed"}`}>
      <div className="sidebar-header">
        <div className="brand">
          <span className="brand-mark" aria-hidden="true">
            <svg width="13" height="13" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round">
              <path d="M5 4.5L1.8 8 5 11.5M11 4.5L14.2 8 11 11.5M9.2 3L6.8 13" />
            </svg>
          </span>
          <span>Agent Lab</span>
        </div>
        <button
          type="button"
          className="icon-btn"
          onClick={onClose}
          title="收起侧边栏"
          aria-label="收起侧边栏"
        >
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
            <rect x="3" y="4" width="18" height="16" rx="3" />
            <path d="M9 4v16" />
          </svg>
        </button>
      </div>

      <div className="sidebar-nav-actions">
        <button
          type="button"
          className="new-thread-btn"
          onClick={() => {
            setActiveId("sessions");
            void store.createSession();
          }}
        >
          <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
            <path d="M12 20h9" />
            <path d="M16.5 3.5a2.12 2.12 0 1 1 3 3L7 19l-4 1 1-4Z" />
          </svg>
          <span>新对话</span>
        </button>
      </div>

      <div className="sidebar-tabs" role="tablist">
        {panels.map((panel) => (
          <button
            key={panel.id}
            type="button"
            role="tab"
            aria-selected={panel.id === activePanel?.id}
            className={`sidebar-tab ${panel.id === activePanel?.id ? "active" : ""}`}
            onClick={() => setActiveId(panel.id)}
          >
            {panel.label}
          </button>
        ))}
      </div>

      <div className="sidebar-body">
        {PanelComponent ? <PanelComponent store={store} /> : null}
      </div>

      <div className="sidebar-footer" title={store.health?.workspace || ""}>
        <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" style={{ flexShrink: 0 }}>
          <path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z" />
        </svg>
        <span style={{ overflow: "hidden", textOverflow: "ellipsis" }}>
          {getWorkspaceBasename(store.health?.workspace)}
        </span>
      </div>
    </aside>
  );
};
