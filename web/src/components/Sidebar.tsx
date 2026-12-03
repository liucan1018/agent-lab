import React, { useMemo, useState } from "react";
import { getRegisteredPanels } from "../registry";
import type { AgentStore } from "../store/useAgentStore";

interface SidebarProps {
  open: boolean;
  store: AgentStore;
  onClose: () => void;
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
          <span className="brand-dot" />
          <span>Agent Lab</span>
        </div>
        <button type="button" className="btn btn-ghost" onClick={onClose} title="收起侧边栏">
          ✕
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
    </aside>
  );
};
