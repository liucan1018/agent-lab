import React from "react";
import type { AgentStore } from "../store/useAgentStore";
import type { ApprovalPolicy } from "../types/protocol";

export interface SidebarPanelProps {
  store: AgentStore;
}

export interface SidebarPanelDefinition {
  id: string;
  label: string;
  order?: number;
  render: React.FC<SidebarPanelProps>;
}

const panels = new Map<string, SidebarPanelDefinition>();

/** 注册侧边栏面板（例如后续扩展 Memory、Tasks、Subagents 面板只需调用此函数）。 */
export function registerPanel(panel: SidebarPanelDefinition): void {
  panels.set(panel.id, panel);
}

export function getRegisteredPanels(): SidebarPanelDefinition[] {
  return Array.from(panels.values()).sort((a, b) => (a.order ?? 100) - (b.order ?? 100));
}

const SessionsPanel: React.FC<SidebarPanelProps> = ({ store }) => {
  return (
    <div className="list-stack">
      <button
        type="button"
        className="btn btn-primary"
        disabled={store.isStreaming}
        onClick={() => void store.createSession()}
        style={{ width: "100%", marginBottom: 6 }}
      >
        + 新建会话
      </button>

      {store.sessions.length === 0 ? (
        <div style={{ color: "var(--text-muted)", fontSize: 12, padding: "8px 4px" }}>
          暂无历史会话
        </div>
      ) : (
        store.sessions.map((s) => (
          <div
            key={s.id}
            className={`list-item ${s.is_active ? "active" : ""}`}
            onClick={() => {
              if (!store.isStreaming && !s.is_active) {
                void store.resumeSession(s.id);
              }
            }}
          >
            <div className="list-item-main">
              <div className="list-item-title" title={s.id}>
                {s.id}
              </div>
              <div className="list-item-sub">{s.entries} 条记录</div>
            </div>
            <button
              type="button"
              className="btn btn-ghost"
              title="删除会话"
              disabled={store.isStreaming}
              onClick={(e) => {
                e.stopPropagation();
                void store.deleteSession(s.id);
              }}
              style={{ padding: "2px 6px", fontSize: 11 }}
            >
              删除
            </button>
          </div>
        ))
      )}
    </div>
  );
};

const ToolsPanel: React.FC<SidebarPanelProps> = ({ store }) => {
  if (store.tools.length === 0) {
    return (
      <div style={{ color: "var(--text-muted)", fontSize: 12, padding: "8px 4px" }}>
        暂无已激活工具
      </div>
    );
  }
  return (
    <div className="list-stack">
      {store.tools.map((t) => (
        <div
          key={t.name}
          style={{
            padding: "8px 10px",
            borderRadius: "var(--radius-sm)",
            border: "1px solid var(--border)",
            background: "var(--bg-app)",
          }}
        >
          <div
            style={{
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              gap: 6,
              marginBottom: 4,
            }}
          >
            <code style={{ fontFamily: "var(--font-mono)", fontSize: 12, fontWeight: 600 }}>
              {t.name}
            </code>
            {t.is_parallel_safe && <span className="badge completed">并发安全</span>}
          </div>
          <div style={{ fontSize: 12, color: "var(--text-muted)" }}>
            {t.prompt_snippet || t.description}
          </div>
        </div>
      ))}
    </div>
  );
};

const SettingsPanel: React.FC<SidebarPanelProps> = ({ store }) => {
  const health = store.health;
  if (!health) {
    return <div style={{ color: "var(--text-muted)", fontSize: 12 }}>未连接后端服务</div>;
  }

  return (
    <div>
      <div className="setting-row">
        <span className="setting-label">审批策略（Approval Policy）</span>
        <select
          className="select-sm"
          value={health.approval}
          disabled={store.isStreaming}
          onChange={(e) => void store.updateConfig({ approval: e.target.value as ApprovalPolicy })}
        >
          <option value="safe">safe（拦截高危命令）</option>
          <option value="ask">ask（所有写操作与命令需确认）</option>
          <option value="auto">auto（自动放行）</option>
        </select>
      </div>

      <div className="setting-row">
        <label
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            cursor: "pointer",
          }}
        >
          <span className="setting-label">启用 Shell 工具</span>
          <input
            type="checkbox"
            checked={health.enable_shell}
            disabled={store.isStreaming}
            onChange={(e) => void store.updateConfig({ enable_shell: e.target.checked })}
          />
        </label>
      </div>

      <div className="setting-row">
        <span className="setting-label">最大推理轮次（max_turns）</span>
        <input
          type="number"
          min={1}
          max={200}
          className="select-sm"
          defaultValue={health.max_turns}
          disabled={store.isStreaming}
          onBlur={(e) => {
            const val = Number(e.target.value);
            if (Number.isInteger(val) && val >= 1 && val !== health.max_turns) {
              void store.updateConfig({ max_turns: val });
            }
          }}
        />
      </div>

      <div className="setting-row" style={{ borderBottom: "none" }}>
        <span className="setting-label">工作区路径</span>
        <code
          style={{
            fontSize: 11.5,
            fontFamily: "var(--font-mono)",
            color: "var(--text-muted)",
            wordBreak: "break-all",
          }}
        >
          {health.workspace}
        </code>
      </div>
    </div>
  );
};

/** 注册默认侧边栏面板。 */
export function registerBuiltinPanels(): void {
  registerPanel({ id: "sessions", label: "会话", order: 10, render: SessionsPanel });
  registerPanel({ id: "tools", label: "工具", order: 20, render: ToolsPanel });
  registerPanel({ id: "settings", label: "配置", order: 30, render: SettingsPanel });
}
