import React, { useState } from "react";
import { getAuthToken, setAuthToken } from "../api/client";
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
  const [editingId, setEditingId] = useState<string | null>(null);
  const [draftName, setDraftName] = useState<string>("");

  const beginEdit = (id: string, currentName?: string | null) => {
    setEditingId(id);
    setDraftName(currentName ?? "");
  };

  const commitEdit = (id: string, originalName?: string | null) => {
    const trimmed = draftName.trim();
    const prev = (originalName ?? "").trim();
    setEditingId(null);
    if (trimmed !== prev) {
      void store.renameSession(id, trimmed);
    }
  };

  return (
    <div className="list-stack">
      <div className="sidebar-section-label">最近会话</div>

      {store.sessions.length === 0 ? (
        <div style={{ color: "var(--text-muted)", fontSize: 12, padding: "8px 10px" }}>
          暂无历史会话
        </div>
      ) : (
        store.sessions.map((s) => {
          const isEditing = editingId === s.id;
          const displayTitle = s.name || s.id;
          return (
            <div
              key={s.id}
              className={`list-item ${s.is_active ? "active" : ""}`}
              onClick={() => {
                if (!isEditing && !s.is_active) {
                  void store.resumeSession(s.id);
                }
              }}
            >
              <div className="list-item-main">
                {isEditing ? (
                  <input
                    type="text"
                    value={draftName}
                    placeholder={s.id}
                    maxLength={120}
                    autoFocus
                    onFocus={(e) => e.currentTarget.select()}
                    onClick={(e) => e.stopPropagation()}
                    onChange={(e) => setDraftName(e.target.value)}
                    onBlur={() => commitEdit(s.id, s.name)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter") {
                        e.preventDefault();
                        commitEdit(s.id, s.name);
                      } else if (e.key === "Escape") {
                        e.preventDefault();
                        setEditingId(null);
                      }
                    }}
                    style={{
                      width: "100%",
                      padding: "2px 6px",
                      fontSize: 12.5,
                      borderRadius: 6,
                      border: "1px solid var(--border-strong)",
                      background: "var(--bg-surface)",
                      color: "var(--text-primary)",
                      outline: "none",
                    }}
                  />
                ) : (
                  <div
                    className="list-item-title"
                    title={s.name ? `${s.name} (${s.id})` : s.id}
                    onDoubleClick={(e) => {
                      if (!s.is_running) {
                        e.stopPropagation();
                        beginEdit(s.id, s.name);
                      }
                    }}
                  >
                    {displayTitle}
                  </div>
                )}
                <div className="list-item-sub">
                  <span>{s.entries} 条记录</span>
                  {s.is_running && <span className="badge running">运行中</span>}
                </div>
              </div>
              {!isEditing && (
                <div className="list-item-actions">
                  <button
                    type="button"
                    className="icon-btn"
                    style={{ width: 24, height: 24 }}
                    title={s.is_running ? "运行中的会话不可重命名" : "重命名会话"}
                    aria-label="重命名会话"
                    disabled={Boolean(s.is_running)}
                    onClick={(e) => {
                      e.stopPropagation();
                      beginEdit(s.id, s.name);
                    }}
                  >
                    <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
                      <path d="M17 3a2.85 2.85 0 1 1 4 4L7.5 20.5 2 22l1.5-5.5Z" />
                    </svg>
                  </button>
                  <button
                    type="button"
                    className="icon-btn"
                    style={{ width: 24, height: 24 }}
                    title={s.is_running ? "运行中的会话不可删除" : "删除会话"}
                    aria-label="删除会话"
                    disabled={Boolean(s.is_running)}
                    onClick={(e) => {
                      e.stopPropagation();
                      void store.deleteSession(s.id);
                    }}
                  >
                    <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
                      <path d="M3 6h18M8 6V4h8v2M19 6l-1 14H6L5 6" />
                    </svg>
                  </button>
                </div>
              )}
            </div>
          );
        })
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
  const [tokenInput, setTokenInput] = useState<string>(() => getAuthToken());

  const saveToken = () => {
    setAuthToken(tokenInput);
    void store.refreshAll();
  };

  const clearToken = () => {
    setTokenInput("");
    setAuthToken(null);
    void store.refreshAll();
  };

  const tokenSection = (
    <div className="setting-row">
      <span className="setting-label">API 鉴权 Token（可选）</span>
      <div style={{ display: "flex", gap: 6, marginTop: 4 }}>
        <input
          type="password"
          className="select-sm"
          placeholder="匹配 --auth-token"
          value={tokenInput}
          onChange={(e) => setTokenInput(e.target.value)}
          style={{ flex: 1, minWidth: 0 }}
        />
        <button type="button" className="btn btn-primary" onClick={saveToken} style={{ padding: "2px 8px", fontSize: 11 }}>
          保存
        </button>
        {tokenInput && (
          <button type="button" className="btn btn-ghost" onClick={clearToken} style={{ padding: "2px 6px", fontSize: 11 }}>
            清除
          </button>
        )}
      </div>
    </div>
  );

  if (!health) {
    return (
      <div>
        <div style={{ color: "var(--text-muted)", fontSize: 12, marginBottom: 8 }}>
          未连接后端服务（如服务端开启了 --auth-token，请先配置下方 Token）
        </div>
        {tokenSection}
      </div>
    );
  }

  return (
    <div>
      {tokenSection}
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
