import { useState, type FC } from "react";
import { ChevronRight, FileCode2, MessageSquare, Pencil, Search, Trash2 } from "lucide-react";
import { getAuthToken, setAuthToken } from "../api/client";
import type { AgentStore } from "../store/useAgentStore";
import type { ApprovalPolicy } from "../types/protocol";

export interface SidebarPanelProps {
  store: AgentStore;
  onSelect?: () => void;
}

export interface SidebarPanelDefinition {
  id: string;
  label: string;
  order?: number;
  render: FC<SidebarPanelProps>;
}

const panels = new Map<string, SidebarPanelDefinition>();

export function registerPanel(panel: SidebarPanelDefinition) {
  panels.set(panel.id, panel);
}

export function getRegisteredPanels() {
  return Array.from(panels.values()).sort((a, b) => (a.order ?? 100) - (b.order ?? 100));
}

/** 会话索引可能来自旧版 ISO 时间，也可能是 JSONL 首行的 Unix 秒。 */
function sessionDate(raw: string) {
  const seconds = Number(raw);
  const date = new Date(Number.isFinite(seconds) ? seconds * 1000 : raw);
  return Number.isNaN(date.valueOf())
    ? ""
    : date.toLocaleString("zh-CN", {
        month: "2-digit",
        day: "2-digit",
        hour: "2-digit",
        minute: "2-digit",
        hour12: false,
      });
}

export function SessionsPanel({ store, onSelect, search = false }: SidebarPanelProps & { search?: boolean }) {
  const [editing, setEditing] = useState<string | null>(null);
  const [query, setQuery] = useState("");
  const sessions = store.sessions.filter((s) =>
    (s.id + " " + (s.name || "")).toLowerCase().includes(query.trim().toLowerCase()),
  );

  return (
    <>
      {search && (
        <label className="search-field">
          <Search />
          <input
            data-initial-focus
            placeholder="输入会话名称或 ID"
            aria-label="搜索会话"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
        </label>
      )}
      {!sessions.length && (
        <div className="empty-history">
          {store.isLoading ? "加载中…" : query ? "没有匹配的会话" : "暂无历史会话"}
        </div>
      )}
      {sessions.map((s) => {
        const date = sessionDate(s.created_at);
        const label = s.name || "会话 " + (date || s.id.slice(-8));
        const busy = s.is_running || (s.is_active && store.isStreaming);
        return (
          <div key={s.id} className={"session-row" + (s.is_active ? " selected" : "")}>
            {editing === s.id ? (
              <input
                className="field"
                aria-label="会话名称"
                autoFocus
                defaultValue={s.name || ""}
                maxLength={120}
                placeholder={label}
                onFocus={(e) => e.target.select()}
                onKeyDown={(e) => {
                  if (e.nativeEvent.isComposing) return;
                  if (e.key === "Enter") e.currentTarget.blur();
                  if (e.key === "Escape") {
                    e.preventDefault();
                    e.currentTarget.value = s.name || "";
                    e.currentTarget.blur();
                  }
                }}
                onBlur={(e) => {
                  const name = e.currentTarget.value.trim();
                  setEditing(null);
                  if (name !== (s.name || "")) void store.renameSession(s.id, name);
                }}
              />
            ) : (
              <>
                <button
                  className="session-link"
                  title={label + " · " + s.id}
                  aria-current={s.is_active}
                  disabled={store.isLoading}
                  onClick={() => {
                    if (!s.is_active) void store.resumeSession(s.id);
                    onSelect?.();
                  }}
                >
                  <MessageSquare />
                  <span>
                    {label}
                    {search && (
                      <small>
                        {s.entries} 条记录 · {s.name && date ? date : s.id}
                      </small>
                    )}
                  </span>
                  {busy && <i className="busy" aria-label="运行中" />}
                </button>
                {!busy && store.health?.session_writable && (
                  <div className="session-actions">
                    <button
                      className="icon-btn"
                      title="重命名会话"
                      aria-label="重命名会话"
                      onClick={() => setEditing(s.id)}
                    >
                      <Pencil />
                    </button>
                    <button
                      className="icon-btn danger"
                      title="删除会话"
                      aria-label="删除会话"
                      disabled={store.isLoading}
                      onClick={() => {
                        if (window.confirm("确定删除「" + label + "」及全部会话记录？此操作无法撤销。"))
                          void store.deleteSession(s.id);
                      }}
                    >
                      <Trash2 />
                    </button>
                  </div>
                )}
              </>
            )}
          </div>
        );
      })}
    </>
  );
}

function ToolsPanel({ store }: SidebarPanelProps) {
  if (!store.tools.length) return <p>暂无可用工具</p>;
  return store.tools.map((tool) => (
    <details key={tool.name} className="tool-detail">
      <summary>
        <FileCode2 />
        <code>{tool.name}</code>
        {tool.is_parallel_safe && <span className="badge completed">可并行</span>}
        <ChevronRight />
      </summary>
      <p>{tool.description || tool.prompt_snippet}</p>
      <pre className="tool-pre">{JSON.stringify(tool.parameters, null, 2)}</pre>
    </details>
  ));
}

export const approvalLabels = { safe: "安全模式", ask: "逐次确认", auto: "自动执行" };

export function ApprovalSelect({ store }: SidebarPanelProps) {
  const h = store.health;
  if (!h) return null;
  const policies = ["auto", "safe", "ask"];
  return (
    <select
      aria-label="工具审批策略"
      value={h.approval}
      disabled={store.isStreaming || Boolean(h.running_sessions?.length)}
      onChange={(e) => void store.updateConfig({ approval: e.target.value as ApprovalPolicy })}
    >
      {Object.entries(approvalLabels).map(([value, label]) => (
        <option
          key={value}
          value={value}
          disabled={policies.indexOf(value) < policies.indexOf(h.min_approval)}
        >
          {label}
        </option>
      ))}
    </select>
  );
}

function SettingsPanel({ store }: SidebarPanelProps) {
  const h = store.health;
  const [token, setToken] = useState(getAuthToken);
  const busy = store.isStreaming || Boolean(h?.running_sessions?.length);
  const save = (value: string) => {
    setToken(value);
    setAuthToken(value);
    void store.refreshAll();
  };
  return (
    <div className="settings">
      {h && (
        <>
          <div className="setting">
            <span>工作区</span>
            <code>{h.workspace}</code>
          </div>
          <div className="setting">
            <span>当前模型</span>
            <code>{h.model_configured ? h.provider + " / " + h.model : "尚未配置模型"}</code>
          </div>
          <label className="setting">
            工具审批
            <ApprovalSelect store={store} />
          </label>
          <p>
            {
              {
                safe: "执行高风险 Shell 命令前询问。",
                ask: "写入、编辑文件或执行命令前询问。",
                auto: "所有工具调用自动执行。",
              }[h.approval]
            }
            审批范围受服务启动配置限制。
          </p>
          <label className="setting">
            启用 Shell 工具
            <input
              type="checkbox"
              checked={h.enable_shell}
              disabled={busy || !h.writable}
              onChange={(e) => void store.updateConfig({ enable_shell: e.target.checked })}
            />
          </label>
          <label className="setting">
            最大推理轮次
            <input
              type="number"
              className="field"
              min={1}
              max={200}
              key={h.max_turns}
              defaultValue={h.max_turns}
              disabled={busy}
              onKeyDown={(e) => {
                if (e.key === "Enter") e.currentTarget.blur();
              }}
              onBlur={(e) => {
                const value = e.target.valueAsNumber;
                e.target.value = String(h.max_turns);
                if (Number.isInteger(value) && value >= 1 && value <= 200 && value !== h.max_turns)
                  void store.updateConfig({ max_turns: value });
              }}
            />
          </label>
        </>
      )}
      <form
        onSubmit={(e) => {
          e.preventDefault();
          save(token);
        }}
      >
        <label htmlFor="web-token">Web 服务访问令牌</label>
        <p>仅用于匹配后端 --auth-token，会保存在此浏览器。请勿填写模型 API Key。</p>
        <div className="token-row">
          <input
            className="field"
            id="web-token"
            type="password"
            autoComplete="off"
            placeholder="未开启鉴权时留空"
            value={token}
            onChange={(e) => setToken(e.target.value)}
          />
          <button className="btn btn-primary" disabled={busy}>
            保存
          </button>
          {token && (
            <button type="button" className="btn" disabled={busy} onClick={() => save("")}>
              清除
            </button>
          )}
        </div>
      </form>
      {store.connectionError && <p className="danger">{store.connectionError}</p>}
      {store.notices.slice(-1).map((n) => (
        <p key={n.id} role="status" className={n.level === "error" ? "danger" : ""}>
          {n.text}
        </p>
      ))}
    </div>
  );
}

export function registerBuiltinPanels() {
  registerPanel({ id: "sessions", label: "会话", order: 10, render: SessionsPanel });
  registerPanel({ id: "tools", label: "工具箱", order: 20, render: ToolsPanel });
  registerPanel({ id: "settings", label: "设置", order: 30, render: SettingsPanel });
}
