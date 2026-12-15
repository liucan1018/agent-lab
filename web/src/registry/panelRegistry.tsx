import { useEffect, useState, type FC } from "react";
import {
  Archive,
  ArchiveRestore,
  ChevronRight,
  FileCode2,
  MessageSquare,
  Pencil,
  Pin,
  PinOff,
  Search,
  Trash2,
} from "lucide-react";
import { getAuthToken, setAuthToken } from "../api/client";
import type { AgentStore } from "../store/useAgentStore";
import type { ApprovalPolicy, SessionSearchHit, SessionSummary } from "../types/protocol";

export const PERSIST_DRAFTS_KEY = "agent_lab_persist_drafts";
export const DRAFTS_STORAGE_KEY = "agent_lab_saved_drafts_v1";

export function getPersistDraftsEnabled(): boolean {
  try {
    return window.localStorage.getItem(PERSIST_DRAFTS_KEY) === "1";
  } catch {
    return false;
  }
}

export function setPersistDraftsEnabled(enabled: boolean): void {
  try {
    if (enabled) {
      window.localStorage.setItem(PERSIST_DRAFTS_KEY, "1");
    } else {
      window.localStorage.removeItem(PERSIST_DRAFTS_KEY);
      window.localStorage.removeItem(DRAFTS_STORAGE_KEY);
    }
    window.dispatchEvent(new CustomEvent("agent-lab-draft-pref", { detail: enabled }));
  } catch {
    // 禁用本地存储时无法保存草稿偏好。
  }
}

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

function parseSessionDate(raw: string): Date | null {
  const seconds = Number(raw);
  const date = new Date(Number.isFinite(seconds) ? seconds * 1000 : raw);
  return Number.isNaN(date.valueOf()) ? null : date;
}

/** 会话索引可能来自旧版 ISO 时间，也可能是 JSONL 首行的 Unix 秒。 */
function sessionDate(raw: string) {
  const date = parseSessionDate(raw);
  return date
    ? date.toLocaleString("zh-CN", {
        month: "2-digit",
        day: "2-digit",
        hour: "2-digit",
        minute: "2-digit",
        hour12: false,
      })
    : "";
}

type SessionGroupKey = "置顶" | "今天" | "昨天" | "近七天" | "更早";

function sessionGroupKey(s: SessionSummary): SessionGroupKey {
  if (s.pinned) return "置顶";
  const d = parseSessionDate(s.updated_at || s.created_at);
  if (!d) return "更早";
  const now = new Date();
  const startToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
  const startYesterday = startToday - 86400 * 1000;
  const startWeek = startToday - 6 * 86400 * 1000;
  const ts = d.getTime();
  if (ts >= startToday) return "今天";
  if (ts >= startYesterday) return "昨天";
  if (ts >= startWeek) return "近七天";
  return "更早";
}

function groupSessions(items: SessionSummary[]): { label: SessionGroupKey; items: SessionSummary[] }[] {
  const order: SessionGroupKey[] = ["置顶", "今天", "昨天", "近七天", "更早"];
  const buckets = new Map<SessionGroupKey, SessionSummary[]>();
  for (const key of order) buckets.set(key, []);
  for (const s of items) {
    buckets.get(sessionGroupKey(s))?.push(s);
  }
  return order.map((label) => ({ label, items: buckets.get(label) ?? [] })).filter((g) => g.items.length > 0);
}

export function SessionsPanel({ store, onSelect, search = false }: SidebarPanelProps & { search?: boolean }) {
  const [editing, setEditing] = useState<string | null>(null);
  const [query, setQuery] = useState("");
  const [showArchived, setShowArchived] = useState(false);
  const [searchScope, setSearchScope] = useState<"active" | "archived" | "all">("active");
  const [searchHits, setSearchHits] = useState<SessionSearchHit[] | null>(null);
  const [searching, setSearching] = useState(false);

  useEffect(() => {
    if (!search) return;
    const q = query.trim();
    if (!q) {
      setSearchHits(null);
      setSearching(false);
      return;
    }
    let active = true;
    setSearching(true);
    const timer = window.setTimeout(() => {
      void store.api
        .searchSessions(q, searchScope)
        .then((res) => {
          if (active) setSearchHits(res.hits);
        })
        .catch(() => {
          if (active) setSearchHits([]);
        })
        .finally(() => {
          if (active) setSearching(false);
        });
    }, 180);
    return () => {
      active = false;
      window.clearTimeout(timer);
    };
  }, [search, query, searchScope, store.api]);

  const archivedCount = store.sessions.filter((s) => s.archived).length;
  const visibleSessions = store.sessions.filter((s) => {
    if (search) {
      if (searchScope === "active" && s.archived) return false;
      if (searchScope === "archived" && !s.archived) return false;
      return true;
    }
    return showArchived ? Boolean(s.archived) : !s.archived;
  });

  const groups = groupSessions(visibleSessions);

  function renderSessionRow(s: SessionSummary) {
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
                    {s.archived ? " · 已归档" : ""}
                  </small>
                )}
              </span>
              {busy && <i className="busy" aria-label="运行中" />}
            </button>
            {!busy && store.health?.session_writable && (
              <div className="session-actions">
                <button
                  className="icon-btn"
                  title={s.pinned ? "取消置顶" : "置顶会话"}
                  aria-label={s.pinned ? "取消置顶" : "置顶会话"}
                  onClick={() => void store.updateSessionMeta(s.id, { pinned: !s.pinned })}
                >
                  {s.pinned ? <PinOff /> : <Pin />}
                </button>
                <button
                  className="icon-btn"
                  title={s.archived ? "取消归档" : "归档会话"}
                  aria-label={s.archived ? "取消归档" : "归档会话"}
                  onClick={() => void store.updateSessionMeta(s.id, { archived: !s.archived })}
                >
                  {s.archived ? <ArchiveRestore /> : <Archive />}
                </button>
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
                    if (
                      window.confirm(
                        "确定删除「" +
                          label +
                          "」及全部会话记录？此操作不会撤销已修改的工作区文件，关联检查点将继续保留 7 天。",
                      )
                    )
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
  }

  return (
    <>
      {search && (
        <div className="v04-search-head">
          <label className="search-field">
            <Search />
            <input
              data-initial-focus
              placeholder="全文搜索当前项目会话内容或标题…"
              aria-label="搜索会话"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
          </label>
          <div className="v04-seg" role="tablist" aria-label="搜索范围">
            {(
              [
                ["active", "活跃"],
                ["archived", `已归档 (${archivedCount})`],
                ["all", "全部"],
              ] as const
            ).map(([scopeId, text]) => (
              <button
                key={scopeId}
                type="button"
                role="tab"
                aria-selected={searchScope === scopeId}
                className={"mode-pill" + (searchScope === scopeId ? " active" : "")}
                onClick={() => setSearchScope(scopeId)}
              >
                {text}
              </button>
            ))}
          </div>
        </div>
      )}

      {!search && archivedCount > 0 && (
        <div className="v04-archive-toggle">
          <button
            type="button"
            className={"mode-pill" + (!showArchived ? " active" : "")}
            onClick={() => setShowArchived(false)}
          >
            活跃
          </button>
          <button
            type="button"
            className={"mode-pill" + (showArchived ? " active" : "")}
            onClick={() => setShowArchived(true)}
          >
            已归档 ({archivedCount})
          </button>
        </div>
      )}

      {search && query.trim() ? (
        <div className="v04-search-hits">
          {searching && <div className="empty-history">正在全文检索…</div>}
          {!searching && searchHits && searchHits.length === 0 && (
            <div className="empty-history">没有匹配的消息或会话</div>
          )}
          {!searching &&
            searchHits?.map((hit, idx) => (
              <button
                key={`${hit.session_id}-${hit.entry_id ?? "title"}-${idx}`}
                type="button"
                className="v04-hit-row"
                onClick={() => {
                  void store.jumpToSessionMessage(hit.session_id, hit.entry_id);
                  onSelect?.();
                }}
              >
                <div className="v04-hit-head">
                  <strong>{hit.session_name || hit.session_id}</strong>
                  <small>
                    {hit.role === "user" ? "用户" : hit.role === "assistant" ? "助手" : "标题"}
                    {hit.archived ? " · 已归档" : ""}
                  </small>
                </div>
                <p>{hit.snippet}</p>
              </button>
            ))}
        </div>
      ) : (
        <>
          {!visibleSessions.length && (
            <div className="empty-history">
              {store.isLoading ? "加载中…" : showArchived ? "暂无已归档会话" : "暂无历史会话"}
            </div>
          )}
          {groups.map((group) => (
            <div key={group.label} className="v04-session-group">
              <div className="v04-group-label">{group.label}</div>
              {group.items.map(renderSessionRow)}
            </div>
          ))}
        </>
      )}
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
  const [persistDrafts, setPersistDrafts] = useState(getPersistDraftsEnabled);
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
          <label className="setting">
            跨重启记忆草稿
            <input
              type="checkbox"
              checked={persistDrafts}
              onChange={(e) => {
                const next = e.target.checked;
                setPersistDrafts(next);
                setPersistDraftsEnabled(next);
              }}
            />
          </label>
          <p>默认仅保留到页面关闭。开启后按项目与会话隔离保存文本与文件引用，附件正文绝不自动持久化。</p>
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
