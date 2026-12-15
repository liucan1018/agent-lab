import { ChangesPanel } from "./components/ChangesPanel";
import { ExportDialog } from "./components/ExportDialog";
import { FileBrowserPanel } from "./components/FileBrowserPanel";
import { Models } from "./components/Models";
import { Projects } from "./components/Projects";
import { TaskPanel } from "./components/TaskPanel";
import type { ContextFileRef } from "./types/protocol";
import type { Draft, Snapshot } from "./types/workbench";
import { X } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { ChatTimeline } from "./components/ChatTimeline";
import { Composer } from "./components/Composer";
import { Dialog } from "./components/Dialog";
import { PixelLandscape } from "./components/PixelLandscape";
import { Prompts } from "./components/Prompts";
import { Sidebar } from "./components/Sidebar";
import { TopBar } from "./components/TopBar";
import {
  DRAFTS_STORAGE_KEY,
  getPersistDraftsEnabled,
  getRegisteredPanels,
  SessionsPanel,
} from "./registry/panelRegistry";
import { useAgentStore } from "./store/useAgentStore";

const narrow = window.matchMedia("(max-width: 760px)");
const shortcuts = [
  ["搜索会话", navigator.platform.includes("Mac") ? "⌘ K" : "Ctrl K"],
  ["新对话", "Alt N"],
  ["在空输入框打开提示词库", "/"],
  ["发送消息", "Enter"],
  ["换行", "Shift Enter"],
  ["关闭面板", "Esc"],
];

function loadSavedDrafts(): Map<string, Draft> {
  const map = new Map<string, Draft>();
  if (!getPersistDraftsEnabled()) return map;
  try {
    const raw = window.localStorage.getItem(DRAFTS_STORAGE_KEY);
    if (!raw) return map;
    const parsed = JSON.parse(raw) as Record<string, { text?: string; refs?: ContextFileRef[] }>;
    for (const [k, v] of Object.entries(parsed)) {
      if (v && (typeof v.text === "string" || Array.isArray(v.refs))) {
        map.set(k, { text: v.text ?? "", refs: Array.isArray(v.refs) ? v.refs : undefined });
      }
    }
  } catch {
    // 草稿损坏时仍允许打开工作台。
  }
  return map;
}

function persistDraftMap(map: Map<string, Draft>) {
  if (!getPersistDraftsEnabled()) return;
  try {
    const out: Record<string, { text: string; refs?: ContextFileRef[] }> = {};
    for (const [key, val] of map.entries()) {
      if (val.text || val.refs?.length) {
        // 只保存文本和引用信息，附件正文不得写入浏览器存储。
        out[key] = { text: val.text, ...(val.refs?.length ? { refs: val.refs } : {}) };
      }
    }
    window.localStorage.setItem(DRAFTS_STORAGE_KEY, JSON.stringify(out));
  } catch {
    // 浏览器禁止存储或空间不足时，草稿仍保留在内存中。
  }
}

export default function App() {
  const [view, setView] = useState<{ initial?: Snapshot; key: number }>({ key: 0 });
  const drafts = useRef<Map<string, Draft>>(loadSavedDrafts());
  useEffect(() => {
    function warn(event: BeforeUnloadEvent) {
      if ([...drafts.current.values()].some((draft) => draft.attachment)) {
        event.preventDefault();
        event.returnValue = true;
      }
    }
    function onDraftPref(event: Event) {
      const enabled = Boolean((event as CustomEvent<boolean>).detail);
      if (enabled) persistDraftMap(drafts.current);
    }
    window.addEventListener("beforeunload", warn);
    window.addEventListener("agent-lab-draft-pref", onDraftPref);
    return () => {
      window.removeEventListener("beforeunload", warn);
      window.removeEventListener("agent-lab-draft-pref", onDraftPref);
    };
  }, []);
  return (
    <Workspace
      key={view.key}
      initial={view.initial}
      drafts={drafts.current}
      onOpen={(initial) => setView((prev) => ({ key: prev.key + 1, initial }))}
    />
  );
}

function Workspace({
  initial,
  drafts,
  onOpen,
}: {
  initial?: Snapshot;
  drafts: Map<string, Draft>;
  onOpen: (view: Snapshot) => void;
}) {
  const store = useAgentStore(initial);
  const [mobile, setMobile] = useState(narrow.matches);
  const [expanded, setExpanded] = useState(true);
  const [drawer, setDrawer] = useState(false);
  const [rightPanel, setRightPanel] = useState<"" | "files" | "changes" | "tasks">("");
  const [panel, setPanel] = useState("");
  const [theme, setTheme] = useState<"light" | "dark">(() => {
    const saved = localStorage.getItem("agent-lab-theme");
    if (saved === "light" || saved === "dark") return saved;
    return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  });
  const [, redraw] = useState(0);
  const scopedProjectId = store.health?.project_id ?? initial?.health.project_id ?? "";
  const draftKey = scopedProjectId + "/" + (store.health?.session_id ?? "new");
  const draft = drafts.get(draftKey) ?? { text: "" };
  function updateDraft(value: Draft) {
    if (value.text || value.attachment || value.refs?.length) drafts.set(draftKey, value);
    else drafts.delete(draftKey);
    if (scopedProjectId) persistDraftMap(drafts);
    redraw((i) => i + 1);
  }
  function addContextRef(ref: ContextFileRef) {
    const existing = draft.refs ?? [];
    const next = [...existing.filter((r) => r.path !== ref.path), ref];
    updateDraft({ ...draft, refs: next });
  }
  function toggleRightPanel(target: "files" | "changes" | "tasks") {
    if (mobile) setDrawer(false);
    setRightPanel((prev) => (prev === target ? "" : target));
  }
  function setDraft(text: string) {
    updateDraft({ ...draft, text });
  }
  const input = useRef<HTMLTextAreaElement>(null);
  const empty = !store.messages.length && !store.pendingApprovals.length && !store.isStreaming;
  const registered = getRegisteredPanels().find((p) => p.id === panel);
  const Panel = registered?.render;
  const title =
    registered?.label ??
    (
      {
        models: "模型配置",
        projects: "项目管理",
        confirm: "确认工作区",
        search: "搜索会话",
        prompts: "提示词库",
        keys: "键盘快捷键",
        export: "导出会话 Markdown",
      } as Record<string, string>
    )[panel];

  useEffect(() => {
    const resize = () => {
      setMobile(narrow.matches);
      setDrawer(false);
    };
    narrow.addEventListener("change", resize);
    return () => narrow.removeEventListener("change", resize);
  }, []);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem("agent-lab-theme", theme);
  }, [theme]);

  function navigate(id: string) {
    setDrawer(false);
    setPanel(id);
  }

  function newChat() {
    setDrawer(false);
    setPanel("");
    void store.createSession();
  }

  useEffect(() => {
    function handleKey(event: KeyboardEvent) {
      if (event.isComposing || event.repeat || panel) return;
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        navigate("search");
      }
      if (event.altKey && event.code === "KeyN" && !store.isLoading) {
        event.preventDefault();
        newChat();
      }
    }
    window.addEventListener("keydown", handleKey);
    return () => window.removeEventListener("keydown", handleKey);
  });

  function fill(text: string) {
    navigate("");
    setDraft(draft.text.trim() ? draft.text + "\n" + text : text);
    requestAnimationFrame(() => {
      input.current?.focus();
      input.current?.setSelectionRange(input.current.value.length, input.current.value.length);
    });
  }

  const sidebar = (
    <Sidebar
      store={store}
      onNew={newChat}
      onSelect={() => navigate("")}
      onClose={() => (mobile ? setDrawer(false) : setExpanded(false))}
      onNavigate={navigate}
    />
  );

  const rightPanelTitle =
    rightPanel === "files" ? "工作区文件" : rightPanel === "changes" ? "任务变更" : "任务与用量";

  return (
    <div className="app-shell">
      {!mobile && expanded && sidebar}
      {mobile && drawer && (
        <Dialog title="工作台导航" drawer onClose={() => setDrawer(false)}>
          {sidebar}
        </Dialog>
      )}
      <main className="main-pane">
        <TopBar
          store={store}
          sidebarOpen={mobile ? drawer : expanded}
          rightPanel={rightPanel}
          onToggleRightPanel={toggleRightPanel}
          onNavigate={navigate}
          onOpen={() => {
            if (mobile) {
              setRightPanel("");
              setDrawer(true);
            } else {
              setExpanded(true);
            }
          }}
          theme={theme}
          onToggleTheme={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
        />
        <div className="notice-stack" aria-live="polite">
          {store.connectionError && (
            <div className="notice-bar error">
              <span>服务连接失败 · {store.connectionError}</span>
              <button onClick={() => navigate("settings")}>设置</button>
              <button onClick={() => void store.refreshAll()}>重试</button>
            </div>
          )}
          {store.notices.map((n) => (
            <div key={n.id} className={"notice-bar " + n.level}>
              <span>{n.text}</span>
              <button className="icon-btn" aria-label="关闭提示" onClick={() => store.dismissNotice(n.id)}>
                <X />
              </button>
            </div>
          ))}
        </div>
        <section className={empty ? "stage welcome" : "stage conversation"}>
          {empty ? (
            <div className="intro">
              <PixelLandscape />
              {store.health && !store.health.model_configured ? (
                <div className="first-run">
                  <h1>开始使用 Agent Lab</h1>
                  <p>服务已连接，尚未配置模型。连接后即可开始对话。</p>
                  <button className="btn btn-primary" onClick={() => navigate("models")}>
                    配置模型
                  </button>
                  <button className="btn btn-ghost" onClick={() => navigate("projects")}>
                    浏览本地项目
                  </button>
                </div>
              ) : (
                <h1>今天想构建什么？</h1>
              )}
            </div>
          ) : (
            <ChatTimeline
              key={store.viewVersion}
              store={store}
              onOpenChanges={() => setRightPanel("changes")}
              onOpenTasks={() => setRightPanel("tasks")}
            />
          )}
          <div className="composer-area">
            <Composer
              key={store.viewVersion}
              store={store}
              input={input}
              draft={draft}
              onDraft={updateDraft}
              onChange={(v) => (v === "/" && !draft.text ? navigate("prompts") : setDraft(v))}
              onSettings={() => navigate("models")}
            />
            {empty && <Prompts onPick={fill} />}
          </div>
        </section>
        <footer className="hints">
          <kbd>Enter</kbd> 发送 <span>·</span> <kbd>Shift + Enter</kbd> 换行
        </footer>
      </main>
      {!mobile && rightPanel === "files" && (
        <FileBrowserPanel store={store} onAddRef={addContextRef} onClose={() => setRightPanel("")} />
      )}
      {!mobile && rightPanel === "changes" && (
        <ChangesPanel store={store} onClose={() => setRightPanel("")} />
      )}
      {!mobile && rightPanel === "tasks" && (
        <TaskPanel store={store} onClose={() => setRightPanel("")} />
      )}
      {mobile && rightPanel && (
        <Dialog title={rightPanelTitle} drawer onClose={() => setRightPanel("")}>
          {rightPanel === "files" ? (
            <FileBrowserPanel store={store} onAddRef={addContextRef} />
          ) : rightPanel === "changes" ? (
            <ChangesPanel store={store} />
          ) : (
            <TaskPanel store={store} />
          )}
        </Dialog>
      )}
      {panel && (
        <Dialog key={panel} title={title} onClose={() => navigate("")}>
          {panel === "models" && <Models onChange={store.setProfile} onNext={() => navigate("confirm")} />}
          {(panel === "projects" || panel === "confirm") && (
            <Projects
              current={store.health?.project_id}
              workspace={store.health?.workspace}
              guided={panel === "confirm"}
              onBack={() => navigate("models")}
              onOpen={onOpen}
            />
          )}
          {panel === "settings" && store.health && (
            <div className="setup-actions">
              <button className="btn" onClick={() => navigate("projects")}>
                项目管理
              </button>
              <button className="btn" onClick={() => navigate("models")}>
                模型配置
              </button>
            </div>
          )}
          {panel === "export" && store.health?.session_id && (
            <ExportDialog store={store} sessionId={store.health.session_id} onClose={() => navigate("")} />
          )}
          {Panel && <Panel store={store} />}
          {panel === "search" && <SessionsPanel store={store} search onSelect={() => navigate("")} />}
          {panel === "prompts" && <Prompts all onPick={fill} />}
          {panel === "keys" &&
            shortcuts.map(([label, key]) => (
              <div key={key} className="setting">
                {label}
                <kbd>{key}</kbd>
              </div>
            ))}
        </Dialog>
      )}
    </div>
  );
}
