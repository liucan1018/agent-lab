import {
  ChevronDown,
  ChevronRight,
  Copy,
  FileCode2,
  Folder,
  FolderOpen,
  PlusCircle,
  RefreshCw,
  Search,
  ShieldAlert,
  X,
} from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import type { AgentStore } from "../store/useAgentStore";
import type { ContextFileRef, FilePreviewResponse, WorkspaceFileEntry } from "../types/protocol";

interface FileBrowserPanelProps {
  store: AgentStore;
  onAddRef: (ref: ContextFileRef) => void;
  onClose?: () => void;
}

export function FileBrowserPanel({ store, onAddRef, onClose }: FileBrowserPanelProps) {
  const { api, pushNotice } = store;
  const [query, setQuery] = useState("");
  const [expanded, setExpanded] = useState<Record<string, WorkspaceFileEntry[]>>({});
  const [openDirs, setOpenDirs] = useState<Record<string, boolean>>({ ".": true });
  const [searchResults, setSearchResults] = useState<WorkspaceFileEntry[] | null>(null);
  const [treeError, setTreeError] = useState<string | null>(null);
  const [loadingDir, setLoadingDir] = useState<string | null>(null);

  const [selectedPath, setSelectedPath] = useState<string | null>(null);
  const [preview, setPreview] = useState<FilePreviewResponse | null>(null);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [loadingPreview, setLoadingPreview] = useState(false);
  const [jumpLine, setJumpLine] = useState("");
  const [refStart, setRefStart] = useState("");
  const [refEnd, setRefEnd] = useState("");

  const loadDir = useCallback(
    async (dirPath: string) => {
      setLoadingDir(dirPath);
      setTreeError(null);
      try {
        const res = await api.getFileTree(dirPath);
        setExpanded((prev) => ({ ...prev, [dirPath]: res.entries }));
      } catch (err) {
        setTreeError(err instanceof Error ? err.message : String(err));
      } finally {
        setLoadingDir(null);
      }
    },
    [api],
  );

  useEffect(() => {
    void loadDir(".");
  }, [loadDir]);

  useEffect(() => {
    const trimmed = query.trim();
    if (!trimmed) {
      setSearchResults(null);
      return;
    }
    let active = true;
    const timer = window.setTimeout(() => {
      void api
        .getFileTree(".", trimmed)
        .then((res) => {
          if (active) {
            setSearchResults(res.entries);
            setTreeError(null);
          }
        })
        .catch((err) => {
          if (active) setTreeError(err instanceof Error ? err.message : String(err));
        });
    }, 180);
    return () => {
      active = false;
      window.clearTimeout(timer);
    };
  }, [api, query]);

  const openFile = useCallback(
    async (path: string, startLine = 1, append = false) => {
      setSelectedPath(path);
      setLoadingPreview(true);
      setPreviewError(null);
      try {
        const res = await api.previewFile(path, startLine);
        setPreview((prev) =>
          append && prev && prev.path === res.path
            ? {
                ...res,
                start_line: prev.start_line,
                lines: [...prev.lines, ...res.lines],
              }
            : res,
        );
        if (!append) {
          setRefStart(res.start_line ? String(res.start_line) : "1");
          setRefEnd(res.end_line ? String(res.end_line) : "");
        }
      } catch (err) {
        setPreviewError(err instanceof Error ? err.message : String(err));
        if (!append) setPreview(null);
      } finally {
        setLoadingPreview(false);
      }
    },
    [api],
  );

  function toggleDir(dirPath: string) {
    const nextOpen = !openDirs[dirPath];
    setOpenDirs((prev) => ({ ...prev, [dirPath]: nextOpen }));
    if (nextOpen && !expanded[dirPath]) {
      void loadDir(dirPath);
    }
  }

  function copyText(text: string, label: string) {
    void navigator.clipboard
      ?.writeText(text)
      .then(() => pushNotice("info", `已复制${label}`))
      .catch(() => pushNotice("warn", "无法访问剪贴板"));
  }

  function attachToContext() {
    if (!preview || preview.is_binary) return;
    if (preview.sensitive) {
      pushNotice("warn", `文件 ${preview.path} 为敏感文件，不会自动加入上下文`);
      return;
    }
    const start = Math.max(1, Number(refStart) || preview.start_line || 1);
    const end = Math.max(start, Number(refEnd) || preview.end_line || start);
    onAddRef({
      path: preview.path,
      start_line: start,
      end_line: end,
      sha256: preview.sha256,
      size: preview.size,
    });
    pushNotice("info", `已将 ${preview.path}:${start}-${end} 加入上下文`);
  }

  function renderEntries(dirPath: string, depth: number) {
    const entries = expanded[dirPath];
    if (!entries) {
      return loadingDir === dirPath ? <div className="tree-empty">读取中…</div> : null;
    }
    if (entries.length === 0) {
      return (
        <div className="tree-empty" style={{ paddingLeft: 12 + depth * 14 }}>
          空目录
        </div>
      );
    }
    return entries.map((entry) => {
      const isOpen = !!openDirs[entry.path];
      return (
        <div key={entry.path}>
          <div
            className={"tree-row" + (selectedPath === entry.path ? " active" : "")}
            style={{ paddingLeft: 8 + depth * 14 }}
          >
            <button
              type="button"
              className="tree-main"
              onClick={() => (entry.kind === "dir" ? toggleDir(entry.path) : void openFile(entry.path))}
              title={entry.path}
            >
              {entry.kind === "dir" ? (
                <>
                  {isOpen ? <ChevronDown /> : <ChevronRight />}
                  {isOpen ? <FolderOpen /> : <Folder />}
                </>
              ) : (
                <>
                  <span className="tree-spacer" />
                  <FileCode2 />
                </>
              )}
              <span className="tree-name">{entry.name}</span>
              {entry.sensitive && <ShieldAlert className="warn-icon" aria-label="敏感文件" />}
            </button>
            <button
              type="button"
              className="icon-btn tree-copy"
              title="复制相对路径"
              aria-label={`复制 ${entry.path}`}
              onClick={() => copyText(entry.path, "相对路径")}
            >
              <Copy />
            </button>
          </div>
          {entry.kind === "dir" && isOpen && renderEntries(entry.path, depth + 1)}
        </div>
      );
    });
  }

  return (
    <aside className="right-panel" aria-label="工作区文件浏览器">
      <header className="right-panel-header">
        <strong>工作区文件</strong>
        <div className="right-panel-actions">
          <button
            type="button"
            className="icon-btn"
            title="刷新目录"
            aria-label="刷新目录"
            onClick={() => {
              setExpanded({});
              void loadDir(".");
              if (selectedPath) void openFile(selectedPath);
            }}
          >
            <RefreshCw />
          </button>
          {onClose && (
            <button type="button" className="icon-btn" title="关闭面板" aria-label="关闭文件面板" onClick={onClose}>
              <X />
            </button>
          )}
        </div>
      </header>

      <div className="right-panel-search">
        <Search />
        <input
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="按名称搜索文件…"
          aria-label="搜索工作区文件"
        />
        {query && (
          <button type="button" className="icon-btn" aria-label="清除搜索" onClick={() => setQuery("")}>
            <X />
          </button>
        )}
      </div>

      {treeError && (
        <div className="panel-alert danger" role="alert">
          读取目录失败：{treeError}
        </div>
      )}

      <div className="file-tree-body">
        {searchResults !== null ? (
          searchResults.length ? (
            searchResults.map((entry) => (
              <div key={entry.path} className={"tree-row" + (selectedPath === entry.path ? " active" : "")}>
                <button
                  type="button"
                  className="tree-main"
                  onClick={() => void openFile(entry.path)}
                  title={entry.path}
                >
                  <FileCode2 />
                  <span className="tree-name">{entry.path}</span>
                  {entry.sensitive && <ShieldAlert className="warn-icon" />}
                </button>
                <button
                  type="button"
                  className="icon-btn tree-copy"
                  title="复制相对路径"
                  onClick={() => copyText(entry.path, "相对路径")}
                >
                  <Copy />
                </button>
              </div>
            ))
          ) : (
            <div className="tree-empty">没有匹配的文件</div>
          )
        ) : (
          renderEntries(".", 0)
        )}
      </div>

      {selectedPath && (
        <section className="file-preview" aria-label="文件只读预览">
          <header className="preview-header">
            <code title={selectedPath}>{selectedPath}</code>
            <span className="preview-note">只读预览，不会发送给模型</span>
          </header>

          {loadingPreview && <div className="tree-empty">加载预览中…</div>}
          {previewError && (
            <div className="panel-alert danger" role="alert">
              {previewError}
            </div>
          )}

          {preview && !loadingPreview && (
            <>
              <div className="preview-toolbar">
                <span>
                  {preview.is_binary
                    ? `二进制文件 · ${preview.size} 字节`
                    : `${preview.total_lines} 行 · ${preview.size} 字节`}
                </span>
                {!preview.is_binary && (
                  <form
                    className="jump-form"
                    onSubmit={(e) => {
                      e.preventDefault();
                      const line = Number(jumpLine);
                      if (Number.isInteger(line) && line >= 1) {
                        void openFile(preview.path, line, false);
                      }
                    }}
                  >
                    <input
                      type="number"
                      min={1}
                      max={Math.max(1, preview.total_lines)}
                      value={jumpLine}
                      onChange={(e) => setJumpLine(e.target.value)}
                      placeholder="跳至行"
                      aria-label="跳转到行号"
                    />
                  </form>
                )}
                {!preview.is_binary && !preview.sensitive && (
                  <div className="ref-controls">
                    <input
                      type="number"
                      min={1}
                      value={refStart}
                      onChange={(e) => setRefStart(e.target.value)}
                      aria-label="起始行"
                      title="引用起始行"
                    />
                    <span>-</span>
                    <input
                      type="number"
                      min={1}
                      value={refEnd}
                      onChange={(e) => setRefEnd(e.target.value)}
                      aria-label="结束行"
                      title="引用结束行"
                    />
                    <button type="button" className="btn btn-primary btn-xs" onClick={attachToContext}>
                      <PlusCircle />
                      加入上下文
                    </button>
                  </div>
                )}
              </div>

              {preview.reason && <div className="panel-alert">{preview.reason}</div>}
              {preview.sensitive && (
                <div className="panel-alert warn">敏感文件标记：不会自动附加到模型上下文。</div>
              )}

              {!preview.is_binary && (
                <div className="code-viewer" role="region" aria-label="代码内容">
                  {preview.lines.map((row) => (
                    <div key={row.line} className="code-line">
                      <span className="line-no">{row.line}</span>
                      <span className="line-text">{row.text || " "}</span>
                    </div>
                  ))}
                  {preview.truncated && preview.end_line < preview.total_lines && (
                    <button
                      type="button"
                      className="btn load-more"
                      onClick={() => void openFile(preview.path, preview.end_line + 1, true)}
                    >
                      继续加载（从第 {preview.end_line + 1} 行）
                    </button>
                  )}
                </div>
              )}
            </>
          )}
        </section>
      )}
    </aside>
  );
}
