import {
  AlertTriangle,
  Check,
  CheckCircle2,
  FileDiff,
  HardDrive,
  RefreshCw,
  RotateCcw,
  Terminal,
  Trash2,
  X,
  XCircle,
} from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import type { AgentStore } from "../store/useAgentStore";
import type {
  CheckpointStorageInfo,
  RevertPreflightResponse,
  TaskDiffResponse,
  TaskRecord,
} from "../types/protocol";
import { Dialog } from "./Dialog";

interface ChangesPanelProps {
  store: AgentStore;
  onClose?: () => void;
}

const FILE_STATUS_LABELS: Record<string, string> = {
  created: "新建",
  modified: "已修改",
  unchanged: "无净变化",
  kept: "已保留",
  reverted: "已撤销",
};

const VERIFY_STATUS_LABELS: Record<string, string> = {
  passed: "通过",
  failed: "失败",
  rejected: "被拒绝（未运行）",
  aborted: "已中断",
  not_run: "未运行",
};

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function ChangesPanel({ store, onClose }: ChangesPanelProps) {
  const { api, tasks, pushNotice, refreshWorkbenchData, health } = store;
  const [selectedTaskId, setSelectedTaskId] = useState<string | null>(null);
  const [selectedFile, setSelectedFile] = useState<string | null>(null);
  const [diff, setDiff] = useState<TaskDiffResponse | null>(null);
  const [loadingDiff, setLoadingDiff] = useState(false);
  const [preflight, setPreflight] = useState<RevertPreflightResponse | null>(null);
  const [preflightPaths, setPreflightPaths] = useState<string[] | undefined>(undefined);
  const [confirmNewDelete, setConfirmNewDelete] = useState(true);
  const [working, setWorking] = useState(false);
  const [storage, setStorage] = useState<CheckpointStorageInfo | null>(null);

  const activeTask: TaskRecord | null =
    tasks.find((t) => t.task_id === selectedTaskId) ?? tasks[0] ?? null;

  const loadStorage = useCallback(async () => {
    try {
      setStorage(await api.getCheckpointStorage());
    } catch {
      // 查询失败时保留上次获取的检查点容量信息。
    }
  }, [api]);

  useEffect(() => {
    void loadStorage();
  }, [loadStorage, tasks.length]);

  useEffect(() => {
    if (!activeTask) {
      setSelectedFile(null);
      setDiff(null);
      return;
    }
    if (!selectedFile || !activeTask.files.some((f) => f.path === selectedFile)) {
      setSelectedFile(activeTask.files[0]?.path ?? null);
    }
  }, [activeTask, selectedFile]);

  const loadDiff = useCallback(
    async (taskId: string, path: string, offset = 0, append = false) => {
      setLoadingDiff(true);
      try {
        const res = await api.getTaskDiff(taskId, path, offset, 300);
        setDiff((prev) =>
          append && prev && prev.path === res.path && prev.task_id === res.task_id
            ? { ...res, offset: prev.offset, lines: [...prev.lines, ...res.lines] }
            : res,
        );
      } catch (err) {
        pushNotice("error", err instanceof Error ? err.message : String(err));
      } finally {
        setLoadingDiff(false);
      }
    },
    [api, pushNotice],
  );

  useEffect(() => {
    if (activeTask && selectedFile) {
      void loadDiff(activeTask.task_id, selectedFile, 0, false);
    } else {
      setDiff(null);
    }
  }, [activeTask?.task_id, activeTask?.updated_at, selectedFile, loadDiff]);

  async function handleKeep(paths?: string[]) {
    if (!activeTask) return;
    setWorking(true);
    try {
      await api.keepTaskChanges(activeTask.task_id, paths);
      await refreshWorkbenchData(health?.session_id);
      pushNotice("info", paths ? `已记录保留 ${paths[0]}（不会自动提交 Git）` : "已记录保留全部改动（不会自动提交 Git）");
    } catch (err) {
      pushNotice("error", err instanceof Error ? err.message : String(err));
    } finally {
      setWorking(false);
    }
  }

  async function openRevertPreflight(paths?: string[]) {
    if (!activeTask) return;
    setWorking(true);
    try {
      const res = await api.preflightRevert(activeTask.task_id, paths);
      setPreflightPaths(paths);
      setConfirmNewDelete(!res.has_new_deletes);
      setPreflight(res);
    } catch (err) {
      pushNotice("error", err instanceof Error ? err.message : String(err));
    } finally {
      setWorking(false);
    }
  }

  async function runRevert(allowPartial: boolean) {
    if (!activeTask || !preflight) return;
    setWorking(true);
    try {
      const res = await api.executeRevert(activeTask.task_id, {
        paths: preflightPaths,
        allowPartial,
        confirmDeleteNew: confirmNewDelete,
        expectedFingerprints: preflight.fingerprints,
      });
      await refreshWorkbenchData(health?.session_id);
      await loadStorage();
      if (res.blocked) {
        pushNotice("warn", res.reason || "撤销被阻断，未修改任何文件");
      } else if (res.stopped_on_error) {
        pushNotice("error", "部分文件恢复失败，已停止后续写入，请查看详细状态");
      } else {
        const revertedCount = res.results.filter((r) => r.status === "reverted").length;
        pushNotice("info", revertedCount > 0 ? `已安全撤销 ${revertedCount} 个文件` : "没有需要恢复的文件");
      }
      setPreflight(null);
    } catch (err) {
      pushNotice("error", err instanceof Error ? err.message : String(err));
    } finally {
      setWorking(false);
    }
  }

  async function handleCleanup() {
    setWorking(true);
    try {
      const res = await api.cleanupCheckpoints(true);
      setStorage(res.storage);
      await refreshWorkbenchData(health?.session_id);
      pushNotice("info", `已清理 ${res.removed.length} 个过期检查点`);
    } catch (err) {
      pushNotice("error", err instanceof Error ? err.message : String(err));
    } finally {
      setWorking(false);
    }
  }

  return (
    <aside className="right-panel" aria-label="任务变更与安全撤销">
      <header className="right-panel-header">
        <strong>
          <FileDiff />
          任务变更
        </strong>
        <div className="right-panel-actions">
          <button
            type="button"
            className="icon-btn"
            title="刷新任务变更"
            aria-label="刷新任务变更"
            onClick={() => {
              void refreshWorkbenchData(health?.session_id);
              void loadStorage();
            }}
          >
            <RefreshCw />
          </button>
          {onClose && (
            <button type="button" className="icon-btn" title="关闭面板" aria-label="关闭变更面板" onClick={onClose}>
              <X />
            </button>
          )}
        </div>
      </header>

      {!activeTask ? (
        <div className="changes-empty">
          <p>此记录没有可用检查点。</p>
          <small>在 Agent 模式下使用受管文件工具修改代码后，这里会聚合任务净差异并支持安全撤销。</small>
        </div>
      ) : (
        <div className="changes-body">
          {tasks.length > 1 && (
            <label className="task-picker">
              <span>选择任务</span>
              <select
                value={activeTask.task_id}
                onChange={(e) => setSelectedTaskId(e.target.value)}
                aria-label="选择历史任务"
              >
                {tasks.map((t) => (
                  <option key={t.task_id} value={t.task_id}>
                    {t.task_id.slice(-8)} · {t.summary.written_files} 文件 (+{t.summary.additions}/-{t.summary.deletions})
                  </option>
                ))}
              </select>
            </label>
          )}

          <div className="changes-summary">
            <div>
              <strong>
                已写入 {activeTask.summary.written_files} 个文件，新增 {activeTask.summary.additions} 行，删除{" "}
                {activeTask.summary.deletions} 行
              </strong>
              <small>
                任务 {activeTask.task_id.slice(-8)} · 状态：{activeTask.status}
                {activeTask.plan_version ? ` · 计划 v${activeTask.plan_version}` : ""}
              </small>
            </div>
            {activeTask.files.length > 0 && (
              <div className="changes-batch-actions">
                <button
                  type="button"
                  className="btn btn-xs"
                  disabled={working}
                  onClick={() => void handleKeep()}
                >
                  <Check />
                  保留全部
                </button>
                <button
                  type="button"
                  className="btn btn-xs danger"
                  disabled={working}
                  onClick={() => void openRevertPreflight()}
                >
                  <RotateCcw />
                  撤销全部
                </button>
              </div>
            )}
          </div>

          {activeTask.verifications.length > 0 && (
            <section className="verify-section" aria-label="验证命令结果">
              <h4>
                <Terminal />
                验证结果
              </h4>
              {activeTask.verifications.map((v) => (
                <details key={v.id} className={"verify-item " + v.status}>
                  <summary>
                    {v.status === "passed" ? <CheckCircle2 /> : v.status === "failed" ? <XCircle /> : <AlertTriangle />}
                    <code>{v.command || "(shell)"}</code>
                    <span className="verify-status">
                      {VERIFY_STATUS_LABELS[v.status] ?? v.status}
                      {v.duration_ms !== null && v.duration_ms !== undefined ? ` · ${v.duration_ms}ms` : ""}
                    </span>
                  </summary>
                  {v.output && <pre className="verify-output">{v.output}</pre>}
                </details>
              ))}
            </section>
          )}

          {activeTask.untracked_notes.length > 0 && (
            <div className="panel-alert warn">
              <AlertTriangle />
              <div>
                <strong>非受管变更说明：</strong>
                {activeTask.untracked_notes.map((n, idx) => (
                  <div key={idx}>{n}</div>
                ))}
              </div>
            </div>
          )}

          <section className="changes-files" aria-label="变更文件列表">
            {activeTask.files.length === 0 ? (
              <div className="tree-empty">本任务未产生受管文件写入</div>
            ) : (
              activeTask.files.map((file) => (
                <div
                  key={file.path}
                  className={"change-file-row" + (selectedFile === file.path ? " active" : "")}
                >
                  <button
                    type="button"
                    className="change-file-main"
                    onClick={() => setSelectedFile(file.path)}
                    title={file.path}
                  >
                    <span className="change-file-path">{file.path}</span>
                    <span className="change-file-meta">
                      <span className={"status-pill " + (file.has_conflict ? "conflict" : file.status)}>
                        {file.has_conflict ? "已冲突" : FILE_STATUS_LABELS[file.status] ?? file.status}
                      </span>
                      <span className="diff-add">+{file.additions}</span>
                      <span className="diff-del">-{file.deletions}</span>
                    </span>
                  </button>
                  <div className="change-file-actions">
                    {(file.status === "created" || file.status === "modified") && (
                      <button
                        type="button"
                        className="btn btn-xs"
                        disabled={working}
                        onClick={() => void handleKeep([file.path])}
                      >
                        保留
                      </button>
                    )}
                    {file.status !== "unchanged" && file.status !== "reverted" && (
                      <button
                        type="button"
                        className="btn btn-xs danger"
                        disabled={working}
                        onClick={() => void openRevertPreflight([file.path])}
                      >
                        撤销
                      </button>
                    )}
                  </div>
                </div>
              ))
            )}
          </section>

          {selectedFile && (
            <section className="diff-viewer" aria-label="统一差异视图">
              <header className="diff-header">
                <code>{selectedFile}</code>
                {diff && (
                  <span>
                    +{diff.additions} / -{diff.deletions} · 共 {diff.total_lines} 行
                  </span>
                )}
              </header>
              {loadingDiff && !diff ? (
                <div className="tree-empty">计算差异中…</div>
              ) : diff && diff.lines.length > 0 ? (
                <div className="diff-lines">
                  {diff.lines.map((line, i) => {
                    const cls = line.startsWith("+++") || line.startsWith("---")
                      ? "diff-meta"
                      : line.startsWith("@@")
                        ? "diff-hunk"
                        : line.startsWith("+")
                          ? "diff-line-add"
                          : line.startsWith("-")
                            ? "diff-line-del"
                            : "diff-line-ctx";
                    return (
                      <div key={i} className={"diff-row " + cls}>
                        {line || " "}
                      </div>
                    );
                  })}
                  {diff.has_more && (
                    <button
                      type="button"
                      className="btn load-more"
                      disabled={loadingDiff}
                      onClick={() => void loadDiff(diff.task_id, diff.path, diff.lines.length, true)}
                    >
                      加载更多差异（已显示 {diff.lines.length}/{diff.total_lines} 行）
                    </button>
                  )}
                </div>
              ) : (
                <div className="tree-empty">无净文本差异</div>
              )}
            </section>
          )}
        </div>
      )}

      {storage && (
        <footer className={"checkpoint-footer" + (storage.near_limit ? " warn" : "")}>
          <span>
            <HardDrive />
            检查点 {formatBytes(storage.used_bytes)} / {formatBytes(storage.max_bytes)}（保留 {storage.retention_days} 天）
          </span>
          {storage.expired_count > 0 && (
            <button type="button" className="btn btn-xs" disabled={working} onClick={() => void handleCleanup()}>
              <Trash2 />
              清理过期 ({storage.expired_count})
            </button>
          )}
        </footer>
      )}

      {preflight && (
        <Dialog title="安全撤销预检" onClose={() => setPreflight(null)}>
          <div className="revert-modal">
            <p className="revert-summary">
              可安全恢复 {preflight.can_revert_count} 项 · 冲突 {preflight.conflict_count} 项 · 已恢复{" "}
              {preflight.already_reverted_count} 项 · 不可恢复 {preflight.unavailable_count} 项
            </p>

            {preflight.has_conflicts && (
              <div className="panel-alert danger" role="alert">
                <AlertTriangle />
                <span>检测到任务后被外部修改的冲突文件。默认不会改动任何文件；你可以核对版本对比，或仅撤销安全子集。</span>
              </div>
            )}

            <div className="revert-items">
              {preflight.items.map((item) => (
                <div key={item.path} className={"revert-item " + item.state}>
                  <div className="revert-item-head">
                    <code>{item.path}</code>
                    <span className={"status-pill " + item.state}>
                      {
                        {
                          can_revert: item.action === "delete_new_file" ? "将移除新建文件" : "可恢复原件",
                          conflict: "冲突（保留现状）",
                          already_reverted: "已恢复",
                          unavailable: "不可恢复",
                        }[item.state]
                      }
                    </span>
                  </div>
                  <p>{item.reason}</p>
                  {item.state === "conflict" && item.versions && (
                    <details className="conflict-compare">
                      <summary>查看任务前 / 任务后 / 当前磁盘三方对比</summary>
                      <div className="conflict-grid">
                        <div>
                          <h5>任务前</h5>
                          <pre>{item.versions.before.exists ? item.versions.before.text ?? "" : "(不存在)"}</pre>
                        </div>
                        <div>
                          <h5>任务后</h5>
                          <pre>{item.versions.after.exists ? item.versions.after.text ?? "" : "(不存在)"}</pre>
                        </div>
                        <div>
                          <h5>当前磁盘</h5>
                          <pre>{item.versions.current.exists ? item.versions.current.text ?? "" : "(已被移除)"}</pre>
                        </div>
                      </div>
                    </details>
                  )}
                </div>
              ))}
            </div>

            {preflight.has_new_deletes && (
              <label className="plan-ack">
                <input
                  type="checkbox"
                  checked={confirmNewDelete}
                  onChange={(e) => setConfirmNewDelete(e.target.checked)}
                />
                确认移除上述由本任务新建的文件（仅移除文件本身，不删除父目录）
              </label>
            )}

            <div className="revert-actions">
              <button type="button" className="btn" onClick={() => setPreflight(null)}>
                取消
              </button>
              {preflight.has_conflicts ? (
                <button
                  type="button"
                  className="btn btn-primary"
                  disabled={working || preflight.can_revert_count === 0 || (preflight.has_new_deletes && !confirmNewDelete)}
                  onClick={() => void runRevert(true)}
                >
                  仅撤销安全子集 ({preflight.can_revert_count})
                </button>
              ) : (
                <button
                  type="button"
                  className="btn btn-primary"
                  disabled={working || preflight.can_revert_count === 0 || (preflight.has_new_deletes && !confirmNewDelete)}
                  onClick={() => void runRevert(false)}
                >
                  确认安全撤销 ({preflight.can_revert_count})
                </button>
              )}
            </div>
          </div>
        </Dialog>
      )}
    </aside>
  );
}
