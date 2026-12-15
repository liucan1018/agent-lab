import {
  Activity,
  AlertTriangle,
  ArrowDown,
  ArrowUp,
  Check,
  Clock,
  Copy,
  Database,
  Gauge,
  ListChecks,
  Play,
  RefreshCw,
  Shrink,
  Trash2,
  X,
} from "lucide-react";
import { useEffect, useState } from "react";
import type { AgentStore } from "../store/useAgentStore";
import type { UsageBucket, UsageReport } from "../types/protocol";

interface TaskPanelProps {
  store: AgentStore;
  onClose?: () => void;
}

const PROGRESS_LABELS: Record<string, string> = {
  queued: "排队中",
  running: "运行中",
  waiting_approval: "等待审批",
  stopping: "正在停止",
  completed: "已完成",
  aborted: "已停止",
  error: "执行出错",
  interrupted: "已中断",
};

const STEER_LABELS: Record<string, string> = {
  queued: "已排队",
  delivered: "已送达",
  undelivered: "未送达",
};

function formatDuration(ms: number): string {
  if (!Number.isFinite(ms) || ms < 0) return "0s";
  if (ms < 1000) return `${ms}ms`;
  const secs = Math.floor(ms / 1000);
  const mins = Math.floor(secs / 60);
  const rem = secs % 60;
  return mins > 0 ? `${mins}分 ${rem}秒` : `${rem}秒`;
}

function formatTokenCount(value: number | null, bucket: UsageBucket): string {
  if (bucket.calls === 0) return "—";
  if (bucket.usage_status === "missing" || value === null) return "未返回";
  return value.toLocaleString("zh-CN");
}

function formatCacheRate(bucket: UsageBucket): string {
  if (bucket.calls === 0) return "—";
  if (bucket.cache_hit_rate === null) return "—";
  return `${(bucket.cache_hit_rate * 100).toFixed(1)}%`;
}

function UsageTable({ report }: { report: UsageReport | null }) {
  if (!report) {
    return <p className="v04-muted">当前暂无用量记录。</p>;
  }
  const rows: { label: string; bucket: UsageBucket }[] = [
    { label: "主模型", bucket: report.main },
    { label: "摘要", bucket: report.summary },
    { label: "子代理", bucket: report.subagent },
    { label: "合计", bucket: report.total },
  ];
  return (
    <div className="v04-usage-wrap">
      <div className="v04-usage-meta">
        <span>摘要次数：{report.compaction_count}</span>
        <span>耗时：{formatDuration(report.duration_ms)}</span>
      </div>
      <div className="v04-table-scroll">
        <table className="v04-usage-table">
          <thead>
            <tr>
              <th>维度</th>
              <th>输入</th>
              <th>输出</th>
              <th>总量</th>
              <th>缓存命中</th>
              <th>命中率</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(({ label, bucket }) => (
              <tr key={label} className={label === "合计" ? "total-row" : ""}>
                <td>
                  {label}
                  {bucket.usage_status === "partial" && (
                    <small className="v04-warn-note">（含 {bucket.missing_usage_calls} 轮未返回）</small>
                  )}
                  {bucket.usage_status === "missing" && (
                    <small className="v04-warn-note">（未返回）</small>
                  )}
                </td>
                <td>{formatTokenCount(bucket.input_tokens, bucket)}</td>
                <td>{formatTokenCount(bucket.output_tokens, bucket)}</td>
                <td>{formatTokenCount(bucket.total_tokens, bucket)}</td>
                <td>{formatTokenCount(bucket.cache_read_tokens, bucket)}</td>
                <td>{formatCacheRate(bucket)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {report.cost_estimate ? (
        <div className="v04-cost-card">
          <div>
            <strong>
              估算费用：{report.cost_estimate.estimated_amount} {report.cost_estimate.currency}
            </strong>
            <small>
              计价生效时间：{report.cost_estimate.effective_at}
              {report.cost_estimate.source ? ` · ${report.cost_estimate.source}` : ""}
            </small>
          </div>
          <small className="v04-muted">{report.cost_estimate.note}（实际账单：未接入）</small>
        </div>
      ) : (
        <p className="v04-muted">未配置可追溯计价规则，仅展示 Token 用量，不估算费用。</p>
      )}
    </div>
  );
}

export function TaskPanel({ store, onClose }: TaskPanelProps) {
  const [tab, setTab] = useState<"progress" | "usage" | "context">("progress");
  const [usageScope, setUsageScope] = useState<"task" | "session">("task");
  const [compactNote, setCompactNote] = useState("");
  const [compacting, setCompacting] = useState(false);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [nowSec, setNowSec] = useState(() => Date.now() / 1000);

  const { taskProgress, steers, queue, telemetry, health, isStreaming } = store;

  useEffect(() => {
    if (!isStreaming) return;
    const timer = window.setInterval(() => setNowSec(Date.now() / 1000), 1000);
    return () => window.clearInterval(timer);
  }, [isStreaming]);

  useEffect(() => {
    if (health?.session_id) {
      void store.refreshTelemetry(health.session_id);
    }
  }, [health?.session_id, store.refreshTelemetry]);

  const liveElapsedMs =
    taskProgress && taskProgress.ended_at === null && isStreaming
      ? Math.max(taskProgress.elapsed_ms, Math.max(0, Math.round((nowSec - taskProgress.started_at) * 1000)))
      : taskProgress?.elapsed_ms ?? 0;

  async function copySteer(steerId: string, content: string) {
    try {
      await navigator.clipboard.writeText(content);
      setCopiedId(steerId);
      window.setTimeout(() => setCopiedId((prev) => (prev === steerId ? null : prev)), 1800);
    } catch {
      store.pushNotice("warn", "复制失败，请手动选中复制");
    }
  }

  function moveQueueItem(index: number, delta: -1 | 1) {
    if (!queue) return;
    const next = [...queue.items];
    const target = index + delta;
    if (target < 0 || target >= next.length) return;
    [next[index], next[target]] = [next[target], next[index]];
    void store.reorderQueue(next.map((item) => item.queue_id));
  }

  async function runCompact() {
    if (!health?.session_id || compacting) return;
    setCompacting(true);
    try {
      await store.compactSession(compactNote.trim() || undefined);
      setCompactNote("");
    } finally {
      setCompacting(false);
    }
  }

  const ctx = telemetry?.context;
  const ctxRatio = ctx && ctx.budget > 0 ? Math.min(100, Math.round((ctx.estimated_tokens / ctx.budget) * 100)) : 0;

  return (
    <aside className="right-panel v04-task-panel" aria-label="任务进度、用量与上下文">
      <header className="right-panel-header">
        <strong>
          <Activity />
          任务与用量
        </strong>
        <div className="right-panel-actions">
          <button
            type="button"
            className="icon-btn"
            title="刷新任务遥测"
            aria-label="刷新任务遥测"
            onClick={() => void store.refreshTelemetry(health?.session_id)}
          >
            <RefreshCw />
          </button>
          {onClose && (
            <button type="button" className="icon-btn" title="关闭面板" aria-label="关闭面板" onClick={onClose}>
              <X />
            </button>
          )}
        </div>
      </header>

      <div className="v04-tabs" role="tablist" aria-label="任务面板视图">
        <button
          type="button"
          role="tab"
          aria-selected={tab === "progress"}
          className={"v04-tab" + (tab === "progress" ? " active" : "")}
          onClick={() => setTab("progress")}
        >
          <ListChecks />
          进度与队列
          {queue?.items.length ? <small className="top-badge">{queue.items.length}</small> : null}
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={tab === "usage"}
          className={"v04-tab" + (tab === "usage" ? " active" : "")}
          onClick={() => setTab("usage")}
        >
          <Gauge />
          用量
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={tab === "context"}
          className={"v04-tab" + (tab === "context" ? " active" : "")}
          onClick={() => setTab("context")}
        >
          <Database />
          上下文
        </button>
      </div>

      <div className="v04-panel-body">
        {tab === "progress" && (
          <div className="v04-section-stack">
            <section className="v04-card">
              <div className="v04-card-head">
                <strong>执行进度</strong>
                {taskProgress && (
                  <span className={"status-pill " + taskProgress.status}>
                    {PROGRESS_LABELS[taskProgress.status] ?? taskProgress.status}
                  </span>
                )}
              </div>
              {taskProgress ? (
                <>
                  <p className="v04-activity-text">{taskProgress.activity}</p>
                  <div className="v04-kv-grid">
                    <span>
                      <Clock /> 已用时间：{formatDuration(liveElapsedMs)}
                    </span>
                    <span>
                      轮次：{taskProgress.iteration} / {taskProgress.max_turns}
                    </span>
                    <span>模式：{taskProgress.mode.toUpperCase()}</span>
                    {taskProgress.plan_steps_total !== null && (
                      <span>计划步骤：共 {taskProgress.plan_steps_total} 步</span>
                    )}
                  </div>
                  {taskProgress.retry_state?.active && (
                    <div className="panel-alert warn">
                      <AlertTriangle />
                      <span>
                        模型请求重试中（{taskProgress.retry_state.attempt}/{taskProgress.retry_state.max_attempts}）：
                        {taskProgress.retry_state.error_message}
                      </span>
                    </div>
                  )}
                  {taskProgress.active_tools.length > 0 && (
                    <div className="v04-subblock">
                      <h4>运行中工具</h4>
                      {taskProgress.active_tools.map((t) => (
                        <div key={t.tool_call_id} className="v04-tool-row">
                          <code>{t.tool_name}</code>
                          <span>{t.activity}</span>
                        </div>
                      ))}
                    </div>
                  )}
                  {taskProgress.tool_failures.length > 0 && (
                    <div className="v04-subblock">
                      <h4>工具失败记录（单独标注，不等同于整项任务失败）</h4>
                      {taskProgress.tool_failures.slice(-3).map((f) => (
                        <div key={f.tool_call_id} className="v04-tool-row danger">
                          <code>{f.tool_name}</code>
                          <span>{f.summary}</span>
                        </div>
                      ))}
                    </div>
                  )}
                  {taskProgress.plan_steps.length > 0 && (
                    <div className="v04-subblock">
                      <h4>确认计划步骤（共 {taskProgress.plan_steps.length} 步）</h4>
                      <ol className="v04-plan-steps">
                        {taskProgress.plan_steps.map((step, i) => (
                          <li key={i}>{step}</li>
                        ))}
                      </ol>
                    </div>
                  )}
                  {taskProgress.touched_files.length > 0 && (
                    <div className="v04-subblock">
                      <h4>关联文件</h4>
                      <div className="v04-file-chips">
                        {taskProgress.touched_files.map((fp) => (
                          <code key={fp}>{fp}</code>
                        ))}
                      </div>
                    </div>
                  )}
                  {taskProgress.side_effects && taskProgress.side_effects.written_files > 0 && (
                    <div className="panel-alert">
                      <span>
                        已产生副作用：写入 {taskProgress.side_effects.written_files} 个文件（
                        {taskProgress.side_effects.files.join("、")}）
                      </span>
                    </div>
                  )}
                </>
              ) : (
                <p className="v04-muted">当前会话尚未开始任务。启动后将按真实执行事件更新进度。</p>
              )}
            </section>

            <section className="v04-card">
              <div className="v04-card-head">
                <strong>运行中补充要求（Steer）</strong>
                <small className="v04-muted">{steers.length} 条</small>
              </div>
              {steers.length === 0 ? (
                <p className="v04-muted">任务运行时可在底部输入框点击「补充要求」，在下一安全点注入。</p>
              ) : (
                <div className="v04-list">
                  {steers.map((s) => (
                    <div key={s.steer_id} className="v04-list-item">
                      <div className="v04-list-head">
                        <span className={"status-pill steer-" + s.status}>{STEER_LABELS[s.status] ?? s.status}</span>
                        {s.status === "undelivered" && (
                          <button
                            type="button"
                            className="btn btn-xs"
                            onClick={() => void copySteer(s.steer_id, s.content)}
                          >
                            {copiedId === s.steer_id ? <Check /> : <Copy />}
                            {copiedId === s.steer_id ? "已复制" : "复制要求"}
                          </button>
                        )}
                      </div>
                      <p>{s.content}</p>
                      {s.reason && <small className="v04-muted">{s.reason}</small>}
                    </div>
                  ))}
                </div>
              )}
            </section>

            <section className="v04-card">
              <div className="v04-card-head">
                <strong>完成后执行队列</strong>
                <small className="v04-muted">{queue?.items.length ?? 0} 项待执行</small>
              </div>
              {queue?.paused && (
                <div className="panel-alert warn">
                  <AlertTriangle />
                  <div className="v04-pause-box">
                    <span>{queue.pause_reason || "前项任务异常结束，队列已暂停。"}</span>
                    <div className="v04-inline-actions">
                      <button type="button" className="btn btn-primary btn-xs" onClick={() => void store.resumeQueue()}>
                        <Play />
                        继续下一项
                      </button>
                      <button type="button" className="btn btn-xs danger" onClick={() => void store.clearQueue()}>
                        <Trash2 />
                        清空队列
                      </button>
                    </div>
                  </div>
                </div>
              )}
              {!queue || queue.items.length === 0 ? (
                <p className="v04-muted">暂无排队任务。运行中可在输入框点击「完成后执行」追加，每项独立建立检查点。</p>
              ) : (
                <div className="v04-list">
                  {queue.items.map((item, idx) => (
                    <div key={item.queue_id} className="v04-list-item">
                      <div className="v04-list-head">
                        <span className="status-pill">#{idx + 1} · {item.mode.toUpperCase()}</span>
                        <div className="v04-inline-actions">
                          <button
                            type="button"
                            className="icon-btn"
                            title="上移"
                            aria-label="上移任务"
                            disabled={idx === 0}
                            onClick={() => moveQueueItem(idx, -1)}
                          >
                            <ArrowUp />
                          </button>
                          <button
                            type="button"
                            className="icon-btn"
                            title="下移"
                            aria-label="下移任务"
                            disabled={idx === queue.items.length - 1}
                            onClick={() => moveQueueItem(idx, 1)}
                          >
                            <ArrowDown />
                          </button>
                          <button
                            type="button"
                            className="icon-btn danger"
                            title="取消排队任务"
                            aria-label="取消排队任务"
                            onClick={() => void store.cancelQueueItem(item.queue_id)}
                          >
                            <Trash2 />
                          </button>
                        </div>
                      </div>
                      <p>{item.message}</p>
                    </div>
                  ))}
                </div>
              )}
            </section>
          </div>
        )}

        {tab === "usage" && (
          <div className="v04-section-stack">
            <div className="v04-seg">
              <button
                type="button"
                className={"mode-pill" + (usageScope === "task" ? " active" : "")}
                onClick={() => setUsageScope("task")}
              >
                当前/最近任务
              </button>
              <button
                type="button"
                className={"mode-pill" + (usageScope === "session" ? " active" : "")}
                onClick={() => setUsageScope("session")}
              >
                会话累计
              </button>
            </div>
            <section className="v04-card">
              <UsageTable report={usageScope === "task" ? telemetry?.task_usage ?? null : telemetry?.session_usage ?? null} />
            </section>
          </div>
        )}

        {tab === "context" && (
          <div className="v04-section-stack">
            <section className="v04-card">
              <div className="v04-card-head">
                <strong>上下文预算与缓存</strong>
                {ctx?.has_cache && <span className="status-pill created">含摘要缓存</span>}
              </div>
              {ctx ? (
                <>
                  <div className="v04-meter" aria-label="上下文估算占比">
                    <div className="v04-meter-fill" style={{ width: `${ctxRatio}%` }} />
                  </div>
                  <div className="v04-kv-grid">
                    <span>当前估算：{ctx.estimated_tokens.toLocaleString("zh-CN")} tokens</span>
                    <span>配置预算：{ctx.budget.toLocaleString("zh-CN")} tokens</span>
                    <span>触发阈值：{ctx.threshold.toLocaleString("zh-CN")} tokens</span>
                    <span>保留窗口：{ctx.keep_recent_tokens.toLocaleString("zh-CN")} tokens</span>
                    <span>覆盖消息数：{ctx.covered_count} 条</span>
                    <span>当前消息数：{ctx.message_count} 条</span>
                  </div>
                  {ctx.compaction_floor && (
                    <p className="v04-muted">
                      压缩下限节点：<code>{ctx.compaction_floor}</code>（回退操作不能早于此节点）
                    </p>
                  )}
                  {ctx.last_compaction ? (
                    <div className="v04-subblock">
                      <h4>最近一次压缩</h4>
                      <div className="v04-kv-grid">
                        <span>压缩前：{ctx.last_compaction.tokens_before?.toLocaleString("zh-CN") ?? "未记录"} tokens</span>
                        <span>压缩后：{ctx.last_compaction.tokens_after?.toLocaleString("zh-CN") ?? "未记录"} tokens</span>
                        <span>本次摘要：{ctx.last_compaction.summarized_count ?? "未记录"} 条</span>
                        <span>累计覆盖：{ctx.last_compaction.covered_count} 条</span>
                      </div>
                    </div>
                  ) : (
                    <p className="v04-muted">当前会话尚未执行过上下文摘要压缩。</p>
                  )}
                  <div className="v04-compact-box">
                    <input
                      className="field"
                      placeholder="可选：压缩说明（如“保留待办与关键文件路径”）"
                      value={compactNote}
                      disabled={compacting || isStreaming || !health?.model_configured || !health?.session_writable}
                      onChange={(e) => setCompactNote(e.target.value)}
                    />
                    <button
                      type="button"
                      className="btn btn-primary btn-xs"
                      disabled={
                        compacting ||
                        isStreaming ||
                        !health?.session_id ||
                        !health?.model_configured ||
                        !health?.session_writable
                      }
                      onClick={() => void runCompact()}
                    >
                      <Shrink />
                      {compacting ? "压缩中…" : "手动压缩上下文"}
                    </button>
                  </div>
                </>
              ) : (
                <p className="v04-muted">选择或创建会话后可查看上下文估算与压缩状态。</p>
              )}
            </section>
          </div>
        )}
      </div>
    </aside>
  );
}
