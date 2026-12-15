import { Activity, ArrowDown, Copy, FileDiff, Sparkles, Wrench } from "lucide-react";
import { useEffect, useLayoutEffect, useRef, useState } from "react";
import type { AgentStore } from "../store/useAgentStore";
import type { PlanVersion } from "../types/protocol";
import { ApprovalCard } from "./ApprovalCard";
import { Dialog } from "./Dialog";
import { MessageItem } from "./MessageItem";
import { PlanCard } from "./PlanCard";
import { RewindDialog } from "./RewindDialog";

interface ChatTimelineProps {
  store: AgentStore;
  onOpenChanges?: () => void;
  onOpenTasks?: () => void;
}

export function ChatTimeline({ store, onOpenChanges, onOpenTasks }: ChatTimelineProps) {
  const {
    messages,
    pendingApprovals,
    plans,
    tasks,
    taskProgress,
    steers,
    queue,
    isStreaming,
    isStopping,
    workMode,
    setWorkMode,
    health,
    highlightedEntryId,
    clearHighlight,
  } = store;
  const scroller = useRef<HTMLDivElement>(null);
  const [following, setFollowing] = useState(true);
  const [rewindTarget, setRewindTarget] = useState<string | null>(null);
  const last = messages.at(-1);
  const latestPlan: PlanVersion | undefined = plans[0];
  const latestTask = tasks[0];

  function jump() {
    const node = scroller.current;
    if (node) node.scrollTop = node.scrollHeight;
    setFollowing(true);
  }

  useLayoutEffect(() => {
    if (following && !highlightedEntryId) jump();
  }, [messages, plans.length, following, highlightedEntryId]);

  useLayoutEffect(() => {
    if (pendingApprovals.length || last?.role === "user") jump();
  }, [pendingApprovals.length, last?.id, last?.role]);

  useEffect(() => {
    if (!highlightedEntryId) return;
    const container = scroller.current;
    if (!container) return;
    const el = container.querySelector<HTMLElement>(`[data-entry-id="${CSS.escape(highlightedEntryId)}"]`);
    if (el) {
      setFollowing(false);
      el.scrollIntoView({ behavior: "smooth", block: "center" });
    }
    const timer = window.setTimeout(() => clearHighlight(), 3500);
    return () => window.clearTimeout(timer);
  }, [highlightedEntryId, messages.length, clearHighlight]);

  function handleRevisePlan(plan: PlanVersion, note: string) {
    setWorkMode("plan");
    void store.sendMessage(`请根据以下补充要求修订计划 v${plan.version}：\n${note}`, () => {}, {
      mode: "plan",
      planId: plan.plan_id,
    });
  }

  function handleRegeneratePlan(plan: PlanVersion) {
    setWorkMode("plan");
    void store.sendMessage(`请重新检查相关文件并重新生成计划（基于计划 ${plan.plan_id}）。`, () => {}, {
      mode: "plan",
      planId: plan.plan_id,
    });
  }

  function handleConfirmPlan(plan: PlanVersion, acknowledgeChanges: boolean) {
    setWorkMode("agent");
    void store.sendMessage(`已确认计划 v${plan.version}，请按计划开始执行并运行约定验证。`, () => {}, {
      mode: "agent",
      planId: plan.plan_id,
      planVersion: plan.version,
      acknowledgePlanChanges: acknowledgeChanges,
    });
  }

  const canModifySession = Boolean(!isStreaming && health?.session_id && health.session_writable);
  const undeliveredSteers = steers.filter((s) => s.status === "undelivered");

  return (
    <div className="chat-area">
      <div
        className="timeline"
        ref={scroller}
        onScroll={(e) => {
          const el = e.currentTarget;
          setFollowing(el.scrollHeight - el.scrollTop - el.clientHeight < 52);
        }}
      >
        <div className="timeline-inner">
          {messages.map((m) => (
            <MessageItem
              key={m.id}
              message={m}
              streaming={isStreaming && m === last}
              highlighted={Boolean(highlightedEntryId && (m.entry_id === highlightedEntryId || m.id === highlightedEntryId))}
              canModifySession={canModifySession}
              onFork={(eid) => void store.forkFromMessage(eid)}
              onRewind={(eid) => setRewindTarget(eid)}
            />
          ))}

          {(isStreaming || isStopping) && (
            <div className="v04-live-strip" role="status">
              <div className="v04-live-main">
                <span className="status-dot busy" />
                <strong>{isStopping ? "正在停止任务…" : taskProgress?.activity || "正在思考…"}</strong>
                {taskProgress && taskProgress.iteration > 0 && (
                  <small>
                    第 {taskProgress.iteration} 轮
                    {taskProgress.plan_steps_total ? ` · 计划共 ${taskProgress.plan_steps_total} 步` : ""}
                  </small>
                )}
              </div>
              <div className="v04-live-meta">
                {steers.length > 0 && <small>补充要求：{steers.length}</small>}
                {queue && queue.items.length > 0 && <small>队列待执行：{queue.items.length}</small>}
                {onOpenTasks && (
                  <button type="button" className="btn btn-xs" onClick={onOpenTasks}>
                    <Activity />
                    查看进度
                  </button>
                )}
              </div>
            </div>
          )}

          {!isStreaming && undeliveredSteers.length > 0 && (
            <div className="v04-undelivered-banner">
              <span>有 {undeliveredSteers.length} 条补充要求在任务结束前未送达（未自动发起新请求）：</span>
              {undeliveredSteers.map((s) => (
                <button
                  key={s.steer_id}
                  type="button"
                  className="btn btn-xs"
                  onClick={() => {
                    void navigator.clipboard.writeText(s.content).then(() => store.pushNotice("info", "已复制未送达要求"));
                  }}
                >
                  <Copy />
                  复制「{s.content.slice(0, 18)}」
                </button>
              ))}
            </div>
          )}

          {pendingApprovals.map((ap) => (
            <ApprovalCard
              workspace={health?.workspace}
              key={ap.approval_id}
              approval={ap}
              onDecide={store.decideApproval}
            />
          ))}
          {latestPlan && (
            <PlanCard
              plan={latestPlan}
              busy={isStreaming}
              writable={Boolean(health?.writable)}
              onRevise={handleRevisePlan}
              onRegenerate={handleRegeneratePlan}
              onConfirmAndExecute={handleConfirmPlan}
              onCancel={(pid) => void store.cancelPlan(pid)}
            />
          )}
          {!isStreaming && last?.role === "assistant" && workMode === "ask" && health?.writable && (
            <div className="mode-handoff">
              <span>当前处于 Ask 只读模式。如需修改代码：</span>
              <button type="button" className="btn btn-xs" onClick={() => setWorkMode("plan")}>
                <Sparkles />
                切换到规划
              </button>
              <button type="button" className="btn btn-xs" onClick={() => setWorkMode("agent")}>
                <Wrench />
                切换到执行
              </button>
            </div>
          )}
          {!isStreaming && latestTask && latestTask.summary.written_files > 0 && onOpenChanges && (
            <div className="task-banner">
              <span>
                本次任务已写入 {latestTask.summary.written_files} 个文件（+{latestTask.summary.additions} / -
                {latestTask.summary.deletions}）
              </span>
              <button type="button" className="btn btn-primary btn-xs" onClick={onOpenChanges}>
                <FileDiff />
                审查变更与撤销
              </button>
            </div>
          )}
        </div>
      </div>
      {!following && (
        <button className="jump icon-btn" onClick={jump} aria-label="回到最新消息">
          <ArrowDown />
        </button>
      )}
      {rewindTarget && health?.session_id && (
        <Dialog title="确认回退会话指针" onClose={() => setRewindTarget(null)}>
          <RewindDialog
            store={store}
            sessionId={health.session_id}
            entryId={rewindTarget}
            onClose={() => setRewindTarget(null)}
          />
        </Dialog>
      )}
    </div>
  );
}
