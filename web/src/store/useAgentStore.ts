import { useCallback, useEffect, useRef, useState } from "react";
import { projectClient } from "../api/client";
import type { ModelProfile, Snapshot } from "../types/workbench";
import type {
  AgentStreamEvent,
  ConfigUpdateRequest,
  ContextFileRef,
  HealthResponse,
  PendingApproval,
  PlanVersion,
  SessionBranchLeaf,
  SessionQueueState,
  SessionSummary,
  SessionTelemetry,
  SteerRecord,
  TaskProgressState,
  TaskRecord,
  TimelineMessage,
  ToolInfo,
  WorkMode,
} from "../types/protocol";

export interface StatusNotice {
  id: string;
  level: "info" | "warn" | "error";
  text: string;
}

export interface SendOptions {
  mode?: WorkMode;
  planId?: string;
  planVersion?: number;
  acknowledgePlanChanges?: boolean;
  contextRefs?: ContextFileRef[];
}

export interface AgentStore {
  api: ReturnType<typeof projectClient>;
  health: HealthResponse | null;
  sessions: SessionSummary[];
  tools: ToolInfo[];
  messages: TimelineMessage[];
  pendingApprovals: PendingApproval[];
  plans: PlanVersion[];
  tasks: TaskRecord[];
  telemetry: SessionTelemetry | null;
  taskProgress: TaskProgressState | null;
  steers: SteerRecord[];
  queue: SessionQueueState | null;
  branches: SessionBranchLeaf[];
  compactionFloor: string | null;
  highlightedEntryId: string | null;
  workMode: WorkMode;
  notices: StatusNotice[];
  isStreaming: boolean;
  isStopping: boolean;
  isLoading: boolean;
  viewVersion: number;
  connectionError: string | null;
  setWorkMode: (mode: WorkMode) => void;
  setProfile: (profile: ModelProfile | null) => void;
  clearHighlight: () => void;
  refreshAll: () => Promise<void>;
  refreshWorkbenchData: (sessionId?: string | null) => Promise<void>;
  refreshTelemetry: (sessionId?: string | null) => Promise<void>;
  sendMessage: (text: string, rejected: () => void, opts?: SendOptions) => Promise<void>;
  steerTask: (message: string) => Promise<boolean>;
  enqueueTask: (message: string, opts?: { mode?: WorkMode; contextRefs?: ContextFileRef[] }) => Promise<boolean>;
  reorderQueue: (queueIds: string[]) => Promise<void>;
  cancelQueueItem: (queueId: string) => Promise<void>;
  resumeQueue: () => Promise<void>;
  clearQueue: () => Promise<void>;
  abort: () => Promise<void>;
  createSession: () => Promise<void>;
  resumeSession: (sessionId: string) => Promise<void>;
  jumpToSessionMessage: (sessionId: string, entryId?: string | null) => Promise<void>;
  renameSession: (sessionId: string, name: string) => Promise<void>;
  updateSessionMeta: (sessionId: string, patch: { name?: string; pinned?: boolean; archived?: boolean }) => Promise<void>;
  forkFromMessage: (entryId: string, name?: string) => Promise<void>;
  rewindToMessage: (entryId: string) => Promise<void>;
  deleteSession: (sessionId: string) => Promise<void>;
  clearSession: () => Promise<void>;
  compactSession: (instructions?: string) => Promise<void>;
  updateConfig: (patch: ConfigUpdateRequest) => Promise<void>;
  decideApproval: (approvalId: string, approved: boolean, reason?: string) => Promise<void>;
  cancelPlan: (planId: string) => Promise<void>;
  pushNotice: (level: StatusNotice["level"], text: string) => void;
  dismissNotice: (id: string) => void;
}

function makeId(prefix: string): string {
  return `${prefix}-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
}

export function useAgentStore(initial?: Snapshot): AgentStore {
  // 切换项目会重新挂载组件，旧回调仍使用创建时绑定的项目。
  const [apiClient] = useState(() => projectClient(initial?.health.project_id));
  const [health, setHealth] = useState<HealthResponse | null>(initial?.health ?? null);
  const [sessions, setSessions] = useState<SessionSummary[]>(initial?.sessions ?? []);
  const [tools, setTools] = useState<ToolInfo[]>(initial?.tools ?? []);
  const [messages, setMessages] = useState<TimelineMessage[]>(initial?.history.messages ?? []);
  const [pendingApprovals, setPendingApprovals] = useState<PendingApproval[]>(
    initial?.health.pending_approvals ?? [],
  );
  const [plans, setPlans] = useState<PlanVersion[]>([]);
  const [tasks, setTasks] = useState<TaskRecord[]>([]);
  const [telemetry, setTelemetry] = useState<SessionTelemetry | null>(null);
  const [taskProgress, setTaskProgress] = useState<TaskProgressState | null>(null);
  const [steers, setSteers] = useState<SteerRecord[]>([]);
  const [queue, setQueue] = useState<SessionQueueState | null>(null);
  const [branches, setBranches] = useState<SessionBranchLeaf[]>(initial?.history.branches ?? []);
  const [compactionFloor, setCompactionFloor] = useState<string | null>(initial?.history.compaction_floor ?? null);
  const [highlightedEntryId, setHighlightedEntryId] = useState<string | null>(null);
  const [workMode, setWorkMode] = useState<WorkMode>("ask");
  const [notices, setNotices] = useState<StatusNotice[]>([]);
  const [isStreaming, setIsStreaming] = useState(false);
  const [isStopping, setIsStopping] = useState(false);
  const [isLoading, setIsLoading] = useState(!initial);
  const [viewVersion, setViewVersion] = useState(0);
  const [connectionError, setConnectionError] = useState<string | null>(null);

  const sessionEpoch = useRef(0);
  const abortControllerRef = useRef<AbortController | null>(null);
  const activeAssistantIdRef = useRef<string | null>(null);
  const lastEventSeqRef = useRef<number>(initial?.history.event_seq ?? 0);
  const activeTaskIdRef = useRef<string | null>(initial?.history.active_task_id ?? null);
  const seenEventKeysRef = useRef<Set<string>>(new Set());
  const resyncPendingRef = useRef(false);

  const pushNotice = useCallback((level: StatusNotice["level"], text: string) => {
    const id = makeId("notice");
    setNotices((prev) => [...prev.slice(-4), { id, level, text }]);
  }, []);

  const dismissNotice = useCallback((id: string) => {
    setNotices((prev) => prev.filter((n) => n.id !== id));
  }, []);

  const clearHighlight = useCallback(() => setHighlightedEntryId(null), []);

  useEffect(() => {
    const notice = notices.find((n) => n.level === "info");
    if (!notice) return;
    const timer = window.setTimeout(() => dismissNotice(notice.id), 4500);
    return () => window.clearTimeout(timer);
  }, [notices, dismissNotice]);

  const applyTelemetry = useCallback((data: SessionTelemetry | null) => {
    setTelemetry(data);
    setTaskProgress(data?.progress ?? null);
    setSteers(data?.steers ?? []);
    setQueue(data?.queue ?? null);
    setIsStopping(Boolean(data?.stopping));
    if (data?.active_task_id) {
      activeTaskIdRef.current = data.active_task_id;
    }
  }, []);

  const refreshTelemetry = useCallback(
    async (sessionId?: string | null) => {
      if (!sessionId) {
        applyTelemetry(null);
        return;
      }
      try {
        const data = await apiClient.getSessionTelemetry(sessionId);
        applyTelemetry(data);
      } catch {
        // 刷新失败时保留上次成功加载的数据。
      }
    },
    [apiClient, applyTelemetry],
  );

  const refreshWorkbenchData = useCallback(
    async (sessionId?: string | null) => {
      try {
        const sid = sessionId ?? undefined;
        const [planList, taskList] = await Promise.all([apiClient.listPlans(sid), apiClient.listTasks(sid)]);
        setPlans(planList);
        setTasks(taskList);
        await refreshTelemetry(sessionId);
      } catch {
        // 保留现有视图，等待下次刷新。
      }
    },
    [apiClient, refreshTelemetry],
  );

  const refreshAll = useCallback(async () => {
    try {
      const [h, sess, tls, history] = await Promise.all([
        apiClient.getHealth(),
        apiClient.listSessions(),
        apiClient.listTools(),
        apiClient.getCurrentMessages(),
      ]);
      setHealth(h);
      setSessions(sess);
      setTools(tls);
      setMessages(history.messages);
      setBranches(history.branches ?? []);
      setCompactionFloor(history.compaction_floor ?? null);
      lastEventSeqRef.current = history.event_seq ?? 0;
      activeTaskIdRef.current = history.active_task_id ?? null;
      setPendingApprovals(h.pending_approvals ?? []);
      setConnectionError(null);
      await refreshWorkbenchData(h.session_id);
    } catch (err) {
      setConnectionError(err instanceof Error ? err.message : String(err));
    } finally {
      setIsLoading(false);
    }
  }, [apiClient, refreshWorkbenchData]);

  useEffect(() => {
    if (!initial) void refreshAll();
    else void refreshWorkbenchData(initial.health.session_id);
    return () => {
      abortControllerRef.current?.abort();
      abortControllerRef.current = null;
    };
  }, [refreshAll, refreshWorkbenchData, initial]);

  useEffect(() => {
    // 即使当前会话没有新事件，模型探测或其他会话的任务也可能结束。
    if (!health?.profile?.testing && !health?.running_sessions?.some((id) => id !== health.session_id))
      return;
    let active = true;
    const timer = window.setInterval(async () => {
      try {
        const [h, rows] = await Promise.all([apiClient.getHealth(), apiClient.listSessions()]);
        if (active && h.session_id === health.session_id) {
          setHealth(h);
          setSessions(rows);
        }
      } catch {
        // 轮询失败时保留当前视图，等待下一次轮询。
      }
    }, 2000);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [health, apiClient]);

  const ensureAssistantMessage = useCallback((): string => {
    if (activeAssistantIdRef.current) {
      return activeAssistantIdRef.current;
    }
    const id = makeId("asst");
    activeAssistantIdRef.current = id;
    setMessages((prev) => [
      ...prev,
      {
        id,
        role: "assistant",
        content: "",
        reasoning: "",
        tool_calls: [],
        timestamp: Date.now() / 1000,
      },
    ]);
    return id;
  }, []);

  const handleStreamEvent = useCallback(
    (event: AgentStreamEvent) => {
      // 断线回放可能覆盖已显示的事件，按任务和序号去重。重同步通知始终处理。
      if (typeof event.seq === "number" && event.type !== "resync_required") {
        const key = `${event.task_id ?? activeTaskIdRef.current ?? "none"}:${event.seq}`;
        if (seenEventKeysRef.current.has(key)) {
          return;
        }
        seenEventKeysRef.current.add(key);
        if (seenEventKeysRef.current.size > 4000) {
          seenEventKeysRef.current.clear();
          seenEventKeysRef.current.add(key);
        }
        lastEventSeqRef.current = Math.max(lastEventSeqRef.current, event.seq);
      }
      if (event.task_id) {
        activeTaskIdRef.current = event.task_id;
      }

      switch (event.type) {
        case "resync_required": {
          resyncPendingRef.current = true;
          pushNotice("info", "事件流窗口已更新，正在从服务端重新同步会话快照…");
          abortControllerRef.current?.abort();
          break;
        }
        case "agent_start": {
          if (event.data.task_id) {
            activeTaskIdRef.current = event.data.task_id;
          }
          setIsStopping(false);
          // 草稿首次发送后才有会话 ID，异步刷新时要防止旧请求覆盖新会话。
          const source = abortControllerRef.current;
          void Promise.all([apiClient.getHealth(), apiClient.listSessions()])
            .then(([h, sess]) => {
              if (source !== abortControllerRef.current) return;
              setHealth(h);
              setSessions(sess);
            })
            .catch(() => {
              // 侧边栏刷新失败不影响正在接收的回复。
            });
          break;
        }
        case "turn_start": {
          activeAssistantIdRef.current = null;
          break;
        }
        case "message_start": {
          if (event.data.role === "assistant") {
            activeAssistantIdRef.current = null;
            ensureAssistantMessage();
          }
          break;
        }
        case "message_delta": {
          const targetId = ensureAssistantMessage();
          setMessages((prev) =>
            prev.map((m) =>
              m.id === targetId
                ? {
                    ...m,
                    content: m.content + event.data.content,
                    reasoning: m.reasoning + event.data.reasoning,
                  }
                : m,
            ),
          );
          break;
        }
        case "message_end": {
          if (event.data.role === "assistant") {
            const targetId = ensureAssistantMessage();
            setMessages((prev) =>
              prev.map((m) =>
                m.id === targetId
                  ? {
                      ...m,
                      content: event.data.content || m.content,
                      reasoning: event.data.reasoning || m.reasoning,
                      model: event.data.model,
                      stop_reason: event.data.stop_reason ?? m.stop_reason,
                    }
                  : m,
              ),
            );
          } else if (event.data.role === "user") {
            // 补充要求可能已在本地显示，确认送达时只补入时间线中缺失的消息。
            setMessages((prev) => {
              const tail = prev.at(-1);
              if (tail && tail.role === "user" && tail.content.trim() === event.data.content.trim()) {
                return prev;
              }
              return [
                ...prev,
                {
                  id: makeId("user-steer"),
                  role: "user",
                  content: event.data.content,
                  reasoning: "",
                  tool_calls: [],
                  timestamp: event.timestamp,
                },
              ];
            });
          }
          break;
        }
        case "tool_start": {
          const fallbackId = activeAssistantIdRef.current ?? makeId("asst");
          setMessages((prev) => {
            const hasOwner = prev.some((m) => m.tool_calls.some((tc) => tc.id === event.data.tool_call_id));
            if (hasOwner) {
              return prev.map((m) => ({
                ...m,
                tool_calls: m.tool_calls.map((tc) =>
                  tc.id === event.data.tool_call_id ? { ...tc, status: "running", is_error: false } : tc,
                ),
              }));
            }
            const newToolCall = {
              id: event.data.tool_call_id,
              name: event.data.tool_name,
              args: event.data.args,
              status: "running" as const,
              is_error: false,
            };
            const existingTarget = prev.some((m) => m.id === fallbackId);
            if (existingTarget) {
              activeAssistantIdRef.current = fallbackId;
              return prev.map((m) =>
                m.id === fallbackId ? { ...m, tool_calls: [...m.tool_calls, newToolCall] } : m,
              );
            }
            activeAssistantIdRef.current = fallbackId;
            return [
              ...prev,
              {
                id: fallbackId,
                role: "assistant",
                content: "",
                reasoning: "",
                tool_calls: [newToolCall],
                timestamp: Date.now() / 1000,
              },
            ];
          });
          break;
        }
        case "tool_update": {
          setMessages((prev) =>
            prev.map((m) => ({
              ...m,
              tool_calls: m.tool_calls.map((tc) =>
                tc.id === event.data.tool_call_id ? { ...tc, partial_result: event.data.partial_result } : tc,
              ),
            })),
          );
          break;
        }
        case "tool_end": {
          setMessages((prev) =>
            prev.map((m) => ({
              ...m,
              tool_calls: m.tool_calls.map((tc) =>
                tc.id === event.data.tool_call_id
                  ? {
                      ...tc,
                      status: event.data.is_error ? "error" : "completed",
                      result: event.data.result,
                      is_error: event.data.is_error,
                    }
                  : tc,
              ),
            })),
          );
          break;
        }
        case "task_progress": {
          setTaskProgress(event.data);
          setIsStopping(Boolean(event.data.stopping));
          break;
        }
        case "steer_updated": {
          setSteers((prev) => {
            const exists = prev.some((s) => s.steer_id === event.data.steer_id);
            if (exists) {
              return prev.map((s) => (s.steer_id === event.data.steer_id ? event.data : s));
            }
            return [...prev, event.data];
          });
          if (event.data.status === "undelivered") {
            pushNotice("warn", `补充要求未送达：「${event.data.content.slice(0, 28)}」，可在任务面板中复制。`);
          }
          break;
        }
        case "queue_updated": {
          setQueue(event.data);
          if (event.data.paused && event.data.pause_reason) {
            pushNotice("warn", event.data.pause_reason);
          }
          break;
        }
        case "usage_updated": {
          setTelemetry((prev) =>
            prev
              ? {
                  ...prev,
                  task_usage: event.data.task_usage,
                  session_usage: event.data.session_usage,
                  context: event.data.context,
                }
              : prev,
          );
          break;
        }
        case "approval_required": {
          setPendingApprovals((prev) => {
            if (prev.some((item) => item.approval_id === event.data.approval_id)) {
              return prev;
            }
            return [
              ...prev,
              {
                ...event.data,
                timestamp: event.timestamp,
              },
            ];
          });
          break;
        }
        case "approval_resolved": {
          setPendingApprovals((prev) => prev.filter((item) => item.approval_id !== event.data.approval_id));
          if (event.data.expired && event.data.reason) {
            pushNotice("warn", event.data.reason);
          }
          break;
        }
        case "plan_ready": {
          setPlans((prev) => [event.data, ...prev.filter((p) => p.plan_id !== event.data.plan_id)]);
          pushNotice("info", `已生成计划 v${event.data.version}，请核对后确认执行`);
          break;
        }
        case "task_updated": {
          setTasks((prev) => [event.data, ...prev.filter((t) => t.task_id !== event.data.task_id)]);
          break;
        }
        case "context_compacted": {
          pushNotice(
            "info",
            `上下文已压缩：${event.data.tokens_before} -> ${event.data.tokens_after} tokens（摘要 ${event.data.summarized_count} 条消息）`,
          );
          break;
        }
        case "retry_start": {
          pushNotice(
            "warn",
            `请求重试中 (${event.data.attempt}/${event.data.max_attempts})：${event.data.error_message}`,
          );
          break;
        }
        case "retry_end": {
          if (!event.data.success) {
            pushNotice("error", `自动重试失败：${event.data.final_error ?? "unknown error"}`);
          }
          break;
        }
        case "agent_end": {
          setIsStopping(false);
          if (event.data.stop_reason === "cancelled") {
            pushNotice("warn", "任务已停止");
          } else if (event.data.stop_reason === "error") {
            pushNotice("error", event.data.final_text || "执行出错");
          } else if (event.data.stop_reason === "max_turns") {
            pushNotice("warn", `达到最大推理轮次 (${event.data.iterations})`);
          }
          activeAssistantIdRef.current = null;
          break;
        }
        case "error": {
          pushNotice("error", event.data.message);
          break;
        }
        default:
          break;
      }
    },
    [apiClient, ensureAssistantMessage, pushNotice],
  );

  const attachRunningSessionRef = useRef<
    ((sessionId: string, afterSeq?: number, taskId?: string | null) => Promise<void>) | null
  >(null);

  const syncAfterStreamEnd = useCallback(
    async (epoch: number) => {
      try {
        const [h, sess, history] = await Promise.all([
          apiClient.getHealth(),
          apiClient.listSessions(),
          apiClient.getCurrentMessages(),
        ]);
        if (epoch !== sessionEpoch.current) return;
        setHealth(h);
        setSessions(sess);
        setMessages(history.messages);
        setBranches(history.branches ?? []);
        setCompactionFloor(history.compaction_floor ?? null);
        lastEventSeqRef.current = history.event_seq ?? 0;
        activeTaskIdRef.current = history.active_task_id ?? null;
        setPendingApprovals(h.pending_approvals ?? []);
        await refreshWorkbenchData(h.session_id);
        if (h.running && h.session_id && !abortControllerRef.current) {
          // 后续任务可能已自动启动，只续订事件流，重复提交对话会再创建一个任务。
          void attachRunningSessionRef.current?.(h.session_id, history.event_seq ?? 0, history.active_task_id ?? null);
        }
      } catch {
        // 同步失败时保留从事件流收到的消息。
      }
    },
    [apiClient, refreshWorkbenchData],
  );

  const sendMessage = useCallback(
    async (text: string, rejected: () => void, opts?: SendOptions) => {
      const trimmed = text.trim();
      if (!trimmed || isStreaming || isLoading || abortControllerRef.current) return;

      const epoch = ++sessionEpoch.current;
      const effectiveMode = opts?.mode ?? workMode;
      const clientRequestId = makeId("req");
      const userMsg: TimelineMessage = {
        id: makeId("user"),
        role: "user",
        content: trimmed,
        reasoning: "",
        tool_calls: [],
        timestamp: Date.now() / 1000,
      };
      setMessages((prev) => [...prev, userMsg]);
      activeAssistantIdRef.current = null;
      setSteers([]);
      setIsStopping(false);
      setIsStreaming(true);

      const controller = new AbortController();
      abortControllerRef.current = controller;

      try {
        await apiClient.streamChat(
          trimmed,
          (event) => {
            if (abortControllerRef.current === controller) handleStreamEvent(event);
          },
          controller.signal,
          health?.session_id ?? undefined,
          health?.profile?.version,
          {
            mode: effectiveMode,
            planId: opts?.planId,
            planVersion: opts?.planVersion,
            acknowledgePlanChanges: opts?.acknowledgePlanChanges,
            clientRequestId,
            contextRefs: opts?.contextRefs,
          },
        );
      } catch (err) {
        if ((err as Error).name !== "AbortError") {
          if (abortControllerRef.current === controller) {
            rejected();
            setMessages((prev) => prev.filter((m) => m.id !== userMsg.id));
            pushNotice("error", err instanceof Error ? err.message : String(err));
          }
        }
      } finally {
        if (abortControllerRef.current === controller) {
          abortControllerRef.current = null;
          activeAssistantIdRef.current = null;
          setPendingApprovals([]);
          setIsStreaming(false);
          setIsStopping(false);
          await syncAfterStreamEnd(epoch);
        }
      }
    },
    [
      apiClient,
      handleStreamEvent,
      health?.profile?.version,
      health?.session_id,
      isLoading,
      isStreaming,
      pushNotice,
      syncAfterStreamEnd,
      workMode,
    ],
  );

  const steerTask = useCallback(
    async (message: string): Promise<boolean> => {
      const sid = health?.session_id;
      const trimmed = message.trim();
      if (!sid || !trimmed) return false;
      try {
        const rec = await apiClient.steerSession(sid, trimmed, makeId("steer"));
        setSteers((prev) => [...prev.filter((s) => s.steer_id !== rec.steer_id), rec]);
        pushNotice("info", "已排队补充要求，将在下一安全点送达");
        return true;
      } catch (err) {
        pushNotice("error", err instanceof Error ? err.message : String(err));
        return false;
      }
    },
    [apiClient, health?.session_id, pushNotice],
  );

  const enqueueTask = useCallback(
    async (message: string, opts?: { mode?: WorkMode; contextRefs?: ContextFileRef[] }): Promise<boolean> => {
      const sid = health?.session_id;
      const trimmed = message.trim();
      if (!sid || !trimmed) return false;
      try {
        const q = await apiClient.enqueueSessionTask(sid, trimmed, {
          mode: opts?.mode ?? workMode,
          contextRefs: opts?.contextRefs,
          clientRequestId: makeId("qreq"),
        });
        setQueue(q);
        pushNotice("info", "已加入后续执行队列，前项完成后自动启动");
        return true;
      } catch (err) {
        pushNotice("error", err instanceof Error ? err.message : String(err));
        return false;
      }
    },
    [apiClient, health?.session_id, pushNotice, workMode],
  );

  const reorderQueue = useCallback(
    async (queueIds: string[]) => {
      const sid = health?.session_id;
      if (!sid) return;
      try {
        const q = await apiClient.reorderSessionQueue(sid, queueIds);
        setQueue(q);
      } catch (err) {
        pushNotice("error", err instanceof Error ? err.message : String(err));
      }
    },
    [apiClient, health?.session_id, pushNotice],
  );

  const cancelQueueItem = useCallback(
    async (queueId: string) => {
      const sid = health?.session_id;
      if (!sid) return;
      try {
        const q = await apiClient.cancelSessionQueueItem(sid, queueId);
        setQueue(q);
        pushNotice("info", "已取消排队任务");
      } catch (err) {
        pushNotice("error", err instanceof Error ? err.message : String(err));
      }
    },
    [apiClient, health?.session_id, pushNotice],
  );

  const resumeQueue = useCallback(async () => {
    const sid = health?.session_id;
    if (!sid) return;
    try {
      const q = await apiClient.resumeSessionQueue(sid);
      setQueue(q);
      const h = await apiClient.getHealth();
      setHealth(h);
      if (h.running && h.session_id && !abortControllerRef.current) {
        void attachRunningSessionRef.current?.(h.session_id, lastEventSeqRef.current, activeTaskIdRef.current);
      }
    } catch (err) {
      pushNotice("error", err instanceof Error ? err.message : String(err));
    }
  }, [apiClient, health?.session_id, pushNotice]);

  const clearQueue = useCallback(async () => {
    const sid = health?.session_id;
    if (!sid) return;
    try {
      const q = await apiClient.clearSessionQueue(sid);
      setQueue(q);
      pushNotice("info", "已清空后续执行队列");
    } catch (err) {
      pushNotice("error", err instanceof Error ? err.message : String(err));
    }
  }, [apiClient, health?.session_id, pushNotice]);

  const abort = useCallback(async () => {
    setIsStopping(true);
    try {
      const res = await apiClient.abortChat(health?.session_id ?? undefined);
      if (!res.running) {
        setIsStopping(false);
      }
    } catch {
      abortControllerRef.current?.abort();
      setIsStopping(false);
    }
  }, [apiClient, health?.session_id]);

  const attachRunningSession = useCallback(
    async (sessionId: string, afterSeq = 0, taskId?: string | null) => {
      const epoch = ++sessionEpoch.current;
      abortControllerRef.current?.abort();
      const controller = new AbortController();
      abortControllerRef.current = controller;
      activeAssistantIdRef.current = null;
      resyncPendingRef.current = false;
      setIsStreaming(true);
      try {
        await apiClient.subscribeSessionEvents(
          sessionId,
          (event) => {
            if (abortControllerRef.current === controller) handleStreamEvent(event);
          },
          controller.signal,
          afterSeq,
          taskId,
        );
      } catch (err) {
        if ((err as Error).name !== "AbortError") {
          pushNotice("warn", "订阅连接已断开，正在同步最新任务状态…");
        }
      } finally {
        if (abortControllerRef.current === controller) {
          abortControllerRef.current = null;
          activeAssistantIdRef.current = null;
          setIsStreaming(false);
          setIsStopping(false);
          if (resyncPendingRef.current) {
            resyncPendingRef.current = false;
            seenEventKeysRef.current.clear();
          }
          await syncAfterStreamEnd(epoch);
        }
      }
    },
    [apiClient, handleStreamEvent, pushNotice, syncAfterStreamEnd],
  );

  attachRunningSessionRef.current = attachRunningSession;

  useEffect(() => {
    if (health?.running && health.session_id && !abortControllerRef.current) {
      void attachRunningSessionRef.current?.(health.session_id, lastEventSeqRef.current, activeTaskIdRef.current);
    }
  }, [health?.running, health?.session_id]);

  // 切换会话只取消订阅，后台任务继续执行。切回时从快照游标续订。
  const switchSession = useCallback(
    async (sessionId?: string, highlightEntry?: string | null) => {
      ++sessionEpoch.current;
      setIsLoading(true);
      abortControllerRef.current?.abort();
      abortControllerRef.current = null;
      activeAssistantIdRef.current = null;
      seenEventKeysRef.current.clear();
      setIsStreaming(false);
      setIsStopping(false);
      setNotices([]);
      try {
        const history = sessionId
          ? await apiClient.resumeSession(sessionId)
          : await apiClient.resetDraftSession();
        const [h, sess] = await Promise.all([apiClient.getHealth(), apiClient.listSessions()]);
        lastEventSeqRef.current = history.event_seq ?? 0;
        activeTaskIdRef.current = history.active_task_id ?? null;
        setMessages(history.messages);
        setBranches(history.branches ?? []);
        setCompactionFloor(history.compaction_floor ?? null);
        setHighlightedEntryId(highlightEntry ?? null);
        setHealth(h);
        setSessions(sess);
        setPendingApprovals(h.pending_approvals ?? []);
        setConnectionError(null);
        setViewVersion((version) => version + 1);
        if (!sessionId) {
          setWorkMode("ask");
        }
        await refreshWorkbenchData(h.session_id);
        if (h.running && h.session_id) {
          void attachRunningSession(h.session_id, lastEventSeqRef.current, activeTaskIdRef.current);
        }
      } catch (err) {
        pushNotice("error", err instanceof Error ? err.message : String(err));
        await refreshAll();
      } finally {
        setIsLoading(false);
      }
    },
    [apiClient, attachRunningSession, pushNotice, refreshAll, refreshWorkbenchData],
  );

  const jumpToSessionMessage = useCallback(
    async (sessionId: string, entryId?: string | null) => {
      if (sessionId === health?.session_id) {
        setHighlightedEntryId(entryId ?? null);
        return;
      }
      await switchSession(sessionId, entryId ?? null);
    },
    [health?.session_id, switchSession],
  );

  const updateSessionMeta = useCallback(
    async (sessionId: string, patch: { name?: string; pinned?: boolean; archived?: boolean }) => {
      try {
        const updated = await apiClient.updateSession(sessionId, patch);
        setSessions((prev) => prev.map((item) => (item.id === updated.id ? { ...item, ...updated } : item)));
      } catch (err) {
        pushNotice("error", err instanceof Error ? err.message : String(err));
      }
    },
    [apiClient, pushNotice],
  );

  const renameSession = useCallback(
    async (sessionId: string, name: string) => {
      await updateSessionMeta(sessionId, { name });
    },
    [updateSessionMeta],
  );

  const forkFromMessage = useCallback(
    async (entryId: string, name?: string) => {
      const sid = health?.session_id;
      if (!sid) return;
      try {
        const res = await apiClient.forkSession(sid, entryId, name);
        const sess = await apiClient.listSessions();
        setSessions(sess);
        pushNotice("info", `已创建会话分支「${res.session.name || res.session.id}」，原分支保持不变且未改动磁盘文件。`);
        await switchSession(res.session.id);
      } catch (err) {
        pushNotice("error", err instanceof Error ? err.message : String(err));
      }
    },
    [apiClient, health?.session_id, pushNotice, switchSession],
  );

  const rewindToMessage = useCallback(
    async (entryId: string) => {
      const sid = health?.session_id;
      if (!sid) return;
      try {
        const history = await apiClient.rewindSession(sid, entryId);
        setMessages(history.messages);
        setBranches(history.branches ?? []);
        setCompactionFloor(history.compaction_floor ?? null);
        setViewVersion((v) => v + 1);
        const sess = await apiClient.listSessions();
        setSessions(sess);
        await refreshTelemetry(sid);
        pushNotice("info", "会话指针已回退（原分支已保留，磁盘源码文件未作任何改动）");
      } catch (err) {
        pushNotice("error", err instanceof Error ? err.message : String(err));
      }
    },
    [apiClient, health?.session_id, pushNotice, refreshTelemetry],
  );

  const deleteSession = useCallback(
    async (sessionId: string) => {
      try {
        const res = await apiClient.deleteSession(sessionId);
        if (sessionId === health?.session_id) {
          setMessages(res.messages);
          setBranches(res.branches ?? []);
          setCompactionFloor(res.compaction_floor ?? null);
          setViewVersion((version) => version + 1);
        }
        if (res.checkpoint_notice?.message) {
          pushNotice("info", res.checkpoint_notice.message);
        }
        const [h, sess] = await Promise.all([apiClient.getHealth(), apiClient.listSessions()]);
        setHealth(h);
        setSessions(sess);
        await refreshWorkbenchData(h.session_id);
      } catch (err) {
        pushNotice("error", err instanceof Error ? err.message : String(err));
      }
    },
    [apiClient, health?.session_id, pushNotice, refreshWorkbenchData],
  );

  const clearSession = useCallback(async () => {
    try {
      if (!health?.session_id) return;
      const res = await apiClient.clearChat(health.session_id);
      setMessages(res.messages);
      setBranches([]);
      setCompactionFloor(null);
      setViewVersion((version) => version + 1);
      setSessions((prev) => prev.map((item) => (item.is_active ? { ...item, entries: 0 } : item)));
      await refreshTelemetry(health.session_id);
      pushNotice("info", "已清空当前会话消息");
    } catch (err) {
      pushNotice("error", err instanceof Error ? err.message : String(err));
    }
  }, [apiClient, health?.session_id, pushNotice, refreshTelemetry]);

  const compactSession = useCallback(
    async (instructions?: string) => {
      try {
        if (!health?.session_id) return;
        const res = await apiClient.compactChat(health.session_id, instructions);
        if (res.compacted) {
          pushNotice("info", "上下文压缩完成");
        } else {
          pushNotice("warn", res.reason || "未生成有效摘要，已保留原有上下文缓存");
        }
        await refreshTelemetry(health.session_id);
      } catch (err) {
        pushNotice("error", err instanceof Error ? err.message : String(err));
      }
    },
    [apiClient, health?.session_id, pushNotice, refreshTelemetry],
  );

  const updateConfig = useCallback(
    async (patch: ConfigUpdateRequest) => {
      try {
        const h = await apiClient.updateConfig(patch);
        const tls = await apiClient.listTools();
        setHealth(h);
        setTools(tls);
        pushNotice("info", "运行配置已更新");
      } catch (err) {
        pushNotice("error", err instanceof Error ? err.message : String(err));
      }
    },
    [apiClient, pushNotice],
  );

  const decideApproval = useCallback(
    async (approvalId: string, approved: boolean, reason?: string) => {
      try {
        await apiClient.submitApproval(approvalId, approved, reason);
        setPendingApprovals((prev) => prev.filter((item) => item.approval_id !== approvalId));
      } catch (err) {
        pushNotice("error", err instanceof Error ? err.message : String(err));
        const h = await apiClient.getHealth().catch(() => null);
        if (h) setPendingApprovals(h.pending_approvals ?? []);
      }
    },
    [apiClient, pushNotice],
  );

  const cancelPlan = useCallback(
    async (planId: string) => {
      try {
        const updated = await apiClient.cancelPlan(planId);
        setPlans((prev) => prev.map((p) => (p.plan_id === planId ? updated : p)));
        pushNotice("info", "已取消当前计划");
      } catch (err) {
        pushNotice("error", err instanceof Error ? err.message : String(err));
      }
    },
    [apiClient, pushNotice],
  );

  return {
    api: apiClient,
    health,
    setProfile: (profile) =>
      setHealth(
        (h) =>
          h && {
            ...h,
            profile,
            model_configured: !!profile?.configured,
            model: profile?.model ?? "",
            provider: profile?.provider ?? h.provider,
          },
      ),
    sessions,
    tools,
    messages,
    pendingApprovals,
    plans,
    tasks,
    telemetry,
    taskProgress,
    steers,
    queue,
    branches,
    compactionFloor,
    highlightedEntryId,
    workMode,
    setWorkMode,
    clearHighlight,
    notices,
    isStreaming,
    isStopping,
    isLoading,
    viewVersion,
    connectionError,
    refreshAll,
    refreshWorkbenchData,
    refreshTelemetry,
    sendMessage,
    steerTask,
    enqueueTask,
    reorderQueue,
    cancelQueueItem,
    resumeQueue,
    clearQueue,
    abort,
    createSession: () => switchSession(),
    resumeSession: (sid) => switchSession(sid),
    jumpToSessionMessage,
    renameSession,
    updateSessionMeta,
    forkFromMessage,
    rewindToMessage,
    deleteSession,
    clearSession,
    compactSession,
    updateConfig,
    decideApproval,
    cancelPlan,
    pushNotice,
    dismissNotice,
  };
}
