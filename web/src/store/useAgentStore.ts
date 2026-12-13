import { useCallback, useEffect, useRef, useState } from "react";
import { projectClient } from "../api/client";
import type { ModelProfile, Snapshot } from "../types/workbench";
import type {
  AgentStreamEvent,
  ConfigUpdateRequest,
  HealthResponse,
  PendingApproval,
  SessionSummary,
  TimelineMessage,
  ToolInfo,
} from "../types/protocol";

export interface StatusNotice {
  id: string;
  level: "info" | "warn" | "error";
  text: string;
}

export interface AgentStore {
  health: HealthResponse | null;
  sessions: SessionSummary[];
  tools: ToolInfo[];
  messages: TimelineMessage[];
  pendingApprovals: PendingApproval[];
  notices: StatusNotice[];
  isStreaming: boolean;
  isLoading: boolean;
  viewVersion: number;
  connectionError: string | null;
  setProfile: (profile: ModelProfile | null) => void;
  refreshAll: () => Promise<void>;
  sendMessage: (text: string, rejected: () => void) => Promise<void>;
  abort: () => Promise<void>;
  createSession: () => Promise<void>;
  resumeSession: (sessionId: string) => Promise<void>;
  renameSession: (sessionId: string, name: string) => Promise<void>;
  deleteSession: (sessionId: string) => Promise<void>;
  clearSession: () => Promise<void>;
  compactSession: (instructions?: string) => Promise<void>;
  updateConfig: (patch: ConfigUpdateRequest) => Promise<void>;
  decideApproval: (approvalId: string, approved: boolean) => Promise<void>;
  dismissNotice: (id: string) => void;
}

function makeId(prefix: string): string {
  return `${prefix}-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
}

export function useAgentStore(initial?: Snapshot): AgentStore {
  // A project switch remounts this hook. Old callbacks keep the original HTTP scope.
  const [apiClient] = useState(() => projectClient(initial?.health.project_id));
  const [health, setHealth] = useState<HealthResponse | null>(initial?.health ?? null);
  const [sessions, setSessions] = useState<SessionSummary[]>(initial?.sessions ?? []);
  const [tools, setTools] = useState<ToolInfo[]>(initial?.tools ?? []);
  const [messages, setMessages] = useState<TimelineMessage[]>(initial?.history.messages ?? []);
  const [pendingApprovals, setPendingApprovals] = useState<PendingApproval[]>(
    initial?.health.pending_approvals ?? [],
  );
  const [notices, setNotices] = useState<StatusNotice[]>([]);
  const [isStreaming, setIsStreaming] = useState(false);
  const [isLoading, setIsLoading] = useState(!initial);
  const [viewVersion, setViewVersion] = useState(0);
  const [connectionError, setConnectionError] = useState<string | null>(null);

  const sessionEpoch = useRef(0);
  const abortControllerRef = useRef<AbortController | null>(null);
  const activeAssistantIdRef = useRef<string | null>(null);
  const lastEventSeqRef = useRef<number>(initial?.history.event_seq ?? 0);

  const pushNotice = useCallback((level: StatusNotice["level"], text: string) => {
    const id = makeId("notice");
    setNotices((prev) => [...prev.slice(-4), { id, level, text }]);
  }, []);

  const dismissNotice = useCallback((id: string) => {
    setNotices((prev) => prev.filter((n) => n.id !== id));
  }, []);

  useEffect(() => {
    const notice = notices.find((n) => n.level === "info");
    if (!notice) return;
    const timer = window.setTimeout(() => dismissNotice(notice.id), 4000);
    return () => window.clearTimeout(timer);
  }, [notices, dismissNotice]);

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
      lastEventSeqRef.current = history.event_seq ?? 0;
      setPendingApprovals(h.pending_approvals ?? []);
      setConnectionError(null);
    } catch (err) {
      setConnectionError(err instanceof Error ? err.message : String(err));
    } finally {
      setIsLoading(false);
    }
  }, []);

  useEffect(() => {
    if (!initial) void refreshAll();
    return () => {
      abortControllerRef.current?.abort();
      abortControllerRef.current = null;
    };
  }, [refreshAll, initial]);

  useEffect(() => {
    // A pending probe or a task in another session may finish while this view stays open.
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
        /* A failed status poll must not replace the current view. */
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
      switch (event.type) {
        case "agent_start": {
          // 若是从空白新对话草稿态首次发消息，立即同步侧边栏会话列表与当前会话 ID
          const source = abortControllerRef.current;
          void Promise.all([apiClient.getHealth(), apiClient.listSessions()])
            .then(([h, sess]) => {
              if (source !== abortControllerRef.current) return;
              setHealth(h);
              setSessions(sess);
            })
            .catch(() => {
              // 忽略静默刷新失败
            });
          break;
        }
        case "turn_start": {
          // 新的推理轮次开启新的助手消息卡片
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
        case "approval_required": {
          setPendingApprovals((prev) => {
            if (prev.some((item) => item.approval_id === event.data.approval_id)) {
              return prev;
            }
            return [
              ...prev,
              {
                session_id: event.data.session_id,
                approval_id: event.data.approval_id,
                tool_name: event.data.tool_name,
                args: event.data.args,
                timestamp: event.timestamp,
              },
            ];
          });
          break;
        }
        case "approval_resolved": {
          setPendingApprovals((prev) => prev.filter((item) => item.approval_id !== event.data.approval_id));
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
          if (event.data.stop_reason === "cancelled") {
            pushNotice("warn", "已中止当前轮次");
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
    [ensureAssistantMessage, pushNotice],
  );

  const sendMessage = useCallback(
    async (text: string, rejected: () => void) => {
      const trimmed = text.trim();
      if (!trimmed || isStreaming || isLoading || abortControllerRef.current) return;

      const epoch = ++sessionEpoch.current;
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
          // 同步最新会话条目数与健康状态
          try {
            const [h, sess] = await Promise.all([apiClient.getHealth(), apiClient.listSessions()]);
            if (epoch !== sessionEpoch.current) return;
            setHealth(h);
            setSessions(sess);
          } catch {
            // 忽略静默刷新失败
          }
        }
      }
    },
    [handleStreamEvent, health?.profile?.version, health?.session_id, isLoading, isStreaming, pushNotice],
  );

  const abort = useCallback(async () => {
    const source = abortControllerRef.current;
    try {
      await apiClient.abortChat(health?.session_id ?? undefined);
    } catch {
      // 忽略网络错误，直接中断前端流
    }
    source?.abort();
  }, [health?.session_id]);

  const attachRunningSession = useCallback(
    async (sessionId: string, afterSeq = 0) => {
      const epoch = ++sessionEpoch.current;
      abortControllerRef.current?.abort();
      const controller = new AbortController();
      abortControllerRef.current = controller;
      activeAssistantIdRef.current = null;
      setIsStreaming(true);
      try {
        await apiClient.subscribeSessionEvents(
          sessionId,
          (event) => {
            if (abortControllerRef.current === controller) handleStreamEvent(event);
          },
          controller.signal,
          afterSeq,
        );
      } catch (err) {
        if ((err as Error).name !== "AbortError") {
          pushNotice("error", err instanceof Error ? err.message : String(err));
        }
      } finally {
        if (abortControllerRef.current === controller) {
          abortControllerRef.current = null;
          activeAssistantIdRef.current = null;
          setIsStreaming(false);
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
            lastEventSeqRef.current = history.event_seq ?? 0;
            setPendingApprovals(h.pending_approvals ?? []);
          } catch {
            // 忽略静默刷新失败
          }
        }
      }
    },
    [handleStreamEvent, pushNotice],
  );

  const attachRunningSessionRef = useRef<((sessionId: string, afterSeq?: number) => Promise<void>) | null>(
    null,
  );
  attachRunningSessionRef.current = attachRunningSession;

  useEffect(() => {
    if (health?.running && health.session_id && !abortControllerRef.current) {
      void attachRunningSessionRef.current?.(health.session_id, lastEventSeqRef.current);
    }
  }, [health?.running, health?.session_id]);

  // 切换视图时只退订当前 SSE。后台任务继续运行，切回时从已持久化的序号续接。
  const switchSession = useCallback(
    async (sessionId?: string) => {
      ++sessionEpoch.current;
      setIsLoading(true);
      abortControllerRef.current?.abort();
      abortControllerRef.current = null;
      activeAssistantIdRef.current = null;
      setIsStreaming(false);
      setNotices([]);
      try {
        const history = sessionId
          ? await apiClient.resumeSession(sessionId)
          : await apiClient.resetDraftSession();
        const [h, sess] = await Promise.all([apiClient.getHealth(), apiClient.listSessions()]);
        lastEventSeqRef.current = history.event_seq ?? 0;
        setMessages(history.messages);
        setHealth(h);
        setSessions(sess);
        setPendingApprovals(h.pending_approvals ?? []);
        setConnectionError(null);
        setViewVersion((version) => version + 1);
        if (h.running && h.session_id) {
          void attachRunningSession(h.session_id, lastEventSeqRef.current);
        }
      } catch (err) {
        pushNotice("error", err instanceof Error ? err.message : String(err));
        await refreshAll();
      } finally {
        setIsLoading(false);
      }
    },
    [attachRunningSession, pushNotice, refreshAll],
  );

  const renameSession = useCallback(
    async (sessionId: string, name: string) => {
      try {
        const updated = await apiClient.renameSession(sessionId, name);
        setSessions((prev) =>
          prev.map((item) => (item.id === updated.id ? { ...item, name: updated.name } : item)),
        );
      } catch (err) {
        pushNotice("error", err instanceof Error ? err.message : String(err));
      }
    },
    [pushNotice],
  );

  const deleteSession = useCallback(
    async (sessionId: string) => {
      try {
        const res = await apiClient.deleteSession(sessionId);
        if (sessionId === health?.session_id) {
          setMessages(res.messages);
          setViewVersion((version) => version + 1);
        }
        const [h, sess] = await Promise.all([apiClient.getHealth(), apiClient.listSessions()]);
        setHealth(h);
        setSessions(sess);
      } catch (err) {
        pushNotice("error", err instanceof Error ? err.message : String(err));
      }
    },
    [health?.session_id, pushNotice],
  );

  const clearSession = useCallback(async () => {
    try {
      if (!health?.session_id) return;
      const res = await apiClient.clearChat(health.session_id);
      setMessages(res.messages);
      setViewVersion((version) => version + 1);
      setSessions((prev) => prev.map((item) => (item.is_active ? { ...item, entries: 0 } : item)));
      pushNotice("info", "已清空当前会话消息");
    } catch (err) {
      pushNotice("error", err instanceof Error ? err.message : String(err));
    }
  }, [pushNotice, health?.session_id]);

  const compactSession = useCallback(
    async (instructions?: string) => {
      try {
        if (!health?.session_id) return;
        await apiClient.compactChat(health.session_id, instructions);
        pushNotice("info", "上下文压缩完成");
      } catch (err) {
        pushNotice("error", err instanceof Error ? err.message : String(err));
      }
    },
    [pushNotice, health?.session_id],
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
    [pushNotice],
  );

  const decideApproval = useCallback(
    async (approvalId: string, approved: boolean) => {
      try {
        await apiClient.submitApproval(approvalId, approved);
        setPendingApprovals((prev) => prev.filter((item) => item.approval_id !== approvalId));
      } catch (err) {
        pushNotice("error", err instanceof Error ? err.message : String(err));
      }
    },
    [pushNotice],
  );

  return {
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
    notices,
    isStreaming,
    isLoading,
    viewVersion,
    connectionError,
    refreshAll,
    sendMessage,
    abort,
    createSession: () => switchSession(),
    resumeSession: switchSession,
    renameSession,
    deleteSession,
    clearSession,
    compactSession,
    updateConfig,
    decideApproval,
    dismissNotice,
  };
}
