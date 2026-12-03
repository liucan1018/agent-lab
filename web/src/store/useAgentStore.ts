import { useCallback, useEffect, useRef, useState } from "react";
import { apiClient } from "../api/client";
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
  connectionError: string | null;
  refreshAll: () => Promise<void>;
  sendMessage: (text: string) => Promise<void>;
  abort: () => Promise<void>;
  createSession: () => Promise<void>;
  resumeSession: (sessionId: string) => Promise<void>;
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

export function useAgentStore(): AgentStore {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [tools, setTools] = useState<ToolInfo[]>([]);
  const [messages, setMessages] = useState<TimelineMessage[]>([]);
  const [pendingApprovals, setPendingApprovals] = useState<PendingApproval[]>([]);
  const [notices, setNotices] = useState<StatusNotice[]>([]);
  const [isStreaming, setIsStreaming] = useState(false);
  const [isLoading, setIsLoading] = useState(true);
  const [connectionError, setConnectionError] = useState<string | null>(null);

  const abortControllerRef = useRef<AbortController | null>(null);
  const activeAssistantIdRef = useRef<string | null>(null);

  const pushNotice = useCallback((level: StatusNotice["level"], text: string) => {
    const id = makeId("notice");
    setNotices((prev) => [...prev.slice(-4), { id, level, text }]);
  }, []);

  const dismissNotice = useCallback((id: string) => {
    setNotices((prev) => prev.filter((n) => n.id !== id));
  }, []);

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
      setConnectionError(null);
    } catch (err) {
      setConnectionError(err instanceof Error ? err.message : String(err));
    } finally {
      setIsLoading(false);
    }
  }, []);

  useEffect(() => {
    void refreshAll();
  }, [refreshAll]);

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
                      stop_reason: event.data.stop_reason ?? m.stop_reason,
                    }
                  : m,
              ),
            );
          }
          break;
        }
        case "tool_start": {
          const targetId = ensureAssistantMessage();
          setMessages((prev) =>
            prev.map((m) => {
              if (m.id !== targetId) return m;
              const exists = m.tool_calls.some((tc) => tc.id === event.data.tool_call_id);
              if (exists) return m;
              return {
                ...m,
                tool_calls: [
                  ...m.tool_calls,
                  {
                    id: event.data.tool_call_id,
                    name: event.data.tool_name,
                    args: event.data.args,
                    status: "running",
                    is_error: false,
                  },
                ],
              };
            }),
          );
          break;
        }
        case "tool_update": {
          setMessages((prev) =>
            prev.map((m) => ({
              ...m,
              tool_calls: m.tool_calls.map((tc) =>
                tc.id === event.data.tool_call_id
                  ? { ...tc, partial_result: event.data.partial_result }
                  : tc,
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
          setPendingApprovals((prev) => [
            ...prev,
            {
              approval_id: event.data.approval_id,
              tool_name: event.data.tool_name,
              args: event.data.args,
              timestamp: event.timestamp,
            },
          ]);
          break;
        }
        case "approval_resolved": {
          setPendingApprovals((prev) =>
            prev.filter((item) => item.approval_id !== event.data.approval_id),
          );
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
    async (text: string) => {
      const trimmed = text.trim();
      if (!trimmed || isStreaming) return;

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
        await apiClient.streamChat(trimmed, handleStreamEvent, controller.signal);
      } catch (err) {
        if ((err as Error).name !== "AbortError") {
          pushNotice("error", err instanceof Error ? err.message : String(err));
        }
      } finally {
        abortControllerRef.current = null;
        activeAssistantIdRef.current = null;
        setPendingApprovals([]);
        setIsStreaming(false);
        // 同步最新会话条目数与健康状态
        try {
          const [h, sess] = await Promise.all([apiClient.getHealth(), apiClient.listSessions()]);
          setHealth(h);
          setSessions(sess);
        } catch {
          // 忽略静默刷新失败
        }
      }
    },
    [handleStreamEvent, isStreaming, pushNotice],
  );

  const abort = useCallback(async () => {
    try {
      await apiClient.abortChat();
    } catch {
      // 忽略网络错误，直接中断前端流
    }
    abortControllerRef.current?.abort();
  }, []);

  const createSession = useCallback(async () => {
    try {
      const res = await apiClient.createSession();
      setMessages(res.messages);
      const [h, sess] = await Promise.all([apiClient.getHealth(), apiClient.listSessions()]);
      setHealth(h);
      setSessions(sess);
      pushNotice("info", `已新建会话 ${res.session_id.slice(0, 15)}`);
    } catch (err) {
      pushNotice("error", err instanceof Error ? err.message : String(err));
    }
  }, [pushNotice]);

  const resumeSession = useCallback(
    async (sessionId: string) => {
      try {
        const res = await apiClient.resumeSession(sessionId);
        setMessages(res.messages);
        const [h, sess] = await Promise.all([apiClient.getHealth(), apiClient.listSessions()]);
        setHealth(h);
        setSessions(sess);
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
        setMessages(res.messages);
        const [h, sess] = await Promise.all([apiClient.getHealth(), apiClient.listSessions()]);
        setHealth(h);
        setSessions(sess);
      } catch (err) {
        pushNotice("error", err instanceof Error ? err.message : String(err));
      }
    },
    [pushNotice],
  );

  const clearSession = useCallback(async () => {
    try {
      const res = await apiClient.clearChat();
      setMessages(res.messages);
      pushNotice("info", "已清空当前会话消息");
    } catch (err) {
      pushNotice("error", err instanceof Error ? err.message : String(err));
    }
  }, [pushNotice]);

  const compactSession = useCallback(
    async (instructions?: string) => {
      try {
        await apiClient.compactChat(instructions);
        pushNotice("info", "上下文压缩完成");
      } catch (err) {
        pushNotice("error", err instanceof Error ? err.message : String(err));
      }
    },
    [pushNotice],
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
    sessions,
    tools,
    messages,
    pendingApprovals,
    notices,
    isStreaming,
    isLoading,
    connectionError,
    refreshAll,
    sendMessage,
    abort,
    createSession,
    resumeSession,
    deleteSession,
    clearSession,
    compactSession,
    updateConfig,
    decideApproval,
    dismissNotice,
  };
}
