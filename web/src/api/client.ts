import type {
  AgentStreamEvent,
  ConfigUpdateRequest,
  HealthResponse,
  SessionMessagesResponse,
  SessionSummary,
  ToolInfo,
} from "../types/protocol";

const API_BASE = "/api";
const AUTH_TOKEN_STORAGE_KEY = "agent_lab_auth_token";

export function getAuthToken(): string {
  try {
    return window.localStorage.getItem(AUTH_TOKEN_STORAGE_KEY) ?? "";
  } catch {
    return "";
  }
}

function getAuthHeaders(): Record<string, string> {
  const token = getAuthToken().trim();
  return token ? { Authorization: `Bearer ${token}` } : {};
}

export function setAuthToken(token: string | null): void {
  try {
    if (token && token.trim()) {
      window.localStorage.setItem(AUTH_TOKEN_STORAGE_KEY, token.trim());
    } else {
      window.localStorage.removeItem(AUTH_TOKEN_STORAGE_KEY);
    }
  } catch {
    // 忽略存储异常
  }
}

export async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...getAuthHeaders(),
      ...(init?.headers ?? {}),
    },
  });
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = (await res.json()) as { detail?: string };
      if (body.detail) detail = body.detail;
    } catch {
      // 忽略非 JSON 错误体
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

async function consumeSseResponse(res: Response, onEvent: (event: AgentStreamEvent) => void): Promise<void> {
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = (await res.json()) as { detail?: string };
      if (body.detail) detail = body.detail;
    } catch {
      // 忽略非 JSON 错误体
    }
    throw new Error(detail);
  }

  if (!res.body) {
    throw new Error("Empty response stream from server.");
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  const flushFrame = (rawFrame: string) => {
    const dataLines: string[] = [];
    for (const line of rawFrame.split(/\r?\n/)) {
      if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trimStart());
      }
    }
    if (dataLines.length === 0) return;
    const jsonStr = dataLines.join("\n");
    try {
      const parsed = JSON.parse(jsonStr) as AgentStreamEvent;
      onEvent(parsed);
    } catch {
      // 忽略格式异常帧，防止单帧中断整个流
    }
  };

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const frames = buffer.split(/\r?\n\r?\n/);
    buffer = frames.pop() ?? "";
    for (const frame of frames) {
      if (frame.trim()) flushFrame(frame);
    }
  }

  if (buffer.trim()) {
    flushFrame(buffer);
  }
}

export function projectClient(projectId?: string) {
  const scope: Record<string, string> = projectId ? { "X-Project-Id": projectId } : {};
  const json = <T>(path: string, init?: RequestInit) => requestJson<T>(path, { ...init, headers: scope });
  return {
    async getHealth() {
      const health = await json<HealthResponse>("/health");
      // Pin the initial project too, even if the backend restarts in another directory.
      if (!scope["X-Project-Id"] && health.project_id) scope["X-Project-Id"] = health.project_id;
      return health;
    },

    listSessions: () => json<SessionSummary[]>("/sessions"),

    createSession: () => json<SessionMessagesResponse>("/sessions", { method: "POST" }),

    resetDraftSession: () => json<SessionMessagesResponse>("/sessions/draft", { method: "POST" }),

    getCurrentMessages: () => json<SessionMessagesResponse>("/sessions/current/messages"),

    resumeSession: (sessionId: string) =>
      json<SessionMessagesResponse>(`/sessions/${encodeURIComponent(sessionId)}/resume`, {
        method: "POST",
      }),

    renameSession: (sessionId: string, name: string) =>
      json<SessionSummary>(`/sessions/${encodeURIComponent(sessionId)}`, {
        method: "PATCH",
        body: JSON.stringify({ name }),
      }),

    deleteSession: (sessionId: string) =>
      json<SessionMessagesResponse>(`/sessions/${encodeURIComponent(sessionId)}`, {
        method: "DELETE",
      }),

    listTools: () => json<ToolInfo[]>("/tools"),

    updateConfig: (patch: ConfigUpdateRequest) =>
      json<HealthResponse>("/config", {
        method: "PATCH",
        body: JSON.stringify(patch),
      }),

    abortChat: (sessionId?: string) => {
      const qs = sessionId ? `?session_id=${encodeURIComponent(sessionId)}` : "";
      return json<{ status: string; running: boolean }>(`/chat/abort${qs}`, {
        method: "POST",
      });
    },

    clearChat: (sid: string) =>
      json<SessionMessagesResponse>("/chat/clear?session_id=" + encodeURIComponent(sid), { method: "POST" }),

    compactChat: (sid: string, instructions?: string) =>
      json<{ status: string }>("/chat/compact?session_id=" + encodeURIComponent(sid), {
        method: "POST",
        body: JSON.stringify({ instructions: instructions || null }),
      }),

    submitApproval: (approvalId: string, approved: boolean) =>
      json<{ status: string }>(`/approvals/${encodeURIComponent(approvalId)}`, {
        method: "POST",
        body: JSON.stringify({ approved }),
      }),

    /**
     * 发起对话并通过标准 SSE 增量解析后端事件流。
     */
    async streamChat(
      message: string,
      onEvent: (event: AgentStreamEvent) => void,
      signal?: AbortSignal,
      sessionId?: string,
      version?: string,
    ): Promise<void> {
      const res = await fetch(`${API_BASE}/chat/stream`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "text/event-stream",
          ...getAuthHeaders(),
          ...scope,
        },
        body: JSON.stringify({ message, session_id: sessionId, draft: !sessionId, model_version: version }),
        signal,
      });
      await consumeSseResponse(res, onEvent);
    },

    /**
     * 断线重连或切回正在运行的会话时，订阅指定会话的实时 SSE 事件流。
     */
    async subscribeSessionEvents(
      sessionId: string,
      onEvent: (event: AgentStreamEvent) => void,
      signal?: AbortSignal,
      afterSeq = 0,
    ): Promise<void> {
      const qs = afterSeq > 0 ? `?after_seq=${afterSeq}` : "";
      const res = await fetch(`${API_BASE}/sessions/${encodeURIComponent(sessionId)}/events${qs}`, {
        method: "GET",
        headers: { Accept: "text/event-stream", ...getAuthHeaders(), ...scope },
        signal,
      });
      await consumeSseResponse(res, onEvent);
    },
  };
}
