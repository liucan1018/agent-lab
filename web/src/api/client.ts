import type {
  AgentStreamEvent,
  ConfigUpdateRequest,
  HealthResponse,
  SessionMessagesResponse,
  SessionSummary,
  ToolInfo,
} from "../types/protocol";

const API_BASE = "/api";

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
    ...init,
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

export const apiClient = {
  getHealth: () => requestJson<HealthResponse>("/health"),

  listSessions: () => requestJson<SessionSummary[]>("/sessions"),

  createSession: () => requestJson<SessionMessagesResponse>("/sessions", { method: "POST" }),

  getCurrentMessages: () => requestJson<SessionMessagesResponse>("/sessions/current/messages"),

  resumeSession: (sessionId: string) =>
    requestJson<SessionMessagesResponse>(`/sessions/${encodeURIComponent(sessionId)}/resume`, {
      method: "POST",
    }),

  deleteSession: (sessionId: string) =>
    requestJson<SessionMessagesResponse>(`/sessions/${encodeURIComponent(sessionId)}`, {
      method: "DELETE",
    }),

  listTools: () => requestJson<ToolInfo[]>("/tools"),

  updateConfig: (patch: ConfigUpdateRequest) =>
    requestJson<HealthResponse>("/config", {
      method: "PATCH",
      body: JSON.stringify(patch),
    }),

  abortChat: () => requestJson<{ status: string; running: boolean }>("/chat/abort", { method: "POST" }),

  clearChat: () => requestJson<SessionMessagesResponse>("/chat/clear", { method: "POST" }),

  compactChat: (instructions?: string) =>
    requestJson<{ status: string }>("/chat/compact", {
      method: "POST",
      body: JSON.stringify({ instructions: instructions || null }),
    }),

  submitApproval: (approvalId: string, approved: boolean) =>
    requestJson<{ status: string }>(`/approvals/${encodeURIComponent(approvalId)}`, {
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
  ): Promise<void> {
    const res = await fetch(`${API_BASE}/chat/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
      body: JSON.stringify({ message }),
      signal,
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
  },
};
