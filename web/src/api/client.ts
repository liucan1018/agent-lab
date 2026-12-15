import type {
  AgentStreamEvent,
  CheckpointStorageInfo,
  CompactResponse,
  ConfigUpdateRequest,
  ContextFileRef,
  FilePreviewResponse,
  FileTreeResponse,
  HealthResponse,
  PlanVersion,
  RevertExecuteResponse,
  RevertPreflightResponse,
  RewindPreviewResponse,
  SessionBranchLeaf,
  SessionExportResponse,
  SessionForkResponse,
  SessionMessagesResponse,
  SessionQueueState,
  SessionSearchResponse,
  SessionSummary,
  SessionTelemetry,
  SteerRecord,
  TaskDiffResponse,
  TaskRecord,
  ToolInfo,
  WorkMode,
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
    // 浏览器可能禁用本地存储。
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
      // 错误响应没有 JSON 正文时沿用 HTTP 状态信息。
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
      // 代理可能返回纯文本错误页，此时保留 HTTP 状态。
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
      // 单帧解析或处理失败时继续接收后续事件。
    }
  };

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    // 网络分块可能截断一个汉字或一帧事件，分别由流式解码器和缓冲区保留残片。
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
      // 固定首次连接的项目，防止服务重启后请求落到其他工作区。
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

    updateSession: (sessionId: string, patch: { name?: string; pinned?: boolean; archived?: boolean }) =>
      json<SessionSummary>(`/sessions/${encodeURIComponent(sessionId)}`, {
        method: "PATCH",
        body: JSON.stringify(patch),
      }),

    searchSessions: (query: string, scope: "active" | "archived" | "all" = "active", limit = 50) => {
      const params = new URLSearchParams({ q: query, scope, limit: String(limit) });
      return json<SessionSearchResponse>(`/sessions/search?${params.toString()}`);
    },

    exportSession: (
      sessionId: string,
      opts: { includeReasoning?: boolean; includeToolOutputs?: boolean; includeAttachments?: boolean } = {},
    ) =>
      json<SessionExportResponse>(`/sessions/${encodeURIComponent(sessionId)}/export`, {
        method: "POST",
        body: JSON.stringify({
          include_reasoning: Boolean(opts.includeReasoning),
          include_tool_outputs: Boolean(opts.includeToolOutputs),
          include_attachments: Boolean(opts.includeAttachments),
        }),
      }),

    forkSession: (sessionId: string, entryId: string, name?: string) =>
      json<SessionForkResponse>(`/sessions/${encodeURIComponent(sessionId)}/fork`, {
        method: "POST",
        body: JSON.stringify({ entry_id: entryId, name: name || null }),
      }),

    previewRewind: (sessionId: string, entryId: string) =>
      json<RewindPreviewResponse>(`/sessions/${encodeURIComponent(sessionId)}/rewind/preview`, {
        method: "POST",
        body: JSON.stringify({ entry_id: entryId }),
      }),

    rewindSession: (sessionId: string, entryId: string) =>
      json<SessionMessagesResponse>(`/sessions/${encodeURIComponent(sessionId)}/rewind`, {
        method: "POST",
        body: JSON.stringify({ entry_id: entryId }),
      }),

    listBranches: (sessionId: string) =>
      json<SessionBranchLeaf[]>(`/sessions/${encodeURIComponent(sessionId)}/branches`),

    getSessionTelemetry: (sessionId: string) =>
      json<SessionTelemetry>(`/sessions/${encodeURIComponent(sessionId)}/telemetry`),

    steerSession: (sessionId: string, message: string, clientRequestId?: string) =>
      json<SteerRecord>(`/sessions/${encodeURIComponent(sessionId)}/steer`, {
        method: "POST",
        body: JSON.stringify({ message, client_request_id: clientRequestId ?? null }),
      }),

    getSessionQueue: (sessionId: string) =>
      json<SessionQueueState>(`/sessions/${encodeURIComponent(sessionId)}/queue`),

    enqueueSessionTask: (
      sessionId: string,
      message: string,
      opts?: { mode?: WorkMode; contextRefs?: ContextFileRef[]; clientRequestId?: string },
    ) =>
      json<SessionQueueState>(`/sessions/${encodeURIComponent(sessionId)}/queue`, {
        method: "POST",
        body: JSON.stringify({
          message,
          mode: opts?.mode ?? null,
          context_refs: opts?.contextRefs ?? [],
          client_request_id: opts?.clientRequestId ?? null,
        }),
      }),

    reorderSessionQueue: (sessionId: string, queueIds: string[]) =>
      json<SessionQueueState>(`/sessions/${encodeURIComponent(sessionId)}/queue/reorder`, {
        method: "PATCH",
        body: JSON.stringify({ queue_ids: queueIds }),
      }),

    cancelSessionQueueItem: (sessionId: string, queueId: string) =>
      json<SessionQueueState>(`/sessions/${encodeURIComponent(sessionId)}/queue/${encodeURIComponent(queueId)}`, {
        method: "DELETE",
      }),

    resumeSessionQueue: (sessionId: string) =>
      json<SessionQueueState>(`/sessions/${encodeURIComponent(sessionId)}/queue/resume`, {
        method: "POST",
      }),

    clearSessionQueue: (sessionId: string) =>
      json<SessionQueueState>(`/sessions/${encodeURIComponent(sessionId)}/queue/clear`, {
        method: "POST",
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
      json<CompactResponse>("/chat/compact?session_id=" + encodeURIComponent(sid), {
        method: "POST",
        body: JSON.stringify({ instructions: instructions || null }),
      }),

    submitApproval: (approvalId: string, approved: boolean, reason?: string) =>
      json<{ status: string; expired?: boolean; reason?: string | null }>(
        `/approvals/${encodeURIComponent(approvalId)}`,
        {
          method: "POST",
          body: JSON.stringify({ approved, reason: reason || null }),
        },
      ),

    getFileTree: (path = ".", query = "", showHidden = false) => {
      const params = new URLSearchParams({ path });
      if (query.trim()) params.set("query", query.trim());
      if (showHidden) params.set("show_hidden", "true");
      return json<FileTreeResponse>(`/files/tree?${params.toString()}`);
    },

    previewFile: (path: string, startLine = 1, endLine?: number) => {
      const params = new URLSearchParams({ path, start_line: String(startLine) });
      if (endLine !== undefined) params.set("end_line", String(endLine));
      return json<FilePreviewResponse>(`/files/preview?${params.toString()}`);
    },

    listPlans: (sessionId?: string) => {
      const qs = sessionId ? `?session_id=${encodeURIComponent(sessionId)}` : "";
      return json<PlanVersion[]>(`/plans${qs}`);
    },

    confirmPlan: (planId: string, version: number, acknowledgeChanges = false) =>
      json<PlanVersion>(`/plans/${encodeURIComponent(planId)}/confirm`, {
        method: "POST",
        body: JSON.stringify({ version, acknowledge_changes: acknowledgeChanges }),
      }),

    cancelPlan: (planId: string) =>
      json<PlanVersion>(`/plans/${encodeURIComponent(planId)}/cancel`, { method: "POST" }),

    listTasks: (sessionId?: string) => {
      const qs = sessionId ? `?session_id=${encodeURIComponent(sessionId)}` : "";
      return json<TaskRecord[]>(`/tasks${qs}`);
    },

    getTask: (taskId: string) => json<TaskRecord>(`/tasks/${encodeURIComponent(taskId)}`),

    getTaskDiff: (taskId: string, path: string, offset = 0, limit = 400) => {
      const params = new URLSearchParams({ path, offset: String(offset), limit: String(limit) });
      return json<TaskDiffResponse>(`/tasks/${encodeURIComponent(taskId)}/diff?${params.toString()}`);
    },

    keepTaskChanges: (taskId: string, paths?: string[]) =>
      json<TaskRecord>(`/tasks/${encodeURIComponent(taskId)}/keep`, {
        method: "POST",
        body: JSON.stringify({ paths: paths ?? null }),
      }),

    preflightRevert: (taskId: string, paths?: string[]) =>
      json<RevertPreflightResponse>(`/tasks/${encodeURIComponent(taskId)}/revert/preflight`, {
        method: "POST",
        body: JSON.stringify({ paths: paths ?? null }),
      }),

    executeRevert: (
      taskId: string,
      opts: {
        paths?: string[];
        allowPartial?: boolean;
        confirmDeleteNew?: boolean;
        expectedFingerprints?: Record<string, string | null>;
      } = {},
    ) =>
      json<RevertExecuteResponse>(`/tasks/${encodeURIComponent(taskId)}/revert`, {
        method: "POST",
        body: JSON.stringify({
          paths: opts.paths ?? null,
          allow_partial: Boolean(opts.allowPartial),
          confirm_delete_new: opts.confirmDeleteNew ?? true,
          expected_fingerprints: opts.expectedFingerprints ?? null,
        }),
      }),

    getCheckpointStorage: () => json<CheckpointStorageInfo>("/checkpoints/storage"),

    cleanupCheckpoints: (onlyExpired = true) =>
      json<{ removed: string[]; skipped_protected: string[]; storage: CheckpointStorageInfo }>("/checkpoints/cleanup", {
        method: "POST",
        body: JSON.stringify({ only_expired: onlyExpired }),
      }),

    async streamChat(
      message: string,
      onEvent: (event: AgentStreamEvent) => void,
      signal?: AbortSignal,
      sessionId?: string,
      version?: string,
      opts?: {
        mode?: WorkMode;
        planId?: string;
        planVersion?: number;
        acknowledgePlanChanges?: boolean;
        clientRequestId?: string;
        contextRefs?: ContextFileRef[];
      },
    ): Promise<void> {
      const res = await fetch(`${API_BASE}/chat/stream`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "text/event-stream",
          ...getAuthHeaders(),
          ...scope,
        },
        body: JSON.stringify({
          message,
          session_id: sessionId,
          draft: !sessionId,
          model_version: version,
          mode: opts?.mode,
          plan_id: opts?.planId,
          plan_version: opts?.planVersion,
          acknowledge_plan_changes: Boolean(opts?.acknowledgePlanChanges),
          client_request_id: opts?.clientRequestId,
          context_refs: opts?.contextRefs ?? [],
        }),
        signal,
      });
      await consumeSseResponse(res, onEvent);
    },

    /** 从已收到的事件序号继续订阅，避免重连时重复创建任务。 */
    async subscribeSessionEvents(
      sessionId: string,
      onEvent: (event: AgentStreamEvent) => void,
      signal?: AbortSignal,
      afterSeq = 0,
      taskId?: string | null,
    ): Promise<void> {
      const params = new URLSearchParams();
      if (afterSeq > 0) params.set("after_seq", String(afterSeq));
      if (taskId) params.set("task_id", taskId);
      const qs = params.toString() ? `?${params.toString()}` : "";
      const res = await fetch(`${API_BASE}/sessions/${encodeURIComponent(sessionId)}/events${qs}`, {
        method: "GET",
        headers: { Accept: "text/event-stream", ...getAuthHeaders(), ...scope },
        signal,
      });
      await consumeSseResponse(res, onEvent);
    },
  };
}
