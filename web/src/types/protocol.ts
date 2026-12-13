export type ApprovalPolicy = "auto" | "safe" | "ask";

export interface HealthResponse {
  status: "ok";
  workspace: string;
  project_id: string;
  writable: boolean;
  session_writable: boolean;
  model_configured: boolean;
  profile: import("./workbench").ModelProfile | null;
  provider: string;
  model: string;
  approval: ApprovalPolicy;
  min_approval: ApprovalPolicy;
  enable_shell: boolean;
  max_turns: number;
  session_id: string | null;
  running: boolean;
  tool_count: number;
  providers: string[];
  running_sessions?: string[];
  pending_approvals?: PendingApproval[];
}

export interface SessionSummary {
  id: string;
  name?: string | null;
  created_at: string;
  entries: number;
  is_active: boolean;
  is_running?: boolean;
}

export interface ToolInfo {
  name: string;
  description: string;
  prompt_snippet: string;
  is_parallel_safe: boolean;
  parameters: Record<string, unknown>;
}

export interface TimelineToolCall {
  id: string;
  name: string;
  args: Record<string, unknown>;
  status: "running" | "completed" | "error";
  result?: string | null;
  partial_result?: string;
  is_error: boolean;
}

export interface TimelineMessage {
  id: string;
  role: "user" | "assistant" | "system";
  content: string;
  reasoning: string;
  tool_calls: TimelineToolCall[];
  model?: string | null;
  stop_reason?: string | null;
  timestamp?: number | null;
}

export interface SessionMessagesResponse {
  session_id: string | null;
  messages: TimelineMessage[];
  event_seq?: number;
}

export interface ConfigUpdateRequest {
  approval?: ApprovalPolicy;
  max_turns?: number;
  enable_shell?: boolean;
}

export interface PendingApproval {
  approval_id: string;
  session_id?: string;
  tool_name: string;
  args: Record<string, unknown>;
  timestamp: number;
}

/** 后端 SSE 标准化事件判别联合类型，新增事件类型只需在此补充即可获得全局类型检查。 */
export type AgentStreamEvent =
  | { type: "agent_start"; timestamp: number; data: { user_input: string } }
  | {
      type: "agent_end";
      timestamp: number;
      data: { final_text: string | null; iterations: number; stop_reason: string };
    }
  | { type: "turn_start"; timestamp: number; data: { iteration: number } }
  | { type: "turn_end"; timestamp: number; data: Record<string, never> }
  | { type: "message_start"; timestamp: number; data: { role: string; content: string } }
  | { type: "message_delta"; timestamp: number; data: { content: string; reasoning: string } }
  | {
      type: "message_end";
      timestamp: number;
      data: {
        role: string;
        content: string;
        reasoning: string;
        model?: string | null;
        stop_reason?: string | null;
      };
    }
  | {
      type: "tool_start";
      timestamp: number;
      data: { tool_call_id: string; tool_name: string; args: Record<string, unknown> };
    }
  | {
      type: "tool_update";
      timestamp: number;
      data: { tool_call_id: string; tool_name: string; partial_result: string };
    }
  | {
      type: "tool_end";
      timestamp: number;
      data: {
        tool_call_id: string;
        tool_name: string;
        result: string;
        is_error: boolean;
        terminate: boolean;
      };
    }
  | {
      type: "approval_required";
      timestamp: number;
      data: { approval_id: string; session_id: string; tool_name: string; args: Record<string, unknown> };
    }
  | {
      type: "approval_resolved";
      timestamp: number;
      data: { approval_id: string; approved: boolean };
    }
  | {
      type: "context_compacted";
      timestamp: number;
      data: { tokens_before: number; tokens_after: number; summarized_count: number };
    }
  | {
      type: "retry_start";
      timestamp: number;
      data: { attempt: number; max_attempts: number; delay_ms: number; error_message: string };
    }
  | {
      type: "retry_end";
      timestamp: number;
      data: { success: boolean; attempt: number; final_error: string | null };
    }
  | { type: "tools_changed"; timestamp: number; data: { action: string; name: string } }
  | { type: "error"; timestamp: number; data: { message: string } };
