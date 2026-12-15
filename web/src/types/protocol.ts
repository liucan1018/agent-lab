export type ApprovalPolicy = "auto" | "safe" | "ask";
export type WorkMode = "ask" | "plan" | "agent";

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
  pinned?: boolean;
  archived?: boolean;
  manual_title?: boolean;
  updated_at?: string | null;
  compaction_floor?: string | null;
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
  entry_id?: string | null;
  branch_entry_id?: string | null;
  role: "user" | "assistant" | "system";
  content: string;
  reasoning: string;
  tool_calls: TimelineToolCall[];
  model?: string | null;
  stop_reason?: string | null;
  timestamp?: number | null;
  can_branch?: boolean;
  can_rewind?: boolean;
  before_compaction_floor?: boolean;
}

export interface SessionBranchLeaf {
  leaf_id: string;
  is_current: boolean;
  message_count: number;
  last_role: string;
  preview: string;
  timestamp?: number | null;
}

export interface SessionMessagesResponse {
  session_id: string | null;
  messages: TimelineMessage[];
  event_seq?: number;
  active_task_id?: string | null;
  compaction_floor?: string | null;
  branches?: SessionBranchLeaf[];
  checkpoint_notice?: { related_tasks: number; retention_days: number; message: string } | null;
}

export interface ContextFileRef {
  path: string;
  start_line?: number;
  end_line?: number;
  sha256?: string | null;
  size?: number;
}

export interface ConfigUpdateRequest {
  approval?: ApprovalPolicy;
  max_turns?: number;
  enable_shell?: boolean;
}

export interface PendingApproval {
  approval_id: string;
  session_id?: string;
  task_id?: string | null;
  project_id?: string;
  tool_name: string;
  args: Record<string, unknown>;
  relative_path?: string | null;
  operation_type?: "create" | "modify" | "command" | "other";
  preview_diff?: string | null;
  full_content_preview?: string | null;
  impact_note?: string | null;
  file_sha256_before?: string | null;
  args_hash?: string | null;
  timestamp: number;
}

export interface WorkspaceFileEntry {
  name: string;
  path: string;
  kind: "dir" | "file";
  size: number;
  sensitive: boolean;
}

export interface FileTreeResponse {
  path: string;
  query?: string;
  entries: WorkspaceFileEntry[];
  empty: boolean;
  truncated: boolean;
}

export interface FilePreviewResponse {
  path: string;
  size: number;
  sha256: string | null;
  is_binary: boolean;
  sensitive: boolean;
  total_lines: number;
  start_line: number;
  end_line: number;
  truncated: boolean;
  reason: string;
  lines: { line: number; text: string }[];
}

export interface PlanVersion {
  plan_id: string;
  version: number;
  latest_version: number;
  is_latest: boolean;
  project_id: string;
  session_id: string;
  task_id: string;
  raw_content: string;
  goal: string;
  constraints: string[];
  files: string[];
  steps: string[];
  risks: string[];
  verification: string[];
  open_questions: string[];
  file_baselines: Record<string, string | null>;
  changed_files: string[];
  stale: boolean;
  status: "draft" | "confirmed" | "superseded" | "cancelled";
  created_at: number;
}

export interface TaskFileChange {
  path: string;
  existed_before: boolean;
  before_sha256: string | null;
  after_sha256: string | null;
  before_size: number;
  after_size: number;
  write_count: number;
  additions: number;
  deletions: number;
  status: "created" | "modified" | "unchanged" | "reverted" | "kept";
  has_conflict: boolean;
  current_exists: boolean;
  reverted_at?: number | null;
  kept_at?: number | null;
}

export interface TaskVerification {
  id: string;
  command: string;
  status: "passed" | "failed" | "rejected" | "aborted" | "not_run";
  tool_call_id?: string | null;
  duration_ms?: number | null;
  exit_code?: number | null;
  output: string;
  timestamp: number;
}

export interface TaskRecord {
  task_id: string;
  project_id: string;
  session_id: string;
  mode: WorkMode;
  approval_policy: ApprovalPolicy;
  plan_id?: string | null;
  plan_version?: number | null;
  status: "running" | "completed" | "aborted" | "error" | "interrupted";
  created_at: number;
  updated_at: number;
  summary: {
    written_files: number;
    total_files: number;
    additions: number;
    deletions: number;
  };
  files: TaskFileChange[];
  verifications: TaskVerification[];
  untracked_notes: string[];
  usage?: UsageReport | null;
}

export interface TaskDiffResponse {
  task_id: string;
  path: string;
  status: string;
  existed_before: boolean;
  additions: number;
  deletions: number;
  offset: number;
  limit: number;
  total_lines: number;
  has_more: boolean;
  lines: string[];
}

export interface RevertPreflightItem {
  path: string;
  state: "can_revert" | "conflict" | "already_reverted" | "unavailable";
  action: "restore_original" | "delete_new_file" | "none";
  reason: string;
  current_sha256?: string | null;
  current_exists?: boolean;
  versions?: {
    before: { text: string | null; truncated: boolean; exists: boolean };
    after: { text: string | null; truncated: boolean; exists: boolean };
    current: { text: string | null; truncated: boolean; exists: boolean };
  };
}

export interface RevertPreflightResponse {
  task_id: string;
  has_conflicts: boolean;
  has_new_deletes: boolean;
  can_revert_count: number;
  conflict_count: number;
  already_reverted_count: number;
  unavailable_count: number;
  fingerprints: Record<string, string | null>;
  items: RevertPreflightItem[];
}

export interface RevertExecuteResponse {
  task_id: string;
  blocked: boolean;
  reason?: string;
  stopped_on_error: boolean;
  results: { path: string; status: string; action?: string; reason: string }[];
  task: TaskRecord;
}

export interface CheckpointStorageInfo {
  root: string;
  used_bytes: number;
  max_bytes: number;
  retention_days: number;
  task_count: number;
  expired_count: number;
  near_limit: boolean;
}

export interface UsageBucket {
  calls: number;
  usage_returned_calls: number;
  missing_usage_calls: number;
  usage_status: "none" | "complete" | "partial" | "missing";
  input_tokens: number | null;
  output_tokens: number | null;
  total_tokens: number | null;
  cache_read_tokens: number | null;
  cache_hit_rate: number | null;
  duration_ms: number;
}

export interface CostEstimate {
  estimated_amount: number;
  currency: string;
  effective_at: string;
  source: string;
  note: string;
  actual_billing: number | null;
}

export interface UsageReport {
  main: UsageBucket;
  summary: UsageBucket;
  subagent: UsageBucket;
  total: UsageBucket;
  compaction_count: number;
  duration_ms: number;
  cost_estimate: CostEstimate | null;
}

export interface CompactionSummaryInfo {
  entry_id: string;
  parent_id: string | null;
  tokens_before: number | null;
  tokens_after: number | null;
  summarized_count: number | null;
  covered_count: number;
  summary_usage: Record<string, number> | null;
  summary_model: string | null;
  duration_ms: number | null;
  timestamp: number | null;
}

export interface ContextSnapshot {
  estimated_tokens: number;
  budget: number;
  threshold: number;
  keep_recent_tokens: number;
  has_cache: boolean;
  covered_count: number;
  compaction_floor: string | null;
  message_count: number;
  last_compaction: CompactionSummaryInfo | null;
}

export interface SteerRecord {
  steer_id: string;
  task_id: string;
  content: string;
  status: "queued" | "delivered" | "undelivered";
  client_request_id?: string | null;
  created_at: number;
  delivered_at?: number | null;
  reason?: string | null;
}

export interface QueuedTaskItem {
  queue_id: string;
  session_id: string;
  message: string;
  mode: WorkMode;
  context_refs: ContextFileRef[];
  client_request_id?: string | null;
  status: "queued" | "running" | "completed" | "cancelled" | "failed";
  task_id?: string | null;
  created_at: number;
}

export interface SessionQueueState {
  session_id: string;
  paused: boolean;
  pause_reason: string | null;
  items: QueuedTaskItem[];
}

export interface TaskProgressState {
  task_id: string;
  session_id: string;
  mode: WorkMode;
  status: "queued" | "running" | "waiting_approval" | "stopping" | "completed" | "aborted" | "error" | "interrupted";
  activity: string;
  iteration: number;
  max_turns: number;
  started_at: number;
  ended_at: number | null;
  elapsed_ms: number;
  stopping: boolean;
  plan_id: string | null;
  plan_version: number | null;
  plan_steps: string[];
  plan_steps_total: number | null;
  touched_files: string[];
  active_tools: {
    tool_call_id: string;
    tool_name: string;
    path?: string | null;
    activity: string;
    status: string;
    started_at: number;
  }[];
  tool_failures: {
    tool_call_id: string;
    tool_name: string;
    path?: string | null;
    summary: string;
    timestamp: number;
  }[];
  retry_state: {
    active: boolean;
    attempt: number;
    max_attempts?: number;
    delay_ms?: number;
    error_message?: string;
    success?: boolean;
    final_error?: string | null;
  } | null;
  side_effects: {
    written_files: number;
    files: string[];
    verifications: number;
    untracked_notes: string[];
  } | null;
}

export interface SessionTelemetry {
  session_id: string;
  active_task_id: string | null;
  running: boolean;
  stopping: boolean;
  event_seq: number;
  progress: TaskProgressState | null;
  steers: SteerRecord[];
  queue: SessionQueueState;
  task_usage: UsageReport | null;
  session_usage: UsageReport;
  context: ContextSnapshot;
}

export interface CompactResponse {
  status: string;
  compacted: boolean;
  reason: string | null;
  context: ContextSnapshot | null;
}

export interface SessionSearchHit {
  session_id: string;
  session_name: string | null;
  archived: boolean;
  pinned: boolean;
  created_at: string;
  entry_id: string | null;
  message_index: number | null;
  role: "user" | "assistant" | "title";
  snippet: string;
}

export interface SessionSearchResponse {
  query: string;
  scope: "active" | "archived" | "all";
  total: number;
  hits: SessionSearchHit[];
}

export interface SessionExportResponse {
  session_id: string;
  title: string;
  filename: string;
  message_count: number;
  options: {
    include_reasoning: boolean;
    include_tool_outputs: boolean;
    include_attachments: boolean;
  };
  excluded_counts: {
    reasoning: number;
    tool_outputs: number;
    attachments: number;
  };
  excluded_summary: string[];
  markdown: string;
  size_bytes: number;
}

export interface RewindPreviewResponse {
  allowed: boolean;
  reason: string | null;
  target_entry_id: string;
  compaction_floor: string | null;
  entries_hidden_count: number;
  remaining_messages: number;
  disk_notice: string;
}

export interface SessionForkResponse {
  session: SessionSummary;
  history: SessionMessagesResponse;
  source_session_id: string;
  entry_id: string;
  disk_notice: string;
}

interface StreamEnvelopeMeta {
  seq?: number;
  task_id?: string | null;
  session_id?: string;
  project_id?: string;
}

/** 按 type 区分 SSE 事件，各分支定义对应的数据结构。 */
export type AgentStreamEvent = StreamEnvelopeMeta &
  (
    | {
        type: "agent_start";
        timestamp: number;
        data: {
          user_input: string;
          task_id?: string;
          mode?: WorkMode;
          plan_id?: string | null;
          plan_version?: number | null;
        };
      }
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
          usage?: Record<string, number> | null;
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
        data: PendingApproval;
      }
    | {
        type: "approval_resolved";
        timestamp: number;
        data: { approval_id: string; approved: boolean; expired?: boolean; reason?: string | null };
      }
    | {
        type: "plan_ready";
        timestamp: number;
        data: PlanVersion;
      }
    | {
        type: "task_updated";
        timestamp: number;
        data: TaskRecord;
      }
    | {
        type: "task_progress";
        timestamp: number;
        data: TaskProgressState;
      }
    | {
        type: "steer_updated";
        timestamp: number;
        data: SteerRecord;
      }
    | {
        type: "queue_updated";
        timestamp: number;
        data: SessionQueueState;
      }
    | {
        type: "usage_updated";
        timestamp: number;
        data: {
          task_usage: UsageReport | null;
          session_usage: UsageReport;
          context: ContextSnapshot;
        };
      }
    | {
        type: "resync_required";
        timestamp: number;
        data: {
          reason: "task_changed" | "window_exceeded" | "seq_reset";
          current_task_id: string | null;
          current_seq: number;
          earliest_seq: number;
          running: boolean;
        };
      }
    | {
        type: "context_compacted";
        timestamp: number;
        data: {
          tokens_before: number;
          tokens_after: number;
          summarized_count: number;
          covered_count?: number | null;
          summary_usage?: Record<string, number> | null;
          summary_model?: string | null;
          duration_ms?: number | null;
        };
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
    | { type: "error"; timestamp: number; data: { message: string } }
  );
