import React, { useState } from "react";
import type { PendingApproval } from "../types/protocol";

interface ApprovalCardProps {
  workspace?: string;
  approval: PendingApproval;
  onDecide: (approvalId: string, approved: boolean, reason?: string) => void;
}

const OP_LABELS: Record<string, string> = {
  create: "新建文件",
  modify: "修改文件",
  command: "执行命令",
  other: "执行工具",
};

export const ApprovalCard: React.FC<ApprovalCardProps> = ({ approval, onDecide, workspace }) => {
  const [showFull, setShowFull] = useState(false);
  const [reason, setReason] = useState("");
  const [submitting, setSubmitting] = useState(false);

  const opLabel = OP_LABELS[approval.operation_type ?? "other"] ?? "执行工具";

  function handle(approved: boolean) {
    if (submitting) return;
    setSubmitting(true);
    onDecide(approval.approval_id, approved, approved ? undefined : reason.trim() || undefined);
  }

  return (
    <div className="approval-card" role="region" aria-label={`工具审批请求 ${approval.tool_name}`}>
      <div className="approval-header">
        <div className="approval-title">
          <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
            <path d="M12 9v4M12 17h.01" />
            <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z" />
          </svg>
          <span>{opLabel}</span>
          <code>{approval.tool_name}</code>
          {approval.relative_path && <code className="approval-path">{approval.relative_path}</code>}
        </div>
      </div>
      <p className="approval-origin">
        项目 {workspace || "当前工作区"} · 会话 {approval.session_id}
      </p>
      {approval.impact_note && <p className="approval-impact">{approval.impact_note}</p>}

      {approval.preview_diff ? (
        <div className="approval-preview">
          <div className="approval-preview-head">
            <span>{approval.operation_type === "command" ? "拟执行命令" : "拟写入差异预览"}</span>
            {approval.full_content_preview && (
              <button type="button" className="btn-link" onClick={() => setShowFull((v) => !v)}>
                {showFull ? "收起完整内容" : "查看完整内容"}
              </button>
            )}
          </div>
          <pre className="approval-args">{showFull && approval.full_content_preview ? approval.full_content_preview : approval.preview_diff}</pre>
        </div>
      ) : (
        <pre className="approval-args">{JSON.stringify(approval.args, null, 2)}</pre>
      )}

      <div className="approval-footer">
        <input
          type="text"
          className="field approval-reason"
          value={reason}
          onChange={(e) => setReason(e.target.value)}
          placeholder="可选：拒绝原因…"
          aria-label="拒绝原因"
          disabled={submitting}
        />
        <div className="approval-actions">
          <button type="button" className="btn" disabled={submitting} onClick={() => handle(false)}>
            拒绝
          </button>
          <button type="button" className="btn btn-primary" disabled={submitting} onClick={() => handle(true)}>
            允许一次
          </button>
        </div>
      </div>
    </div>
  );
};
