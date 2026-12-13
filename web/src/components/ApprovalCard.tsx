import React from "react";
import type { PendingApproval } from "../types/protocol";

interface ApprovalCardProps {
  workspace?: string;
  approval: PendingApproval;
  onDecide: (approvalId: string, approved: boolean) => void;
}

export const ApprovalCard: React.FC<ApprovalCardProps> = ({ approval, onDecide, workspace }) => {
  return (
    <div className="approval-card">
      <div className="approval-header">
        <div className="approval-title">
          <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
            <path d="M12 9v4M12 17h.01" />
            <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z" />
          </svg>
          <span>请求执行工具</span>
          <code>{approval.tool_name}</code>
        </div>
      </div>
      <p className="approval-origin">{workspace} · 会话 {approval.session_id}</p>
      <pre className="approval-args">{JSON.stringify(approval.args, null, 2)}</pre>
      <div className="approval-actions">
        <button
          type="button"
          className="btn"
          onClick={() => onDecide(approval.approval_id, false)}
        >
          拒绝
        </button>
        <button
          type="button"
          className="btn btn-primary"
          onClick={() => onDecide(approval.approval_id, true)}
        >
          允许执行
        </button>
      </div>
    </div>
  );
};
