import React from "react";
import type { PendingApproval } from "../types/protocol";

interface ApprovalCardProps {
  approval: PendingApproval;
  onDecide: (approvalId: string, approved: boolean) => void;
}

export const ApprovalCard: React.FC<ApprovalCardProps> = ({ approval, onDecide }) => {
  return (
    <div className="approval-card">
      <div className="approval-title">
        需要人工确认：工具 <code>{approval.tool_name}</code> 请求执行
      </div>
      <pre className="approval-args">{JSON.stringify(approval.args, null, 2)}</pre>
      <div className="approval-actions">
        <button
          type="button"
          className="btn btn-primary"
          onClick={() => onDecide(approval.approval_id, true)}
        >
          允许执行
        </button>
        <button
          type="button"
          className="btn btn-danger"
          onClick={() => onDecide(approval.approval_id, false)}
        >
          拒绝
        </button>
      </div>
    </div>
  );
};
