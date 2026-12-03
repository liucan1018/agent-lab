import React, { useEffect, useRef } from "react";
import type { PendingApproval, TimelineMessage } from "../types/protocol";
import { ApprovalCard } from "./ApprovalCard";
import { MessageItem } from "./MessageItem";

interface ChatTimelineProps {
  messages: TimelineMessage[];
  pendingApprovals: PendingApproval[];
  onQuickPrompt: (prompt: string) => void;
  onDecideApproval: (approvalId: string, approved: boolean) => void;
}

const QUICK_PROMPTS = [
  "介绍一下当前项目的目录结构与核心模块",
  "列出工作区中已激活的工具并说明用途",
  "检查最近的测试覆盖情况并给出改进建议",
];

export const ChatTimeline: React.FC<ChatTimelineProps> = ({
  messages,
  pendingApprovals,
  onQuickPrompt,
  onDecideApproval,
}) => {
  const bottomRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, pendingApprovals]);

  return (
    <main className="timeline">
      <div className="timeline-inner">
        {messages.length === 0 && pendingApprovals.length === 0 ? (
          <div className="empty-state">
            <h2>Agent Lab 工作台</h2>
            <p>支持流式推理、工具调用可视化、Diff 高亮与交互式安全审批。</p>
            <div className="quick-prompts">
              {QUICK_PROMPTS.map((prompt) => (
                <button
                  key={prompt}
                  type="button"
                  className="quick-chip"
                  onClick={() => onQuickPrompt(prompt)}
                >
                  {prompt}
                </button>
              ))}
            </div>
          </div>
        ) : (
          <>
            {messages.map((msg) => (
              <MessageItem key={msg.id} message={msg} />
            ))}
            {pendingApprovals.map((ap) => (
              <ApprovalCard
                key={ap.approval_id}
                approval={ap}
                onDecide={onDecideApproval}
              />
            ))}
          </>
        )}
        <div ref={bottomRef} />
      </div>
    </main>
  );
};
