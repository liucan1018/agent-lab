import React, { useEffect, useRef } from "react";
import type { PendingApproval, TimelineMessage } from "../types/protocol";
import { ApprovalCard } from "./ApprovalCard";
import { MessageItem } from "./MessageItem";

interface ChatTimelineProps {
  messages: TimelineMessage[];
  pendingApprovals: PendingApproval[];
  workspace?: string;
  onQuickPrompt: (prompt: string) => void;
  onDecideApproval: (approvalId: string, approved: boolean) => void;
}

const QUICK_PROMPTS: Array<{ tag: string; text: string }> = [
  { tag: "架构", text: "介绍一下当前项目的目录结构与核心模块" },
  { tag: "工具", text: "列出工作区中已激活的工具并说明用途" },
  { tag: "质量", text: "检查最近的测试覆盖情况并给出改进建议" },
];

export const ChatTimeline: React.FC<ChatTimelineProps> = ({
  messages,
  pendingApprovals,
  workspace,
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
            <div className="empty-badge" aria-hidden="true">
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
                <polyline points="4 17 10 11 4 5" />
                <line x1="12" y1="19" x2="20" y2="19" />
              </svg>
            </div>
            <h2>今天想构建什么？</h2>
            <p>{workspace || "在当前工作区中直接阅读代码、运行命令并审查改动。"}</p>
            <div className="quick-prompts">
              {QUICK_PROMPTS.map((item) => (
                <button
                  key={item.text}
                  type="button"
                  className="quick-chip"
                  onClick={() => onQuickPrompt(item.text)}
                >
                  <span className="quick-chip-label">{item.tag}</span>
                  <span>{item.text}</span>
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
