import React from "react";
import type { TimelineMessage } from "../types/protocol";
import { MarkdownView } from "./MarkdownView";
import { ThinkingBlock } from "./ThinkingBlock";
import { ToolCallCard } from "./ToolCallCard";

interface MessageItemProps {
  message: TimelineMessage;
}

export const MessageItem: React.FC<MessageItemProps> = ({ message }) => {
  if (message.role === "user") {
    return (
      <div className="msg-row user">
        <div className="msg-bubble">{message.content}</div>
      </div>
    );
  }

  const hasVisibleBody =
    Boolean(message.reasoning.trim()) ||
    Boolean(message.content.trim()) ||
    message.tool_calls.length > 0;

  return (
    <div className="msg-row assistant">
      <div className="msg-bubble">
        <div className="msg-assistant-header">
          <span className="msg-assistant-avatar" aria-hidden="true">
            <svg width="10" height="10" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round">
              <path d="M5 4.5L1.8 8 5 11.5M11 4.5L14.2 8 11 11.5" />
            </svg>
          </span>
          <span>{message.role === "system" ? "System" : "Agent Lab"}</span>
        </div>

        <ThinkingBlock reasoning={message.reasoning} />

        {message.tool_calls.length > 0 && (
          <div className="tool-list">
            {message.tool_calls.map((tc) => (
              <ToolCallCard key={tc.id} toolCall={tc} />
            ))}
          </div>
        )}

        {message.content ? (
          <MarkdownView text={message.content} />
        ) : !hasVisibleBody ? (
          <span className="msg-thinking-indicator">
            <span className="status-dot busy" />
            正在思考...
          </span>
        ) : null}
      </div>
    </div>
  );
};
