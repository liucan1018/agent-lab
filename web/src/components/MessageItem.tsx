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
        <div className="msg-role-label">
          {message.role === "system" ? "System" : "Assistant"}
        </div>
        <ThinkingBlock reasoning={message.reasoning} />
        {message.content ? (
          <MarkdownView text={message.content} />
        ) : !hasVisibleBody ? (
          <span style={{ color: "var(--text-muted)", fontSize: 12 }}>思考中...</span>
        ) : null}

        {message.tool_calls.length > 0 && (
          <div className="tool-list">
            {message.tool_calls.map((tc) => (
              <ToolCallCard key={tc.id} toolCall={tc} />
            ))}
          </div>
        )}
      </div>
    </div>
  );
};
