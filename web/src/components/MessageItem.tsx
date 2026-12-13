import { Check, Copy } from "lucide-react";
import React, { useState } from "react";
import type { TimelineMessage } from "../types/protocol";
import { MarkdownView } from "./MarkdownView";
import { ThinkingBlock } from "./ThinkingBlock";
import { ToolCallCard } from "./ToolCallCard";

interface MessageItemProps {
  message: TimelineMessage;
  streaming: boolean;
}

export const MessageItem: React.FC<MessageItemProps> = ({ message, streaming }) => {
  const [copyStatus, setCopyStatus] = useState("");
  async function copyReply() {
    try {
      await navigator.clipboard.writeText(message.content);
      setCopyStatus("已复制");
    } catch {
      setCopyStatus("复制失败");
    }
    window.setTimeout(() => setCopyStatus(""), 1800);
  }
  if (message.role === "user") {
    return (
      <div className="msg-row user">
        <div className="msg-bubble">
          {message.content.length > 1000 ? (
            <details>
              <summary>
                {message.content.slice(0, 100)}…（{message.content.length.toLocaleString()} 字）
              </summary>
              <div className="long-message">{message.content}</div>
            </details>
          ) : (
            message.content
          )}
        </div>
      </div>
    );
  }

  const hasVisibleBody =
    Boolean(message.reasoning.trim()) || Boolean(message.content.trim()) || message.tool_calls.length > 0;

  if (!streaming && !hasVisibleBody) return null;

  return (
    <div className="msg-row assistant">
      <div className="msg-bubble">
        <div className="msg-assistant-header">
          <img src="/mark.svg" alt="" width="23" height="23" />
          <span>{message.role === "system" ? "System" : "Agent Lab"}</span>
          {message.model && <small>{message.model}</small>}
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
        ) : streaming && !hasVisibleBody ? (
          <span className="msg-thinking-indicator">
            <span className="status-dot busy" />
            正在思考...
          </span>
        ) : null}
        {message.content && !streaming && (
          <button className="copy-reply" onClick={copyReply} aria-label="复制回复" title="复制回复">
            {copyStatus === "已复制" ? <Check /> : <Copy />}
            <span role="status">{copyStatus}</span>
          </button>
        )}
      </div>
    </div>
  );
};
