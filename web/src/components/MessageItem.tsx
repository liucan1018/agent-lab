import { Check, Copy, GitBranch, RotateCcw } from "lucide-react";
import React, { useState } from "react";
import type { TimelineMessage } from "../types/protocol";
import { MarkdownView } from "./MarkdownView";
import { ThinkingBlock } from "./ThinkingBlock";
import { ToolCallCard } from "./ToolCallCard";

interface MessageItemProps {
  message: TimelineMessage;
  streaming: boolean;
  highlighted?: boolean;
  canModifySession?: boolean;
  onFork?: (entryId: string) => void;
  onRewind?: (entryId: string) => void;
}

export const MessageItem: React.FC<MessageItemProps> = ({
  message,
  streaming,
  highlighted = false,
  canModifySession = false,
  onFork,
  onRewind,
}) => {
  const [copyStatus, setCopyStatus] = useState("");
  const boundaryId = message.branch_entry_id ?? message.entry_id ?? null;

  async function copyReply() {
    try {
      await navigator.clipboard.writeText(message.content);
      setCopyStatus("已复制");
    } catch {
      setCopyStatus("复制失败");
    }
    window.setTimeout(() => setCopyStatus(""), 1800);
  }

  const branchActions =
    !streaming && canModifySession && boundaryId ? (
      <div className="v04-msg-actions">
        {message.can_branch && onFork && (
          <button
            type="button"
            className="v04-msg-btn"
            title="从此处创建独立会话分支（原分支保留，不改动磁盘文件）"
            onClick={() => onFork(boundaryId)}
          >
            <GitBranch />
            <span>分支</span>
          </button>
        )}
        {onRewind && (
          <button
            type="button"
            className="v04-msg-btn"
            disabled={!message.can_rewind}
            title={
              message.before_compaction_floor
                ? "此节点早于当前压缩下限，禁止回退"
                : !message.can_rewind
                  ? "当前位置工具调用未配对完成，不可回退"
                  : "回退会话到此位置（预览影响，不改动磁盘文件）"
            }
            onClick={() => onRewind(boundaryId)}
          >
            <RotateCcw />
            <span>回退</span>
          </button>
        )}
      </div>
    ) : null;

  if (message.role === "user") {
    return (
      <div
        className={"msg-row user" + (highlighted ? " v04-msg-highlight" : "")}
        data-entry-id={message.entry_id ?? message.id}
      >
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
          {branchActions}
        </div>
      </div>
    );
  }

  const hasVisibleBody =
    Boolean(message.reasoning.trim()) || Boolean(message.content.trim()) || message.tool_calls.length > 0;

  if (!streaming && !hasVisibleBody) return null;

  return (
    <div
      className={"msg-row assistant" + (highlighted ? " v04-msg-highlight" : "")}
      data-entry-id={message.entry_id ?? message.id}
    >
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

        <div className="v04-msg-footer">
          {message.content && !streaming && (
            <button className="copy-reply" onClick={copyReply} aria-label="复制回复" title="复制回复">
              {copyStatus === "已复制" ? <Check /> : <Copy />}
              <span role="status">{copyStatus}</span>
            </button>
          )}
          {branchActions}
        </div>
      </div>
    </div>
  );
};
