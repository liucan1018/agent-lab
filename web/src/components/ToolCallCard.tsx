import React, { useState } from "react";
import { getToolRenderer } from "../registry";
import type { TimelineToolCall } from "../types/protocol";

interface ToolCallCardProps {
  toolCall: TimelineToolCall;
}

function summarizeArgs(args: Record<string, unknown>): string {
  const entries = Object.entries(args);
  if (entries.length === 0) return "";
  return entries
    .map(([key, value]) => {
      if ((key === "content" || key === "new_text" || key === "old_text") && typeof value === "string" && value.length > 36) {
        return `${key}=<${value.length} chars>`;
      }
      const raw = JSON.stringify(value);
      const clipped = raw.length > 48 ? `${raw.slice(0, 45)}...` : raw;
      return `${key}=${clipped}`;
    })
    .join(", ");
}

const STATUS_LABELS: Record<TimelineToolCall["status"], string> = {
  running: "运行中",
  completed: "已完成",
  error: "失败",
};

export const ToolCallCard: React.FC<ToolCallCardProps> = ({ toolCall }) => {
  const [expanded, setExpanded] = useState(toolCall.status !== "completed" || toolCall.name === "edit_file");
  const Renderer = getToolRenderer(toolCall.name);
  const argPreview = summarizeArgs(toolCall.args);

  return (
    <div className="tool-card">
      <button
        type="button"
        className="tool-card-header"
        onClick={() => setExpanded((v) => !v)}
      >
        <div className="tool-card-title">
          <span className={`tool-chevron ${expanded ? "open" : ""}`} aria-hidden="true">
            ▸
          </span>
          <span className="tool-name">{toolCall.name}</span>
          {argPreview && <span className="tool-args-preview">{argPreview}</span>}
        </div>
        <span className={`badge ${toolCall.status}`}>{STATUS_LABELS[toolCall.status]}</span>
      </button>

      {expanded && (
        <div className="tool-card-body">
          <Renderer toolCall={toolCall} />
        </div>
      )}
    </div>
  );
};
