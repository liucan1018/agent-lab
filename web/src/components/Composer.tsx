import React, { useRef, useState } from "react";
import type { HealthResponse } from "../types/protocol";

interface ComposerProps {
  health: HealthResponse | null;
  isStreaming: boolean;
  disabled: boolean;
  onSend: (text: string) => void;
  onAbort: () => void;
}

export const Composer: React.FC<ComposerProps> = ({
  health,
  isStreaming,
  disabled,
  onSend,
  onAbort,
}) => {
  const [value, setValue] = useState("");
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  const adjustHeight = () => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 180)}px`;
  };

  const submit = () => {
    const trimmed = value.trim();
    if (!trimmed || isStreaming || disabled) return;
    onSend(trimmed);
    setValue("");
    if (textareaRef.current) {
      textareaRef.current.style.height = "auto";
    }
  };

  return (
    <div className="composer-wrap">
      <div className="composer-shell">
        <textarea
          ref={textareaRef}
          rows={1}
          value={value}
          disabled={disabled}
          placeholder={disabled ? "正在连接后端服务..." : "描述要完成的任务（Enter 发送，Shift+Enter 换行）..."}
          onChange={(e) => {
            setValue(e.target.value);
            adjustHeight();
          }}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
              e.preventDefault();
              submit();
            }
          }}
        />

        <div className="composer-footer">
          <div className="composer-meta">
            {health ? (
              <>
                <span className="composer-pill" title={`${health.provider} / ${health.model}`}>
                  <span className={`status-dot ${isStreaming ? "busy" : ""}`} />
                  {health.model}
                </span>
                <span className="composer-pill" title={`审批策略：${health.approval}`}>
                  {health.approval}
                </span>
              </>
            ) : (
              <span className="composer-pill">未连接</span>
            )}
          </div>

          {isStreaming ? (
            <button
              type="button"
              className="composer-send-btn stop"
              onClick={onAbort}
              title="停止生成"
              aria-label="停止生成"
            >
              <svg width="12" height="12" viewBox="0 0 12 12" fill="currentColor">
                <rect x="2" y="2" width="8" height="8" rx="1.5" />
              </svg>
            </button>
          ) : (
            <button
              type="button"
              className="composer-send-btn"
              disabled={disabled || !value.trim()}
              onClick={submit}
              title="发送"
              aria-label="发送"
            >
              <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
                <path d="M12 19V5" />
                <path d="M5 12l7-7 7 7" />
              </svg>
            </button>
          )}
        </div>
      </div>
    </div>
  );
};
