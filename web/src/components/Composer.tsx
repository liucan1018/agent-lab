import React, { useRef, useState } from "react";

interface ComposerProps {
  isStreaming: boolean;
  disabled: boolean;
  onSend: (text: string) => void;
  onAbort: () => void;
}

export const Composer: React.FC<ComposerProps> = ({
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
      <div className="composer">
        <textarea
          ref={textareaRef}
          rows={1}
          value={value}
          disabled={disabled}
          placeholder={disabled ? "正在连接后端服务..." : "输入指令（Enter 发送，Shift+Enter 换行）..."}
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
        {isStreaming ? (
          <button type="button" className="btn btn-danger" onClick={onAbort}>
            停止
          </button>
        ) : (
          <button
            type="button"
            className="btn btn-primary"
            disabled={disabled || !value.trim()}
            onClick={submit}
          >
            发送
          </button>
        )}
      </div>
    </div>
  );
};
