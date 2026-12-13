import { modelStatus, type Draft } from "../types/workbench";
import { ArrowUp, ChevronDown, Cpu, FileText, Paperclip, ShieldCheck, Square, X } from "lucide-react";
import { useLayoutEffect, useRef, useState, type RefObject } from "react";
import { ApprovalSelect, approvalLabels } from "../registry/panelRegistry";
import type { AgentStore } from "../store/useAgentStore";

interface ComposerProps {
  store: AgentStore;
  input: RefObject<HTMLTextAreaElement | null>;
  draft: Draft;
  onDraft: (draft: Draft) => void;
  onChange: (text: string) => void;
  onSettings: () => void;
}

export function Composer({ store, input, draft, onDraft, onChange, onSettings }: ComposerProps) {
  const { health, isStreaming, connectionError, isLoading } = store;
  const picker = useRef<HTMLInputElement>(null);
  const { text: value, attachment } = draft;
  const latest = useRef(draft);
  latest.current = draft;
  const setAttachment = (file?: Draft["attachment"]) => onDraft({ ...latest.current, attachment: file });
  const [fileError, setFileError] = useState("");
  const [reading, setReading] = useState(false);
  const disabled = !health || !!connectionError || isLoading;
  const owner = health?.writable && health.running_sessions?.find((sid) => sid !== health.session_id);
  const ready =
    health?.model_configured &&
    health.session_writable &&
    !owner &&
    !disabled &&
    !reading &&
    !isStreaming &&
    !!value.trim();

  useLayoutEffect(() => {
    const el = input.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = el.scrollHeight + "px";
  }, [value, input]);

  async function readFile(file: File) {
    setFileError("");
    setReading(true);
    try {
      if (file.size > 64 * 1024) throw new Error("请选择不超过 64 KB 的文本文件");
      const text = new TextDecoder("utf-8", { fatal: true }).decode(await file.arrayBuffer());
      if (!text.trim() || text.includes("\0")) throw new Error("请选择非空的 UTF-8 文本文件");
      setAttachment({ name: file.name, text });
      input.current?.focus();
    } catch (error) {
      setFileError(error instanceof TypeError ? "文件需要使用 UTF-8 文本格式" : (error as Error).message);
    } finally {
      setReading(false);
    }
  }

  function submit() {
    if (!ready) return;
    const context = attachment ? "\n\n附件 " + attachment.name + "\n" + attachment.text : "";
    void store.sendMessage(value.trim() + context, () => onDraft(draft));
    onDraft({ text: "" });
    setFileError("");
    input.current?.focus();
  }

  return (
    <div className="composer-shell">
      {owner && (
        <div className="file-status">
          项目正由会话 {owner.slice(-8)} 使用
          <button className="btn" onClick={() => void store.resumeSession(owner)}>
            查看任务
          </button>
        </div>
      )}
      {health && !health.session_writable && (
        <div className="file-status">会话目录不可写，仅可浏览历史。</div>
      )}
      {health && !health.writable && health.session_writable && (
        <div className="file-status">只读项目 · 仅允许查询</div>
      )}
      {fileError && (
        <div className="file-status danger" role="alert">
          {fileError}
          <button className="icon-btn" aria-label="关闭" onClick={() => setFileError("")}>
            <X />
          </button>
        </div>
      )}
      {attachment && (
        <div className="file-status">
          <FileText />
          <span>{attachment.name}</span>全文随消息发送，刷新后需重选
          <button className="icon-btn" aria-label="移除附件" onClick={() => setAttachment()}>
            <X />
          </button>
        </div>
      )}
      <textarea
        ref={input}
        value={value}
        rows={1}
        aria-label="任务描述"
        disabled={disabled}
        placeholder={
          connectionError
            ? "连接服务后即可开始对话"
            : !health
              ? "正在连接工作区…"
              : "描述你的任务，或输入 / 选择提示词…"
        }
        onChange={(e) => onChange(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing && e.keyCode !== 229) {
            e.preventDefault();
            submit();
          }
        }}
      />
      <div className="composer-footer">
        <input
          type="file"
          hidden
          ref={picker}
          onChange={(e) => {
            const file = e.target.files?.[0];
            e.target.value = "";
            if (file) void readFile(file);
          }}
        />
        <button
          className="icon-btn attach"
          title="添加 UTF-8 文本文件（最多 64 KB）"
          aria-label="添加文本附件"
          disabled={reading || disabled}
          onClick={() => picker.current?.click()}
        >
          <Paperclip />
        </button>
        <div className="divider" />
        <button
          className="model"
          onClick={onSettings}
          title={
            health?.profile?.result
              ? "最近测试 " + new Date(health.profile.result.at * 1000).toLocaleString()
              : "配置模型"
          }
        >
          <Cpu />
          <span>{health?.profile?.name || health?.model || "配置模型"}</span>
          {health?.profile && (
            <small className={health.profile.result?.ok ? "ok" : ""}>{modelStatus(health.profile)}</small>
          )}
          <ChevronDown />
        </button>
        {health && (
          <div className="approval-select" title="设置工具审批策略">
            <ShieldCheck />
            <span>{approvalLabels[health.approval]}</span>
            <ChevronDown />
            <ApprovalSelect store={store} />
          </div>
        )}
        {isStreaming ? (
          <button
            className="send stop"
            onClick={() => void store.abort()}
            title="停止生成"
            aria-label="停止生成"
          >
            <Square fill="currentColor" />
          </button>
        ) : (
          <button className="send" disabled={!ready} onClick={submit} title="发送 (Enter)" aria-label="发送">
            <ArrowUp />
          </button>
        )}
      </div>
    </div>
  );
}
