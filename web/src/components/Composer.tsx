import { modelStatus, type Draft } from "../types/workbench";
import type { WorkMode } from "../types/protocol";
import {
  ArrowUp,
  ChevronDown,
  Cpu,
  FileCode2,
  FileText,
  ListPlus,
  MessageSquarePlus,
  Paperclip,
  ShieldCheck,
  Square,
  X,
} from "lucide-react";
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

const MODE_LABELS: { id: WorkMode; label: string; hint: string }[] = [
  { id: "ask", label: "Ask", hint: "只读问答：仅读取与搜索，禁止写入与命令" },
  { id: "plan", label: "Plan", hint: "只读规划：生成可修订计划，确认后再执行" },
  { id: "agent", label: "Agent", hint: "受控执行：允许受管写入与受审批约束的命令" },
];

export function Composer({ store, input, draft, onDraft, onChange, onSettings }: ComposerProps) {
  const { health, isStreaming, isStopping, connectionError, isLoading, workMode, setWorkMode } = store;
  const picker = useRef<HTMLInputElement>(null);
  const { text: value, attachment, refs = [] } = draft;
  const latest = useRef(draft);
  latest.current = draft;
  const setAttachment = (file?: Draft["attachment"]) => onDraft({ ...latest.current, attachment: file });
  const removeRef = (path: string) =>
    onDraft({ ...latest.current, refs: (latest.current.refs ?? []).filter((r) => r.path !== path) });
  const [fileError, setFileError] = useState("");
  const [reading, setReading] = useState(false);
  const disabled = !health || !!connectionError || isLoading;
  const effectiveMode: WorkMode = health && !health.writable && workMode === "agent" ? "ask" : workMode;
  const owner =
    effectiveMode === "agent" &&
    health?.writable &&
    health.running_sessions?.find((sid) => sid !== health.session_id);
  const ready =
    health?.model_configured &&
    health.session_writable &&
    !owner &&
    !disabled &&
    !reading &&
    !isStreaming &&
    !!value.trim();
  const canIntervene = Boolean(
    isStreaming && health?.session_id && health.model_configured && health.session_writable && !disabled && !reading && value.trim(),
  );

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
    if (isStreaming) {
      if (canIntervene && !isStopping) {
        void submitSteer();
      }
      return;
    }
    if (!ready) return;
    const context = attachment ? "\n\n附件 " + attachment.name + "\n" + attachment.text : "";
    const currentDraft = latest.current;
    void store.sendMessage(value.trim() + context, () => onDraft(currentDraft), {
      mode: effectiveMode,
      contextRefs: currentDraft.refs,
    });
    onDraft({ text: "" });
    setFileError("");
    input.current?.focus();
  }

  async function submitSteer() {
    if (!canIntervene || isStopping) return;
    const currentDraft = latest.current;
    onDraft({ text: "" });
    const ok = await store.steerTask(value.trim());
    if (!ok) onDraft(currentDraft);
    input.current?.focus();
  }

  async function submitQueue() {
    if (!canIntervene) return;
    const context = attachment ? "\n\n附件 " + attachment.name + "\n" + attachment.text : "";
    const currentDraft = latest.current;
    onDraft({ text: "" });
    const ok = await store.enqueueTask(value.trim() + context, {
      mode: effectiveMode,
      contextRefs: currentDraft.refs,
    });
    if (!ok) onDraft(currentDraft);
    input.current?.focus();
  }

  return (
    <div className="composer-shell">
      {owner && (
        <div className="file-status">
          项目正由会话 {owner.slice(-8)} 执行写入任务
          <button className="btn" onClick={() => void store.resumeSession(owner)}>
            查看任务
          </button>
        </div>
      )}
      {health && !health.session_writable && (
        <div className="file-status">会话目录不可写，仅可浏览历史。</div>
      )}
      {health && !health.writable && health.session_writable && (
        <div className="file-status">只读项目 · 仅允许 Ask / Plan 查询</div>
      )}
      {fileError && (
        <div className="file-status danger" role="alert">
          {fileError}
          <button className="icon-btn" aria-label="关闭" onClick={() => setFileError("")}>
            <X />
          </button>
        </div>
      )}
      {refs.length > 0 && (
        <div className="ref-chips" aria-label="已引用工作区文件">
          {refs.map((ref) => (
            <span key={`${ref.path}:${ref.start_line ?? ""}-${ref.end_line ?? ""}`} className="ref-chip">
              <FileCode2 />
              <code>
                {ref.path}
                {ref.start_line ? `:${ref.start_line}-${ref.end_line ?? ref.start_line}` : ""}
              </code>
              {ref.size !== undefined && <small>{Math.max(1, Math.round(ref.size / 1024))}KB</small>}
              <button
                type="button"
                className="icon-btn"
                aria-label={`移除引用 ${ref.path}`}
                onClick={() => removeRef(ref.path)}
              >
                <X />
              </button>
            </span>
          ))}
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
              : isStreaming
                ? "任务运行中：可输入「补充要求」在下一安全点注入，或点击「完成后执行」排队…"
                : effectiveMode === "ask"
                  ? "在 Ask 模式下提问代码或架构（只读，不修改文件）…"
                  : effectiveMode === "plan"
                    ? "在 Plan 模式下描述目标，先审查实施方案再执行…"
                    : "在 Agent 模式下描述任务，或输入 / 选择提示词…"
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
        <div className="mode-switch" role="radiogroup" aria-label="工作模式">
          {MODE_LABELS.map((item) => {
            const modeDisabled = item.id === "agent" && health !== null && !health.writable;
            const active = effectiveMode === item.id;
            return (
              <button
                key={item.id}
                type="button"
                role="radio"
                aria-checked={active}
                className={"mode-pill" + (active ? " active" : "")}
                title={modeDisabled ? "只读项目禁止切换到执行模式" : item.hint}
                disabled={modeDisabled}
                onClick={() => setWorkMode(item.id)}
              >
                {item.label}
              </button>
            );
          })}
        </div>
        <div className="divider" />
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
          <div className="v04-run-actions">
            <button
              type="button"
              className="btn btn-xs"
              disabled={!canIntervene || isStopping}
              title="在下一安全点注入补充要求（不自动回滚已开始写入）"
              onClick={() => void submitSteer()}
            >
              <MessageSquarePlus />
              补充要求
            </button>
            <button
              type="button"
              className="btn btn-xs"
              disabled={!canIntervene}
              title="加入后续执行队列，前项完成后自动启动独立任务"
              onClick={() => void submitQueue()}
            >
              <ListPlus />
              完成后执行
            </button>
            <button
              className="send stop"
              disabled={isStopping}
              onClick={() => void store.abort()}
              title={isStopping ? "正在停止任务…" : "停止生成"}
              aria-label={isStopping ? "正在停止任务" : "停止生成"}
            >
              <Square fill="currentColor" />
            </button>
          </div>
        ) : (
          <button className="send" disabled={!ready} onClick={submit} title="发送 (Enter)" aria-label="发送">
            <ArrowUp />
          </button>
        )}
      </div>
    </div>
  );
}
