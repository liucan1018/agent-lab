import { AlertTriangle, CheckCircle2, FileCode2, RefreshCw, Sparkles, XCircle } from "lucide-react";
import { useState } from "react";
import type { PlanVersion } from "../types/protocol";

interface PlanCardProps {
  plan: PlanVersion;
  busy: boolean;
  writable: boolean;
  onRevise: (plan: PlanVersion, note: string) => void;
  onRegenerate: (plan: PlanVersion) => void;
  onConfirmAndExecute: (plan: PlanVersion, acknowledgeChanges: boolean) => void;
  onCancel: (planId: string) => void;
}

export function PlanCard({
  plan,
  busy,
  writable,
  onRevise,
  onRegenerate,
  onConfirmAndExecute,
  onCancel,
}: PlanCardProps) {
  const [revising, setRevising] = useState(false);
  const [note, setNote] = useState("");
  const [ackChanges, setAckChanges] = useState(false);

  const isActive = plan.status === "draft" && plan.is_latest;
  const hasChangedFiles = plan.changed_files.length > 0;

  return (
    <section className="plan-card" aria-label={`实施计划 v${plan.version}`}>
      <header className="plan-header">
        <div className="plan-title">
          <Sparkles />
          <strong>实施计划 v{plan.version}</strong>
          <span className={"badge " + plan.status}>
            {
              {
                draft: "待确认",
                confirmed: "已确认",
                superseded: "已被新版替代",
                cancelled: "已取消",
              }[plan.status]
            }
          </span>
        </div>
        {!plan.is_latest && <span className="plan-stale">已有更新版本 v{plan.latest_version}</span>}
      </header>

      {plan.goal && (
        <div className="plan-section">
          <h4>目标</h4>
          <p>{plan.goal}</p>
        </div>
      )}

      {plan.files.length > 0 && (
        <div className="plan-section">
          <h4>涉及文件 ({plan.files.length})</h4>
          <div className="plan-files">
            {plan.files.map((file) => (
              <code key={file} className={plan.changed_files.includes(file) ? "changed" : ""}>
                <FileCode2 />
                {file}
              </code>
            ))}
          </div>
        </div>
      )}

      {plan.steps.length > 0 && (
        <div className="plan-section">
          <h4>执行步骤</h4>
          <ol>
            {plan.steps.map((step, i) => (
              <li key={i}>{step}</li>
            ))}
          </ol>
        </div>
      )}

      {plan.constraints.length > 0 && (
        <div className="plan-section">
          <h4>限制与约束</h4>
          <ul>
            {plan.constraints.map((item, i) => (
              <li key={i}>{item}</li>
            ))}
          </ul>
        </div>
      )}

      {plan.risks.length > 0 && (
        <div className="plan-section">
          <h4>风险</h4>
          <ul>
            {plan.risks.map((item, i) => (
              <li key={i}>{item}</li>
            ))}
          </ul>
        </div>
      )}

      {plan.verification.length > 0 && (
        <div className="plan-section">
          <h4>验证方法</h4>
          <ul>
            {plan.verification.map((item, i) => (
              <li key={i}>{item}</li>
            ))}
          </ul>
        </div>
      )}

      {plan.open_questions.length > 0 && (
        <div className="plan-section">
          <h4>待澄清项</h4>
          <ul>
            {plan.open_questions.map((item, i) => (
              <li key={i}>{item}</li>
            ))}
          </ul>
        </div>
      )}

      {hasChangedFiles && isActive && (
        <div className="plan-warning" role="alert">
          <AlertTriangle />
          <div>
            <strong>计划基线已变化：</strong>
            <span>以下文件在计划生成后被修改：{plan.changed_files.join("、")}</span>
            <label className="plan-ack">
              <input type="checkbox" checked={ackChanges} onChange={(e) => setAckChanges(e.target.checked)} />
              我已核对文件变化，仍按此计划执行
            </label>
          </div>
        </div>
      )}

      {revising && isActive && (
        <form
          className="plan-revise-form"
          onSubmit={(e) => {
            e.preventDefault();
            if (!note.trim()) return;
            onRevise(plan, note.trim());
            setNote("");
            setRevising(false);
          }}
        >
          <input
            className="field"
            value={note}
            onChange={(e) => setNote(e.target.value)}
            placeholder="输入补充要求，例如：保留公开接口、补充边界测试…"
            autoFocus
          />
          <button type="submit" className="btn btn-primary" disabled={busy || !note.trim()}>
            生成 v{plan.version + 1}
          </button>
          <button type="button" className="btn" onClick={() => setRevising(false)}>
            取消
          </button>
        </form>
      )}

      {isActive && (
        <footer className="plan-actions">
          <button
            type="button"
            className="btn btn-primary"
            disabled={busy || !writable || (hasChangedFiles && !ackChanges)}
            title={!writable ? "当前项目为只读，无法执行修改" : "确认计划并以 Agent 模式开始执行（仍受审批策略保护）"}
            onClick={() => onConfirmAndExecute(plan, ackChanges)}
          >
            <CheckCircle2 />
            确认并执行
          </button>
          <button type="button" className="btn" disabled={busy} onClick={() => setRevising((v) => !v)}>
            补充要求
          </button>
          <button type="button" className="btn" disabled={busy} onClick={() => onRegenerate(plan)}>
            <RefreshCw />
            重新生成
          </button>
          <button type="button" className="btn btn-ghost danger" disabled={busy} onClick={() => onCancel(plan.plan_id)}>
            <XCircle />
            取消
          </button>
        </footer>
      )}
    </section>
  );
}
