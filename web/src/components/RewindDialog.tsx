import { AlertTriangle, RotateCcw } from "lucide-react";
import { useEffect, useState } from "react";
import type { AgentStore } from "../store/useAgentStore";
import type { RewindPreviewResponse } from "../types/protocol";

interface RewindDialogProps {
  store: AgentStore;
  sessionId: string;
  entryId: string;
  onClose: () => void;
}

export function RewindDialog({ store, sessionId, entryId, onClose }: RewindDialogProps) {
  const [preview, setPreview] = useState<RewindPreviewResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError("");
    void store.api
      .previewRewind(sessionId, entryId)
      .then((res) => {
        if (active) setPreview(res);
      })
      .catch((err) => {
        if (active) setError(err instanceof Error ? err.message : String(err));
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [store.api, sessionId, entryId]);

  async function confirmRewind() {
    if (!preview?.allowed || submitting) return;
    setSubmitting(true);
    try {
      await store.rewindToMessage(entryId);
      onClose();
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="revert-modal">
      {loading && <p className="v04-muted">正在检查回退影响与压缩下限…</p>}
      {error && <div className="panel-alert danger">{error}</div>}
      {preview && !loading && (
        <>
          <div className="panel-alert warn">
            <AlertTriangle />
            <span>{preview.disk_notice}</span>
          </div>
          {!preview.allowed ? (
            <div className="panel-alert danger">
              <AlertTriangle />
              <span>{preview.reason || "当前位置不可回退"}</span>
            </div>
          ) : (
            <div className="v04-kv-grid">
              <span>目标节点：<code>{preview.target_entry_id}</code></span>
              <span>保留消息：{preview.remaining_messages} 条</span>
              <span>移出当前分支：{preview.entries_hidden_count} 条（原分支保留在会话树中）</span>
              {preview.compaction_floor && (
                <span>压缩下限：<code>{preview.compaction_floor}</code></span>
              )}
            </div>
          )}
          <div className="revert-actions">
            <button type="button" className="btn" onClick={onClose}>
              取消
            </button>
            <button
              type="button"
              className="btn btn-primary"
              disabled={!preview.allowed || submitting}
              onClick={() => void confirmRewind()}
            >
              <RotateCcw />
              {submitting ? "回退中…" : "确认回退会话指针"}
            </button>
          </div>
        </>
      )}
    </div>
  );
}
