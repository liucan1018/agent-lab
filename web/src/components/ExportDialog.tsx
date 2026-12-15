import { Check, Copy, Download } from "lucide-react";
import { useEffect, useState } from "react";
import type { AgentStore } from "../store/useAgentStore";
import type { SessionExportResponse } from "../types/protocol";

interface ExportDialogProps {
  store: AgentStore;
  sessionId: string;
  onClose: () => void;
}

export function ExportDialog({ store, sessionId, onClose }: ExportDialogProps) {
  const [includeReasoning, setIncludeReasoning] = useState(false);
  const [includeToolOutputs, setIncludeToolOutputs] = useState(false);
  const [includeAttachments, setIncludeAttachments] = useState(false);
  const [preview, setPreview] = useState<SessionExportResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError("");
    void store.api
      .exportSession(sessionId, {
        includeReasoning,
        includeToolOutputs,
        includeAttachments,
      })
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
  }, [store.api, sessionId, includeReasoning, includeToolOutputs, includeAttachments]);

  function downloadFile() {
    if (!preview) return;
    const blob = new Blob([preview.markdown], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = preview.filename;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
    store.pushNotice("info", `已导出 ${preview.filename}`);
    onClose();
  }

  async function copyMarkdown() {
    if (!preview) return;
    try {
      await navigator.clipboard.writeText(preview.markdown);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      store.pushNotice("warn", "复制失败");
    }
  }

  return (
    <div className="v04-export-modal">
      <p className="v04-muted">默认排除推理过程、工具原始输出和附件正文，并对疑似凭据进行本地脱敏。</p>
      <div className="v04-checkbox-row">
        <label>
          <input
            type="checkbox"
            checked={includeReasoning}
            onChange={(e) => setIncludeReasoning(e.target.checked)}
          />
          包含推理过程
        </label>
        <label>
          <input
            type="checkbox"
            checked={includeToolOutputs}
            onChange={(e) => setIncludeToolOutputs(e.target.checked)}
          />
          包含工具原始输出
        </label>
        <label>
          <input
            type="checkbox"
            checked={includeAttachments}
            onChange={(e) => setIncludeAttachments(e.target.checked)}
          />
          包含附件与引用正文
        </label>
      </div>
      {error && <div className="panel-alert danger">{error}</div>}
      {loading && <p className="v04-muted">正在生成导出预览…</p>}
      {preview && !loading && (
        <>
          <div className="v04-export-scope">
            <span>
              文件：<code>{preview.filename}</code> · {preview.message_count} 条消息 ·{" "}
              {Math.max(1, Math.round(preview.size_bytes / 1024))} KB
            </span>
            {preview.excluded_summary.length > 0 && <small>{preview.excluded_summary.join(" · ")}</small>}
          </div>
          <pre className="v04-export-preview">{preview.markdown}</pre>
          <div className="revert-actions">
            <button type="button" className="btn" onClick={onClose}>
              取消
            </button>
            <button type="button" className="btn" onClick={() => void copyMarkdown()}>
              {copied ? <Check /> : <Copy />}
              {copied ? "已复制" : "复制 Markdown"}
            </button>
            <button type="button" className="btn btn-primary" onClick={downloadFile}>
              <Download />
              下载 .md
            </button>
          </div>
        </>
      )}
    </div>
  );
}
