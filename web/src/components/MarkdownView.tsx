import React, { useState } from "react";

interface MarkdownViewProps {
  text: string;
}

function renderInline(line: string): React.ReactNode[] {
  const nodes: React.ReactNode[] = [];
  const pattern = /(`[^`]+`|\*\*[^*]+\*\*)/g;
  let lastIndex = 0;
  let match: RegExpExecArray | null;

  while ((match = pattern.exec(line)) !== null) {
    if (match.index > lastIndex) {
      nodes.push(line.slice(lastIndex, match.index));
    }
    const token = match[0];
    if (token.startsWith("`")) {
      nodes.push(<code key={match.index}>{token.slice(1, -1)}</code>);
    } else if (token.startsWith("**")) {
      nodes.push(<strong key={match.index}>{token.slice(2, -2)}</strong>);
    }
    lastIndex = match.index + token.length;
  }

  if (lastIndex < line.length) {
    nodes.push(line.slice(lastIndex));
  }
  return nodes;
}

const CodeBlock: React.FC<{ lang: string; code: string }> = ({ lang, code }) => {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      // 忽略剪贴板权限拒绝
    }
  };

  return (
    <div className="md-code-block">
      <div className="md-code-header">
        <span>{lang || "text"}</span>
        <button
          type="button"
          className="btn btn-ghost"
          style={{ padding: "1px 6px", fontSize: 11 }}
          onClick={() => void handleCopy()}
        >
          {copied ? "已复制" : "复制"}
        </button>
      </div>
      <pre>
        <code>{code}</code>
      </pre>
    </div>
  );
};

/** 轻量安全的 Markdown 渲染器，零外部依赖，适合流式增量输出。 */
export const MarkdownView: React.FC<MarkdownViewProps> = ({ text }) => {
  if (!text) return null;

  const blocks: React.ReactNode[] = [];
  const fenceRegex = /```([a-zA-Z0-9_-]*)\r?\n([\s\S]*?)```/g;
  let lastIndex = 0;
  let match: RegExpExecArray | null;
  let blockKey = 0;

  const pushProse = (prose: string) => {
    const paragraphs = prose.split(/\r?\n\r?\n/);
    for (const para of paragraphs) {
      const trimmed = para.trim();
      if (!trimmed) continue;
      const lines = trimmed.split(/\r?\n/);

      if (lines.every((l) => /^[-*]\s+/.test(l.trim()))) {
        blocks.push(
          <ul key={`ul-${blockKey++}`}>
            {lines.map((l, i) => (
              <li key={i}>{renderInline(l.trim().replace(/^[-*]\s+/, ""))}</li>
            ))}
          </ul>,
        );
      } else if (lines.every((l) => /^\d+\.\s+/.test(l.trim()))) {
        blocks.push(
          <ol key={`ol-${blockKey++}`}>
            {lines.map((l, i) => (
              <li key={i}>{renderInline(l.trim().replace(/^\d+\.\s+/, ""))}</li>
            ))}
          </ol>,
        );
      } else {
        blocks.push(
          <p key={`p-${blockKey++}`}>
            {lines.map((l, i) => (
              <React.Fragment key={i}>
                {i > 0 && <br />}
                {renderInline(l)}
              </React.Fragment>
            ))}
          </p>,
        );
      }
    }
  };

  while ((match = fenceRegex.exec(text)) !== null) {
    if (match.index > lastIndex) {
      pushProse(text.slice(lastIndex, match.index));
    }
    blocks.push(
      <CodeBlock
        key={`code-${blockKey++}`}
        lang={match[1] ?? ""}
        code={(match[2] ?? "").replace(/\r?\n$/, "")}
      />,
    );
    lastIndex = match.index + match[0].length;
  }

  if (lastIndex < text.length) {
    pushProse(text.slice(lastIndex));
  }

  return <div className="md-body">{blocks}</div>;
};
