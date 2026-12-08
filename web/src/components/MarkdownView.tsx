import React, { useState } from "react";

interface MarkdownViewProps {
  text: string;
}

function isSafeLinkUrl(raw: string): boolean {
  const trimmed = raw.trim().toLowerCase();
  return (
    trimmed.startsWith("https://") ||
    trimmed.startsWith("http://") ||
    trimmed.startsWith("mailto:") ||
    trimmed.startsWith("/") ||
    trimmed.startsWith("#")
  );
}

function renderInline(line: string): React.ReactNode[] {
  const nodes: React.ReactNode[] = [];
  const pattern = /(`[^`]+`|\*\*[^*]+\*\*|\[[^\]]+\]\([^)]+\)|\*[^*\s][^*]*\*)/g;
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
    } else if (token.startsWith("[")) {
      const sep = token.indexOf("](");
      const label = token.slice(1, sep);
      const href = token.slice(sep + 2, -1).trim();
      if (isSafeLinkUrl(href)) {
        nodes.push(
          <a key={match.index} href={href} target="_blank" rel="noopener noreferrer">
            {label}
          </a>,
        );
      } else {
        nodes.push(token);
      }
    } else if (token.startsWith("*")) {
      nodes.push(<em key={match.index}>{token.slice(1, -1)}</em>);
    }
    lastIndex = match.index + token.length;
  }

  if (lastIndex < line.length) {
    nodes.push(line.slice(lastIndex));
  }
  return nodes;
}

const CodeBlock: React.FC<{ lang: string; code: string; streaming?: boolean }> = ({
  lang,
  code,
  streaming = false,
}) => {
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
        <span>
          {lang || "text"}
          {streaming ? " · 输出中" : ""}
        </span>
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

/** 轻量安全、支持未闭合流式代码块的 Markdown 渲染器（零外部依赖）。 */
export const MarkdownView: React.FC<MarkdownViewProps> = ({ text }) => {
  if (!text) return null;

  const blocks: React.ReactNode[] = [];
  const lines = text.split(/\r?\n/);
  let blockKey = 0;
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();

    if (!trimmed) {
      i += 1;
      continue;
    }

    // 1. 围栏代码块（同时支持 3+ 反引号、带附加属性的 info string 与流式未闭合块）
    const fenceOpen = /^(`{3,})(.*)$/.exec(trimmed);
    if (fenceOpen) {
      const fenceTicks = fenceOpen[1];
      const info = (fenceOpen[2] ?? "").trim();
      const lang = info.split(/\s+/)[0] ?? "";
      const closeRe = new RegExp(`^\`{${fenceTicks.length},}\\s*$`);
      const codeLines: string[] = [];
      let closed = false;
      i += 1;
      while (i < lines.length) {
        if (closeRe.test(lines[i].trim())) {
          closed = true;
          i += 1;
          break;
        }
        codeLines.push(lines[i]);
        i += 1;
      }
      blocks.push(
        <CodeBlock
          key={`code-${blockKey++}`}
          lang={lang}
          code={codeLines.join("\n")}
          streaming={!closed}
        />,
      );
      continue;
    }

    // 2. 标题 (# ~ ######)
    const headingMatch = /^(#{1,6})\s+(.+)$/.exec(trimmed);
    if (headingMatch) {
      const level = headingMatch[1].length;
      const content = renderInline(headingMatch[2]);
      const tag = `h${Math.min(6, Math.max(1, level))}` as "h1" | "h2" | "h3" | "h4" | "h5" | "h6";
      blocks.push(
        React.createElement(
          tag,
          { key: `h-${blockKey++}`, style: { margin: "8px 0 4px", lineHeight: 1.35 } },
          content,
        ),
      );
      i += 1;
      continue;
    }

    // 3. 引用块 (>)
    if (/^>\s?/.test(trimmed)) {
      const quoteLines: string[] = [];
      while (i < lines.length && /^>\s?/.test(lines[i].trim())) {
        quoteLines.push(lines[i].trim().replace(/^>\s?/, ""));
        i += 1;
      }
      blocks.push(
        <blockquote
          key={`bq-${blockKey++}`}
          style={{
            margin: "6px 0",
            padding: "4px 10px",
            borderLeft: "3px solid var(--border)",
            color: "var(--text-muted)",
          }}
        >
          {quoteLines.map((ql, idx) => (
            <React.Fragment key={idx}>
              {idx > 0 && <br />}
              {renderInline(ql)}
            </React.Fragment>
          ))}
        </blockquote>,
      );
      continue;
    }

    // 4. 无序列表
    if (/^[-*]\s+/.test(trimmed)) {
      const items: string[] = [];
      while (i < lines.length && /^[-*]\s+/.test(lines[i].trim())) {
        items.push(lines[i].trim().replace(/^[-*]\s+/, ""));
        i += 1;
      }
      blocks.push(
        <ul key={`ul-${blockKey++}`}>
          {items.map((item, idx) => (
            <li key={idx}>{renderInline(item)}</li>
          ))}
        </ul>,
      );
      continue;
    }

    // 5. 有序列表
    if (/^\d+\.\s+/.test(trimmed)) {
      const items: string[] = [];
      while (i < lines.length && /^\d+\.\s+/.test(lines[i].trim())) {
        items.push(lines[i].trim().replace(/^\d+\.\s+/, ""));
        i += 1;
      }
      blocks.push(
        <ol key={`ol-${blockKey++}`}>
          {items.map((item, idx) => (
            <li key={idx}>{renderInline(item)}</li>
          ))}
        </ol>,
      );
      continue;
    }

    // 6. 普通段落（遇到空行或块级语法终止）
    const paraLines: string[] = [];
    while (i < lines.length) {
      const curTrim = lines[i].trim();
      if (
        !curTrim ||
        /^```/.test(curTrim) ||
        /^#{1,6}\s+/.test(curTrim) ||
        /^>\s?/.test(curTrim) ||
        /^[-*]\s+/.test(curTrim) ||
        /^\d+\.\s+/.test(curTrim)
      ) {
        break;
      }
      paraLines.push(lines[i]);
      i += 1;
    }
    if (paraLines.length === 0 && i < lines.length) {
      // 兜底消费当前行，防止任何块级正则边界不一致导致死循环
      paraLines.push(lines[i]);
      i += 1;
    }
    if (paraLines.length > 0) {
      blocks.push(
        <p key={`p-${blockKey++}`}>
          {paraLines.map((pl, idx) => (
            <React.Fragment key={idx}>
              {idx > 0 && <br />}
              {renderInline(pl)}
            </React.Fragment>
          ))}
        </p>,
      );
    }
  }

  return <div className="md-body">{blocks}</div>;
};
