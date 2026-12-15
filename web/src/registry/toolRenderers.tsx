import React from "react";
import type { TimelineToolCall } from "../types/protocol";

export interface ToolRendererProps {
  toolCall: TimelineToolCall;
}

export type ToolRendererComponent = React.FC<ToolRendererProps>;

const registry = new Map<string, ToolRendererComponent>();

/** 同名注册会覆盖原渲染器，允许扩展替换内置实现。 */
export function registerToolRenderer(toolName: string, renderer: ToolRendererComponent): void {
  registry.set(toolName, renderer);
}

/** 未注册的工具使用默认渲染器。 */
export function getToolRenderer(toolName: string): ToolRendererComponent {
  return registry.get(toolName) ?? DefaultToolRenderer;
}

/** 最终结果到达前展示执行中的局部输出。 */
export const DefaultToolRenderer: ToolRendererComponent = ({ toolCall }) => {
  const output = toolCall.result ?? toolCall.partial_result ?? "";
  if (!output) {
    return (
      <div className="tool-pre" style={{ color: "var(--text-muted)" }}>
        {toolCall.status === "running" ? "执行中..." : "(无输出)"}
      </div>
    );
  }
  return <pre className="tool-pre">{output}</pre>;
};

/** 按统一差异格式标出 edit_file 的增删行。 */
export const DiffToolRenderer: ToolRendererComponent = ({ toolCall }) => {
  const output = toolCall.result ?? toolCall.partial_result ?? "";
  if (!output) {
    return <DefaultToolRenderer toolCall={toolCall} />;
  }
  const lines = output.split(/\r?\n/);
  return (
    <div className="tool-pre">
      {lines.map((line, idx) => {
        let cls = "diff-line";
        if (line.startsWith("+") && !line.startsWith("+++")) cls += " add";
        else if (line.startsWith("-") && !line.startsWith("---")) cls += " del";
        else if (line.startsWith("@@")) cls += " hunk";
        return (
          <span key={idx} className={cls}>
            {line || " "}
          </span>
        );
      })}
    </div>
  );
};

export const BashToolRenderer: ToolRendererComponent = ({ toolCall }) => {
  const cmd = typeof toolCall.args.command === "string" ? toolCall.args.command : "";
  const output = toolCall.result ?? toolCall.partial_result ?? "";
  return (
    <div>
      {cmd && (
        <div style={{ marginBottom: 6, color: "var(--accent)", fontWeight: 600 }}>
          $ {cmd}
        </div>
      )}
      <pre className="tool-pre">
        {output || (toolCall.status === "running" ? "命令执行中..." : "(退出无输出)")}
      </pre>
    </div>
  );
};

export function registerBuiltinToolRenderers(): void {
  registerToolRenderer("edit_file", DiffToolRenderer);
  registerToolRenderer("bash", BashToolRenderer);
}
