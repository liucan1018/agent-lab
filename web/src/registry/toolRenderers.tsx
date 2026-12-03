import React from "react";
import type { TimelineToolCall } from "../types/protocol";

export interface ToolRendererProps {
  toolCall: TimelineToolCall;
}

export type ToolRendererComponent = React.FC<ToolRendererProps>;

const registry = new Map<string, ToolRendererComponent>();

/** 注册自定义工具结果渲染器（同名覆盖，便于插件/业务按需拓展）。 */
export function registerToolRenderer(toolName: string, renderer: ToolRendererComponent): void {
  registry.set(toolName, renderer);
}

/** 获取指定工具的渲染器，未注册时回退至默认渲染器。 */
export function getToolRenderer(toolName: string): ToolRendererComponent {
  return registry.get(toolName) ?? DefaultToolRenderer;
}

/** 通用默认渲染器：展示执行中局部输出或最终结果。 */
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

/** 面向 edit_file 的 Unified Diff 着色渲染器。 */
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

/** 面向 bash 命令的终端视图渲染器。 */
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

/** 注册默认内置工具渲染器。 */
export function registerBuiltinToolRenderers(): void {
  registerToolRenderer("edit_file", DiffToolRenderer);
  registerToolRenderer("bash", BashToolRenderer);
}
