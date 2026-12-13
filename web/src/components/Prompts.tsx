import {
  ArrowUpRight,
  BookOpen,
  Bug,
  CodeXml,
  FlaskConical,
  GitPullRequest,
  Map,
  Workflow,
  Zap,
} from "lucide-react";

const prompts = [
  {
    name: "探索项目",
    icon: Map,
    color: "#388567",
    text: "梳理当前项目的目录结构和核心模块，说明主要入口和一条典型的调用路径。",
  },
  {
    name: "审查代码",
    icon: GitPullRequest,
    color: "#9262c1",
    text: "审查工作区中尚未提交的改动，按影响程度列出潜在问题、对应文件和修复建议。",
  },
  {
    name: "编写测试",
    icon: FlaskConical,
    color: "#377dc6",
    text: "检查现有测试，找出覆盖不足的关键逻辑，补充边界条件测试并运行验证。",
  },
  {
    name: "排查问题",
    icon: Bug,
    color: "#d87837",
    text: "请帮我定位以下问题，先分析复现步骤和可能原因，再给出最小修复方案。\n\n问题描述：",
  },
  {
    name: "重构模块",
    icon: CodeXml,
    color: "#388567",
    text: "找出下面模块中最影响维护的重复逻辑，保持对外接口不变，重构并验证。\n\n模块：",
  },
  {
    name: "完善文档",
    icon: BookOpen,
    color: "#377dc6",
    text: "对照实际代码检查 README 的安装说明和示例，修复失效的命令、链接和过时的描述。",
  },
  {
    name: "性能分析",
    icon: Zap,
    color: "#d87837",
    text: "分析项目中可能的性能瓶颈，说明如何测量，并优先给出低风险的优化建议。",
  },
  {
    name: "绘制流程",
    icon: Workflow,
    color: "#9262c1",
    text: "用 Mermaid 时序图展示一次典型请求的处理流程，标出关键函数和数据传递关系。",
  },
];

export function Prompts({ all = false, onPick }: { all?: boolean; onPick: (value: string) => void }) {
  return (
    <div className={all ? "prompt-library" : "quick-prompts"}>
      {prompts.slice(0, all ? prompts.length : 4).map(({ name, icon: Icon, color, text }) => (
        <button key={name} title={text} onClick={() => onPick(text)}>
          <Icon color={color} />
          <span>
            {name}
            {all && <small>{text}</small>}
          </span>
          {all && <ArrowUpRight />}
        </button>
      ))}
    </div>
  );
}
