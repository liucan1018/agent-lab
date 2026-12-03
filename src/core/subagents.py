"""subagent 机制：数据模型 + 仓储发现 + 清单格式化（对标 Claude Code 生态 agent 定义）。

SubagentManager 为 Repository 形态（对标 SkillManager）：构造即发现 agents/*.md，
按名索引，清单格式化进 system prompt。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from core.skills import parse_frontmatter_raw


@dataclass(frozen=True)
class Subagent:
    """一个子代理定义：name 来自 frontmatter（缺省文件名），description 供主模型
    触发选择，content 是正文（= 子代理 system prompt，不收父 system prompt）。"""

    name: str
    description: str
    content: str
    file_path: Path
    model: str | None = None  # 缺省 inherit = 继承父模型
    effort: str | None = (
        None  # v1 解析但不消费（SDK 无统一 effort 参数，端到端映射留 LLM 层演进）
    )
    max_turns: int | None = None  # maxTurns（缺省继承父 max_turns）
    tools: tuple[str, ...] | None = None  # 白名单；None=继承父全部
    disallowed_tools: tuple[str, ...] = ()  # 黑名单
    skills: tuple[str, ...] | None = None  # 子代理 skill 名（清单拼 system）


DEFAULT_SUBAGENT_SYSTEM = "You are a subagent. Complete the given task independently, then summarize your findings."
DEFAULT_SUBAGENT = Subagent(
    name="default",
    description="A general-purpose subagent for standalone tasks.",
    content=DEFAULT_SUBAGENT_SYSTEM,
    file_path=Path("<builtin>"),
)


def _split_csv(value: object) -> tuple[str, ...] | None:
    """frontmatter 字段解析：支持 YAML 列表、Python repr 字符串（如 "['read', 'grep']"）或 CSV 逗号分隔字符串。"""
    if not value:
        return None
    if isinstance(value, (list, tuple, set)):
        items = tuple(str(x).strip().strip("'\"") for x in value if str(x).strip())
        return items if items else None
    if isinstance(value, str):
        val = value.strip()
        if val.startswith("[") and val.endswith("]"):
            val = val[1:-1]
        parts = tuple(
            p.strip().strip("'\"") for p in val.split(",") if p.strip().strip("'\"")
        )
        return parts if parts else None
    return None


def _parse_max_turns(value: object) -> int | None:
    """读取正整数轮次上限，其他值沿用父代理的配置。"""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if isinstance(value, str):
        try:
            turns = int(value)
            return turns if turns > 0 else None
        except ValueError:
            return None
    return None


class SubagentManager:
    """subagent 仓储：发现 agents/*.md + 按名索引 + 清单格式化。"""

    def __init__(
        self,
        dirs: Sequence[str | Path] | None = None,
        extra_dirs: Sequence[str | Path] | None = None,
    ):
        """构造即发现：None → 探测 <cwd>/.agents/agents（不存在 → 空，静默）；
        [] → 显式禁用；非空 → 只扫这些目录。extra_dirs 追加额外发现目录（如 Plugin 解构子代理目录）。"""
        self.subagents: dict[str, Subagent] = {}
        if dirs is None:
            dirs = [Path.cwd() / ".agents" / "agents"]
        for root in dirs:
            self._discover_dir(Path(root))
        if extra_dirs:
            for root in extra_dirs:
                self._discover_dir(Path(root))

    def _discover_dir(self, root: Path) -> None:
        """扫一层 *.md（不递归、不认子目录、跳过 README/隐藏文件）。同名后覆盖。"""
        if not root.is_dir():
            return
        for child in sorted(root.iterdir()):
            if child.is_dir() or child.suffix.lower() != ".md":
                continue
            if child.name.startswith(".") or child.name.lower() == "readme.md":
                continue
            sub = self._load_one(child)
            if sub is not None:
                self.subagents[sub.name] = sub

    def _load_one(self, path: Path) -> Subagent | None:
        """读单文件 → Subagent；读失败/坏 YAML/缺 description → None（静默）。"""
        try:
            text = path.read_text(encoding="utf-8-sig")
        except OSError:
            return None
        meta, body = parse_frontmatter_raw(text)
        raw_desc = meta.get("description")
        description = str(raw_desc).strip() if raw_desc is not None else ""
        if not description:
            return None
        raw_name = meta.get("name")
        name = (str(raw_name).strip() if raw_name is not None else "") or path.stem
        raw_model = meta.get("model")
        model = str(raw_model).strip() if raw_model is not None else ""
        raw_effort = meta.get("effort")
        effort = str(raw_effort).strip() if raw_effort is not None else ""
        return Subagent(
            name=name,
            description=description,
            content=body,
            file_path=path,
            model=model or None,
            effort=effort or None,
            max_turns=_parse_max_turns(meta.get("maxTurns")),
            tools=_split_csv(meta.get("tools")),
            disallowed_tools=_split_csv(meta.get("disallowedTools")) or (),
            skills=_split_csv(meta.get("skills")),
        )

    def get(self, name: str) -> Subagent | None:
        return self.subagents.get(name)

    def list(self) -> list[Subagent]:
        return list(self.subagents.values())

    def __len__(self) -> int:
        return len(self.subagents)

    def __contains__(self, name: str) -> bool:
        return name in self.subagents

    def format_prompt(self) -> str:
        """全部 agents → XML 清单块（名字 + description）；空 → 空串（进 system）。"""
        if not self.subagents:
            return ""
        parts = ["<available_agents>"]
        for s in self.subagents.values():
            parts.append("  <agent>")
            parts.append(f"    <name>{s.name}</name>")
            parts.append(f"    <description>{s.description}</description>")
            parts.append("  </agent>")
        parts.append("</available_agents>")
        return "\n".join(parts)
