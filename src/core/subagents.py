"""读取子代理定义，生成可供主模型选择的子代理清单。"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from core.skills import parse_frontmatter_raw


@dataclass(frozen=True)
class Subagent:
    """文件头提供名称和描述，正文作为子代理自己的系统提示。"""

    name: str
    description: str
    content: str
    file_path: Path
    model: str | None = None  # 未指定时沿用模型客户端的默认配置。
    effort: str | None = (
        None  # 暂时只解析此字段，模型客户端尚未统一推理强度参数。
    )
    max_turns: int | None = None  # 未指定时继承父代理的轮次上限。
    tools: tuple[str, ...] | None = None  # 未指定时不额外限制可继承的工具。
    disallowed_tools: tuple[str, ...] = ()
    skills: tuple[str, ...] | None = None  # 只将指定技能的清单加入系统提示。


DEFAULT_SUBAGENT_SYSTEM = "You are a subagent. Complete the given task independently, then summarize your findings."
DEFAULT_SUBAGENT = Subagent(
    name="default",
    description="A general-purpose subagent for standalone tasks.",
    content=DEFAULT_SUBAGENT_SYSTEM,
    file_path=Path("<builtin>"),
)


def _split_csv(value: object) -> tuple[str, ...] | None:
    """文件头中的列表字段兼容 YAML 列表、列表形式的字符串和逗号分隔的名称。"""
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
    """按名称索引子代理，后加载的同名定义覆盖先前定义。"""

    def __init__(
        self,
        dirs: Sequence[str | Path] | None = None,
        extra_dirs: Sequence[str | Path] | None = None,
    ):
        """默认扫描 .agents/agents，空列表禁用默认扫描。额外目录仍会加载。"""
        self.subagents: dict[str, Subagent] = {}
        if dirs is None:
            dirs = [Path.cwd() / ".agents" / "agents"]
        for root in dirs:
            self._discover_dir(Path(root))
        if extra_dirs:
            for root in extra_dirs:
                self._discover_dir(Path(root))

    def _discover_dir(self, root: Path) -> None:
        """仅扫描目录下的 Markdown 文件，跳过说明文件和隐藏文件。"""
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
        """文件不可读或缺少描述时跳过该定义。"""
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
        """生成包含名称和描述的子代理清单，没有可用定义时返回空字符串。"""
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
