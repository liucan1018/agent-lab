"""发现工作区技能，生成供模型选择的清单和显式调用时使用的正文。"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import escape as _xml_escape
from xml.sax.saxutils import quoteattr as _xml_quoteattr

import yaml


@dataclass(frozen=True)
class Skill:
    """技能名称优先取自 YAML 文件头，缺省时使用目录名。"""

    name: str
    description: str
    content: str
    file_path: Path  # 显式调用时写入技能标签的来源路径。


def parse_frontmatter_raw(text: str) -> tuple[dict[str, object], str]:
    """解析 YAML 文件头并保留字段类型。缺少文件头或解析失败时，将全文作为正文返回。"""
    normalized = text.replace("\r\n", "\n")
    header = "---\n"
    if not normalized.startswith(header):
        return {}, text
    end = normalized.find("\n---\n", len(header))
    delimiter_len = len("\n---\n")
    if end == -1 and normalized.endswith("\n---"):
        end = len(normalized) - len("\n---")
        delimiter_len = len("\n---")
    if end == -1:
        return {}, text
    block = normalized[len(header) : end]
    body = normalized[end + delimiter_len :].strip()
    try:
        fields = yaml.safe_load(block)
    except yaml.YAMLError:
        return {}, text
    if not isinstance(fields, dict):
        return {}, text
    return {str(k): v for k, v in fields.items()}, body


def parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """将文件头字段转为字符串，略过值为 None 的字段。"""
    raw, body = parse_frontmatter_raw(text)
    if not raw:
        return {}, body
    return {k: str(v) for k, v in raw.items() if v is not None}, body


class SkillManager:
    """按名称索引技能，忽略隐藏子目录和缺少描述的技能。"""

    def __init__(
        self,
        dirs: Sequence[str | Path] | None = None,
        extra_dirs: Sequence[str | Path] | None = None,
    ):
        """默认扫描 .agents/skills，空列表禁用默认扫描。额外目录始终追加到扫描范围。"""
        self.skills: dict[str, Skill] = {}
        if dirs is None:
            dirs = [Path.cwd() / ".agents" / "skills"]
        for root in dirs:
            self._discover_dir(Path(root))
        if extra_dirs:
            for root in extra_dirs:
                self._discover_dir(Path(root))

    def _discover_dir(self, root: Path) -> None:
        """查找根目录及其直接子目录下的 SKILL.md。"""
        if not root.is_dir():
            return
        root_skill = root / "SKILL.md"
        if root_skill.is_file():
            skill = self._load_one(root_skill)
            if skill is not None:
                self.skills[skill.name] = skill

        for child in sorted(root.iterdir()):
            if not child.is_dir() or child.name.startswith("."):
                continue
            skill_file = child / "SKILL.md"
            if not skill_file.is_file():
                continue
            skill = self._load_one(skill_file)
            if skill is not None:
                self.skills[skill.name] = skill

    def _load_one(self, path: Path) -> Skill | None:
        """文件不可读或缺少描述时跳过该技能。"""
        try:
            text = path.read_text(encoding="utf-8-sig")
        except OSError:
            return None
        meta, body = parse_frontmatter(text)
        description = meta.get("description")
        if not description:
            return None
        name = (meta.get("name") or "").strip() or path.parent.name
        return Skill(name=name, description=description, content=body, file_path=path)

    def get(self, name: str) -> Skill | None:
        return self.skills.get(name)

    def list(self) -> list[Skill]:
        """按发现顺序返回技能。"""
        return list(self.skills.values())

    def __len__(self) -> int:
        return len(self.skills)

    def __contains__(self, name: str) -> bool:
        return name in self.skills

    def format_prompt(self, names: Sequence[str] | None = None) -> str:
        """生成系统提示中的技能清单。子代理可按名称选取子集，未知名称会被忽略。"""
        skills = (self.skills[n] for n in names if n in self.skills) if names is not None else self.skills.values()
        parts = ["<available_skills>"]
        for s in skills:
            parts.append("  <skill>")
            parts.append(f"    <name>{_xml_escape(s.name)}</name>")
            parts.append(f"    <description>{_xml_escape(s.description)}</description>")
            parts.append("  </skill>")
        if len(parts) == 1:
            return ""
        parts.append("</available_skills>")
        return "\n".join(parts)

    def format_invocation(self, name: str, instructions: str = "") -> str:
        """将技能正文和来源路径封装为技能标签，再附上本次指令。未知名称会触发 ValueError。"""
        skill = self.get(name)
        if skill is None:
            available = ", ".join(sorted(self.skills)) or "(none)"
            raise ValueError(f"Unknown skill '{name}'. Available: {available}")
        block = (
            f"<skill name={_xml_quoteattr(skill.name)} "
            f"location={_xml_quoteattr(str(skill.file_path))}>\n"
            f"{skill.content}\n</skill>"
        )
        return f"{block}\n\n{instructions}" if instructions else block
