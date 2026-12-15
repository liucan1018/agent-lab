"""从插件清单或目录布局识别插件，收集技能、子代理和 MCP 配置路径。"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

PLUGIN_MANIFEST_DIRS = [".claude-plugin", ".plugin"]
PLUGIN_MANIFEST_FILE = "plugin.json"


@dataclass(frozen=True)
class PluginAuthor:
    """插件作者信息。支持字符串或字典输入。"""

    name: str
    email: str | None = None
    url: str | None = None

    @classmethod
    def from_value(cls, value: Any) -> PluginAuthor:
        if isinstance(value, str):
            m = re.match(r"^(.*?)(?:\s*<([^>]+)>)?$", value.strip())
            if m:
                name = m.group(1).strip()
                email = m.group(2).strip() if m.group(2) else None
                return cls(name=name, email=email)
            return cls(name=value)
        if isinstance(value, dict):
            return cls(
                name=value.get("name", ""),
                email=value.get("email"),
                url=value.get("url"),
            )
        return cls(name="unknown")


@dataclass(frozen=True)
class PluginManifest:
    """兼容 Claude Code 的 plugin.json 清单格式。"""

    name: str
    version: str = "1.0.0"
    description: str = ""
    author: PluginAuthor | None = None
    homepage: str | None = None
    repository: str | None = None
    license: str | None = None
    keywords: list[str] = field(default_factory=list)


@dataclass
class Plugin:
    """表示一个已发现的 Claude Code 插件包。"""

    name: str
    path: Path
    manifest: PluginManifest
    enabled: bool = True

    @classmethod
    def from_directory(cls, plugin_dir: Path | str) -> Plugin:
        """从目录加载插件，优先查找清单文件，缺失或损坏时按目录名兜底推断。"""
        p = Path(plugin_dir).resolve()
        manifest_path = None
        for m_dir in PLUGIN_MANIFEST_DIRS:
            candidate = p / m_dir / PLUGIN_MANIFEST_FILE
            if candidate.is_file():
                manifest_path = candidate
                break
        if manifest_path is None:
            root_candidate = p / PLUGIN_MANIFEST_FILE
            if root_candidate.is_file():
                manifest_path = root_candidate

        if manifest_path:
            try:
                data = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
                author = None
                if "author" in data:
                    author = PluginAuthor.from_value(data["author"])
                manifest = PluginManifest(
                    name=data.get("name") or p.name,
                    version=data.get("version", "1.0.0"),
                    description=data.get("description", ""),
                    author=author,
                    homepage=data.get("homepage"),
                    repository=data.get("repository"),
                    license=data.get("license"),
                    keywords=data.get("keywords", []),
                )
                return cls(name=manifest.name, path=p, manifest=manifest)
            except Exception as e:
                logger.warning(f"Failed to parse manifest at {manifest_path}: {e}")

        fallback_manifest = PluginManifest(
            name=p.name,
            version="1.0.0",
            description=f"Plugin loaded from {p.name}",
        )
        return cls(name=p.name, path=p, manifest=fallback_manifest)

    @property
    def skills_dir(self) -> Path | None:
        """返回技能目录：优先 skills/，次选 commands/，单技能简写直接返回插件根目录。"""
        skills = self.path / "skills"
        if skills.is_dir():
            return skills
        commands = self.path / "commands"
        if commands.is_dir():
            return commands
        if (self.path / "SKILL.md").is_file():
            return self.path
        return None

    @property
    def agents_dir(self) -> Path | None:
        agents = self.path / "agents"
        return agents if agents.is_dir() else None

    @property
    def mcp_config_path(self) -> Path | None:
        mcp = self.path / ".mcp.json"
        return mcp if mcp.is_file() else None


class PluginManager:
    """扫描插件并按资源类型提供目录或配置文件路径。"""

    def __init__(self, dirs: Sequence[str | Path] | None = None) -> None:
        """未指定目录时扫描当前工作区的 .agents/plugins，传入空列表可禁用扫描。"""
        self.plugins: dict[str, Plugin] = {}
        if dirs is None:
            default_dir = Path.cwd() / ".agents" / "plugins"
            if default_dir.is_dir():
                self._discover_from_dir(default_dir)
        elif dirs:
            for d in dirs:
                p = Path(d).resolve()
                if p.is_dir():
                    if self._is_single_plugin(p):
                        self._load_one_plugin(p)
                    else:
                        self._discover_from_dir(p)

    def _is_single_plugin(self, p: Path) -> bool:
        """判断是否为单个插件的根目录。"""
        for m_dir in PLUGIN_MANIFEST_DIRS:
            if (p / m_dir / PLUGIN_MANIFEST_FILE).is_file():
                return True
        if (p / PLUGIN_MANIFEST_FILE).is_file():
            return True
        return (
            (p / "skills").is_dir()
            or (p / "agents").is_dir()
            or (p / "commands").is_dir()
            or (p / "SKILL.md").is_file()
        )

    def _load_one_plugin(self, p: Path) -> None:
        """安全加载单个插件，隔离异常。"""
        try:
            plugin = Plugin.from_directory(p)
            self.plugins[plugin.name] = plugin
        except Exception as e:
            logger.warning(f"Failed to load plugin from {p}: {e}")

    def _discover_from_dir(self, root: Path) -> None:
        """扫描目录下的直接子目录。"""
        try:
            for item in sorted(root.iterdir()):
                if item.is_dir() and not item.name.startswith((".", "_")):
                    self._load_one_plugin(item)
        except Exception as e:
            logger.warning(f"Failed to discover plugins from {root}: {e}")

    def get_skill_dirs(self) -> list[Path]:
        return [p.skills_dir for p in self.plugins.values() if p.enabled and p.skills_dir]

    def get_subagent_dirs(self) -> list[Path]:
        return [p.agents_dir for p in self.plugins.values() if p.enabled and p.agents_dir]

    def get_mcp_config_paths(self) -> list[Path]:
        """仅返回 MCP 配置文件路径，连接由调用方建立。"""
        return [p.mcp_config_path for p in self.plugins.values() if p.enabled and p.mcp_config_path]
