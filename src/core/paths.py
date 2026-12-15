"""工作区内运行状态的默认存储路径。"""

from pathlib import Path


WORKSPACE_STATE_DIR = ".agent-lab"
LEGACY_STATE_DIR = ".my_agent_core"


def workspace_state_path(workspace: Path, name: str) -> Path:
    """优先使用新目录，仅在新路径不存在时回退到已有的旧路径。"""
    current = workspace / WORKSPACE_STATE_DIR / name
    legacy = workspace / LEGACY_STATE_DIR / name
    return legacy if not current.exists() and legacy.exists() else current


def workspace_from_session_path(path: Path) -> Path:
    """根据会话文件所在目录推断工作区。"""
    for parent in path.parents:
        if (
            parent.name.casefold() == "sessions"
            and parent.parent.name.casefold() in (WORKSPACE_STATE_DIR, LEGACY_STATE_DIR)
        ):
            return parent.parent.parent
    return path.parent
