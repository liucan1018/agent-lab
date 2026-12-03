"""Default locations for workspace-owned state."""

from pathlib import Path


WORKSPACE_STATE_DIR = ".agent-lab"
LEGACY_STATE_DIR = ".my_agent_core"


def workspace_state_path(workspace: Path, name: str) -> Path:
    """Prefer current state, falling back to an existing legacy location."""
    current = workspace / WORKSPACE_STATE_DIR / name
    legacy = workspace / LEGACY_STATE_DIR / name
    return legacy if not current.exists() and legacy.exists() else current


def workspace_from_session_path(path: Path) -> Path:
    """Infer the workspace from the location of a session file."""
    for parent in path.parents:
        if (
            parent.name.casefold() == "sessions"
            and parent.parent.name.casefold() in (WORKSPACE_STATE_DIR, LEGACY_STATE_DIR)
        ):
            return parent.parent.parent
    return path.parent
