"""从字面量、环境变量或显式允许的命令解析 API key。"""

from __future__ import annotations

import os
import shlex
import subprocess


def resolve_api_key(value: str, *, allow_command: bool = False, timeout: float = 10.0) -> str:
    raw = value.strip()
    if raw.startswith("!"):
        if not allow_command:
            raise ValueError("Command-based credentials require allow_command=True")
        parts = shlex.split(raw[1:].strip(), posix=os.name != "nt")
        if os.name == "nt":
            parts = [p[1:-1] if len(p) >= 2 and p.startswith('"') and p.endswith('"') else p for p in parts]
        if not parts:
            raise ValueError("Credential command is empty")
        try:
            result = subprocess.run(parts, capture_output=True, text=True, check=True, timeout=timeout)
        except (OSError, subprocess.SubprocessError):
            raise RuntimeError("Credential command failed") from None
        resolved = result.stdout.strip()
    elif raw.startswith("$"):
        name = raw[1:]
        if name.startswith("{") and name.endswith("}"):
            name = name[1:-1]
        resolved = os.environ.get(name, "")
    else:
        resolved = raw
    if not resolved.strip():
        raise ValueError("Resolved API key is empty")
    return resolved
