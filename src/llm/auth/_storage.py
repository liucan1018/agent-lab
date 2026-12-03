"""凭据文件的原子写入；调用方负责持有对应文件锁。"""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temp_name)
    try:
        try:
            handle = os.fdopen(fd, "w", encoding="utf-8", newline="\n")
        except Exception:
            os.close(fd)
            raise
        with handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        if os.name != "nt":
            temporary.chmod(0o600)
        for delay in (0.02, 0.05, 0.1, 0.2, None):
            try:
                os.replace(temporary, path)
            except PermissionError as exc:
                # Windows can deny a replacement while another handle is open.
                if delay is None or getattr(exc, "winerror", None) not in {5, 32, 33}:
                    raise
                time.sleep(delay)
            else:
                break
    finally:
        temporary.unlink(missing_ok=True)
