"""工具输出的原子落盘和会话摘要读写。"""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from llm.models import Message

if TYPE_CHECKING:
    from core.session import Session

    from .manager import ContextManager

DEFAULT_TOOL_OUTPUT_MAX_CHARS = 20_000


def _persist_tool_result(results_dir: Path, content: str) -> Path:
    data = content.encode("utf-8")
    directory = results_dir.resolve()
    path = directory / f"{hashlib.sha256(data).hexdigest()}.txt"
    if path.is_symlink():
        raise OSError("Tool result path is a symbolic link")
    if path.is_file():
        return path

    directory.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=directory, prefix=".tool-result-", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(data)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return path


def budget_tool_results(
    messages: list[Message],
    max_chars: int = DEFAULT_TOOL_OUTPUT_MAX_CHARS,
    results_dir: Path | None = None,
) -> list[Message]:
    """将超长工具输出按内容哈希保存，在请求视图中使用预览。

    落盘失败（results_dir 为 None / IO 错误）→ 保留原 content（降级）。
    """
    result = list(messages)
    for i, m in enumerate(result):
        if m.role != "tool" or not isinstance(m.content, str) or len(m.content) <= max_chars:
            continue
        if results_dir is None:
            continue
        try:
            path = _persist_tool_result(results_dir, m.content)
        except (OSError, RuntimeError, UnicodeError):
            continue  # 降级：保留原 content
        result[i] = result[i].model_copy(
            update={
                "content": f"<persisted-output>\nFull: {path}\nPreview:\n{m.content[:2000]}\n</persisted-output>",
            }
        )
    return result


class ContextSessionBridge:
    """ContextManager ↔ Session 持久化桥：缓存 entry 的读写、工具输出落盘目录。

    ContextManager 保持纯视图逻辑（不 import session）；本类负责 context 缓存
    与 session 树的相互转换。Agent 只调本类方法，不碰桥内部。
    """

    def __init__(self, session: Session):
        self.session = session

    def results_dir(self) -> Path | None:
        """在会话文件旁为单个会话划分工具结果目录。"""
        base = self.session.path.parent / "tool-results"
        directory = base / self.session.path.name
        try:
            resolved = directory.resolve()
            if not resolved.is_relative_to(base.resolve()):
                return None
            return directory
        except (OSError, RuntimeError):
            return None

    def restore_cache(self, ctx: ContextManager) -> None:
        """session 最新缓存 entry → ctx（免重算）。无缓存则不动。"""
        cache = self.session.get_latest_compaction_cache()
        if cache:
            ctx.restore_cache(**cache)

    def write_compaction(self, ctx: ContextManager) -> None:
        """ctx.pending_compaction → session 缓存 entry + floor。无压缩则不动。"""
        info = ctx.pending_compaction
        if info is None:
            return
        self.session.add_summary_cache(
            info.summary,
            covered_count=info.covered_count,
            retained_tail=info.retained_tail,
            tokens_before=info.tokens_before,
            summary_usage=info.summary_usage,
            summary_model=info.summary_model,
        )
