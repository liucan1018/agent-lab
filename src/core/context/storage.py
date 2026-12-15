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
    """按内容哈希保存过长的工具输出。只有保存成功才在请求视图中替换为预览。"""
    result = list(messages)
    for i, m in enumerate(result):
        if m.role != "tool" or not isinstance(m.content, str) or len(m.content) <= max_chars:
            continue
        if results_dir is None:
            continue
        try:
            path = _persist_tool_result(results_dir, m.content)
        except (OSError, RuntimeError, UnicodeError):
            continue
        result[i] = result[i].model_copy(
            update={
                "content": f"<persisted-output>\nFull: {path}\nPreview:\n{m.content[:2000]}\n</persisted-output>",
            }
        )
    return result


class ContextSessionBridge:
    """在会话树和上下文管理器之间同步摘要缓存，并为工具输出分配存储目录。"""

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
        """从当前分支恢复最近的摘要缓存。"""
        cache = self.session.get_latest_compaction_cache()
        if cache:
            ctx.restore_cache(**cache)

    def write_compaction(self, ctx: ContextManager) -> None:
        """将待提交的摘要写入会话，并更新回退下限。"""
        info = ctx.pending_compaction
        if info is None:
            return
        self.session.add_summary_cache(
            info.summary,
            covered_count=info.covered_count,
            retained_tail=info.retained_tail,
            tokens_before=info.tokens_before,
            tokens_after=info.tokens_after,
            summarized_count=info.summarized_count,
            summary_usage=info.summary_usage,
            summary_model=info.summary_model,
            duration_ms=info.duration_ms,
        )
