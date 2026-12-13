"""上下文管理的公共接口。"""

from .budget import CHARS_PER_TOKEN, DEFAULT_CONTEXT_BUDGET, IMAGE_EQUIVALENT_CHARS, estimate_tokens
from .cache import SUMMARY_MESSAGE_PREFIX, CompactionInfo
from .manager import ContextManager
from .storage import DEFAULT_TOOL_OUTPUT_MAX_CHARS, ContextSessionBridge, budget_tool_results
from .summary import (
    SUMMARIZATION_PROMPT_TEMPLATE,
    SUMMARIZATION_SYSTEM_PROMPT,
    extract_file_operations,
    format_file_operations,
)

__all__ = [
    "CHARS_PER_TOKEN",
    "DEFAULT_CONTEXT_BUDGET",
    "DEFAULT_TOOL_OUTPUT_MAX_CHARS",
    "IMAGE_EQUIVALENT_CHARS",
    "SUMMARIZATION_PROMPT_TEMPLATE",
    "SUMMARIZATION_SYSTEM_PROMPT",
    "SUMMARY_MESSAGE_PREFIX",
    "CompactionInfo",
    "ContextManager",
    "ContextSessionBridge",
    "budget_tool_results",
    "estimate_tokens",
    "extract_file_operations",
    "format_file_operations",
]
