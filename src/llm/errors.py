"""LLM 层共享异常类型（打破 credentials 与 auth 子包循环依赖）。"""

from __future__ import annotations


class CredentialError(ValueError):
    """凭据缺失、格式无效或与目标端点不匹配。"""


__all__ = ["CredentialError"]
