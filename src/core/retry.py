"""识别模型请求中的临时错误，按服务端建议或带随机抖动的指数退避策略重试。"""

from __future__ import annotations

from dataclasses import dataclass
import random
import re
from typing import Any

_RETRYABLE_REGEX = re.compile(
    r"overloaded|currently experiencing high demand|rate.?limit|too many requests|"
    r"\b(?:429|500|502|503|504|520|524)\b|service.?unavailable|server.?error|internal.?error|"
    r"provider.?returned.?error|exceeded request buffer limit|network.?error|connection.?error|"
    r"connection.?refused|connection.?lost|fetch failed|getaddrinfo|enotfound|eai_again|"
    r"timed?\s*out|timeout|reset before headers|socket hang up|peer closed connection",
    re.IGNORECASE,
)

_NON_RETRYABLE_REGEX = re.compile(
    r"gousagelimiterror|freeusagelimiterror|monthly usage limit reached|"
    r"available balance|insufficient_quota|out of budget|quota exceeded|billing|"
    r"authentication fails|invalid api key|invalid_api_key|unauthorized|"
    r"permission denied|permission_denied|bad request|invalid request",
    re.IGNORECASE,
)


@dataclass(slots=True)
class AutoRetryPolicy:
    """配置模型请求的重试次数和等待时间。"""

    max_retries: int = 3
    base_delay_ms: float = 2000.0
    max_delay_ms: float = 30000.0
    jitter: float = 0.2

    def is_retryable(self, exc: Exception) -> bool:
        return is_retryable_error(exc)

    def compute_delay_ms(self, attempt: int, retry_after: float | None = None) -> float:
        """返回等待毫秒数。优先使用服务端建议的秒数，等待时间不超过配置上限。"""
        if retry_after is not None and retry_after > 0:
            try:
                return float(min(retry_after * 1000.0, self.max_delay_ms))
            except Exception:
                return 0.0

        factor = 2 ** max(0, attempt - 1)
        nominal_delay = self.base_delay_ms * factor

        # 错开并发请求的重试时间，避免同时再次触发限流。
        if self.jitter > 0:
            jitter_delta = nominal_delay * self.jitter
            delay = nominal_delay + random.uniform(-jitter_delta, jitter_delta)
        else:
            delay = nominal_delay

        clamped = delay
        if clamped < 0.0:
            clamped = 0.0
        elif clamped > self.max_delay_ms:
            clamped = self.max_delay_ms
        try:
            return float(clamped)
        except Exception:
            return 0.0


def is_retryable_error(exc: Exception) -> bool:
    """结合错误内容、HTTP 状态码和异常类型判断是否重试。"""
    err_str = str(exc)

    # 额度耗尽也可能返回 429，应先排除无法通过等待恢复的错误。
    if _NON_RETRYABLE_REGEX.search(err_str):
        return False

    raw_status = getattr(exc, "status_code", None)
    if isinstance(raw_status, int):
        status_code: int | None = raw_status
    else:
        resp = getattr(exc, "response", None)
        resp_status = getattr(resp, "status_code", None)
        status_code = resp_status if isinstance(resp_status, int) else None

    if status_code is not None:
        if status_code in {400, 401, 403, 404, 422}:
            return False
        if status_code == 429:
            return True
        if status_code >= 500:
            return True

    exc_type_name = type(exc).__name__
    if any(
        k in exc_type_name
        for k in (
            "ConnectError",
            "ConnectTimeout",
            "ReadTimeout",
            "PoolTimeout",
            "RemoteProtocolError",
            "ConnectionResetError",
            "BrokenPipeError",
            "APIConnectionError",
            "RateLimitError",
            "InternalServerError",
        )
    ):
        return True

    return bool(_RETRYABLE_REGEX.search(err_str))


def extract_retry_after(exc: Exception) -> float | None:
    """将响应头中的重试间隔统一换算为秒，优先读取 retry-after-ms。"""
    response: Any = getattr(exc, "response", None)
    if response is None:
        return None

    headers: Any = getattr(response, "headers", None)
    if not headers or not hasattr(headers, "get"):
        return None

    val_ms = headers.get("retry-after-ms")
    if val_ms:
        try:
            return float(val_ms) / 1000.0
        except (ValueError, TypeError):
            pass

    val_sec = headers.get("retry-after")
    if val_sec:
        try:
            return float(val_sec)
        except (ValueError, TypeError):
            pass

    return None
