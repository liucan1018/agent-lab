"""Antigravity 配额查询。"""

from __future__ import annotations

from dataclasses import dataclass
import math

import httpx

from .antigravity import ANTIGRAVITY_USER_AGENT, DEFAULT_ANTIGRAVITY_ENDPOINT, AntigravityCredentials


@dataclass
class QuotaBucket:
    bucket_id: str
    display_name: str
    remaining_fraction: float
    reset_time: str | None = None

    @property
    def remaining_percent(self) -> int:
        return int(round(max(0.0, min(1.0, self.remaining_fraction)) * 100))


def retrieve_user_quota_summary(creds: AntigravityCredentials) -> list[QuotaBucket]:
    try:
        response = httpx.post(f"{DEFAULT_ANTIGRAVITY_ENDPOINT}/v1internal:retrieveUserQuotaSummary",
                              headers={"Authorization": f"Bearer {creds.access_token}",
                                       "x-goog-user-project": creds.project_id,
                                       "User-Agent": ANTIGRAVITY_USER_AGENT}, json={}, timeout=10.0)
        response.raise_for_status()
        data = response.json()
        buckets: list[QuotaBucket] = []
        for group in data.get("groups", []):
            for b in group.get("buckets", []):
                fraction = float(b.get("remainingFraction", 0))
                if not math.isfinite(fraction):
                    raise ValueError("Invalid quota fraction")
                buckets.append(
                    QuotaBucket(
                        bucket_id=b.get("bucketId", ""),
                        display_name=b.get("displayName", ""),
                        remaining_fraction=fraction,
                        reset_time=b.get("resetTime"),
                    )
                )
        return buckets
    except (httpx.HTTPError, ValueError, TypeError, AttributeError):
        raise RuntimeError("Antigravity quota request failed") from None
