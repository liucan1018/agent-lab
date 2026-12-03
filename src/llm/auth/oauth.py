"""Google OAuth token 刷新。"""

from __future__ import annotations

import os
import time

import httpx
from pydantic import SecretStr

from .schema import OAuthCredential

GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"


def refresh_google_token(credential: OAuthCredential) -> OAuthCredential:
    client_id = credential.client_id or os.environ.get("GOOGLE_OAUTH_CLIENT_ID") or os.environ.get("ANTIGRAVITY_CLIENT_ID")
    secret = credential.client_secret.get_secret_value() if credential.client_secret else (
        os.environ.get("GOOGLE_OAUTH_CLIENT_SECRET") or os.environ.get("ANTIGRAVITY_CLIENT_SECRET")
    )
    refresh = credential.refresh.get_secret_value()
    if not client_id or not secret or not refresh:
        raise RuntimeError("Google OAuth refresh requires a refresh token, client ID and client secret")
    try:
        response = httpx.post(GOOGLE_TOKEN_URL, data={
            "client_id": client_id, "client_secret": secret,
            "refresh_token": refresh, "grant_type": "refresh_token",
        }, timeout=15.0)
    except httpx.RequestError as exc:
        raise RuntimeError("Google OAuth refresh request failed") from exc
    if response.status_code != 200:
        raise RuntimeError(f"Google OAuth refresh failed (HTTP {response.status_code})")
    try:
        data = response.json()
        access = data["access_token"]
        raw_expires = data.get("expires_in", 3600)
        if isinstance(raw_expires, bool):
            raise ValueError
        seconds = int(raw_expires)
        if not isinstance(access, str) or not access.strip() or seconds <= 0:
            raise ValueError
        new_refresh = data.get("refresh_token") or refresh
        if not isinstance(new_refresh, str) or not new_refresh.strip():
            raise ValueError
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError("Google OAuth refresh returned an invalid response") from exc
    return credential.model_copy(update={
        "access": SecretStr(access), "refresh": SecretStr(new_refresh),
        "expires": int(time.time() * 1000) + seconds * 1000,
    })
