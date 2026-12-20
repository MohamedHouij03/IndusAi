"""Shared API dependencies: authentication and settings."""

from __future__ import annotations

import secrets

from fastapi import Depends, Header, HTTPException, status

from backend.config import Settings, get_settings


def settings_dependency() -> Settings:
    return get_settings()


def require_api_key(
    x_api_key: str | None = Header(default=None), settings: Settings = Depends(settings_dependency)
) -> None:
    """Every /api endpoint requires the shared API key sent by the Streamlit frontend (X-API-Key header)."""
    if not settings.api_key:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "API_KEY is not configured on the server.")
    if not x_api_key or not secrets.compare_digest(x_api_key.encode(), settings.api_key.encode()):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Authentication required.")
