"""Single-owner JWT authentication and WAHA HMAC-SHA256 webhook verification."""

from __future__ import annotations

import hashlib
import hmac
from datetime import datetime, timedelta, timezone

import jwt
from fastapi import Depends, HTTPException, Header, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.config import Settings, get_settings

_bearer = HTTPBearer(auto_error=False)


def create_token(
    subject: str,
    token_type: str,
    settings: Settings,
    expires_delta: timedelta,
) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": subject,
        "type": token_type,
        "iat": int(now.timestamp()),
        "exp": int((now + expires_delta).timestamp()),
    }
    return jwt.encode(payload, settings.jwt_secret_key, algorithm=settings.jwt_algorithm)


def create_token_pair(username: str, settings: Settings) -> dict[str, str]:
    access = create_token(
        subject=username,
        token_type="access",
        settings=settings,
        expires_delta=timedelta(minutes=settings.access_token_expire_minutes),
    )
    refresh = create_token(
        subject=username,
        token_type="refresh",
        settings=settings,
        expires_delta=timedelta(days=settings.refresh_token_expire_days),
    )
    return {"access_token": access, "refresh_token": refresh, "token_type": "bearer"}


def verify_token(token: str, expected_type: str, settings: Settings) -> str:
    try:
        payload = jwt.decode(token, settings.jwt_secret_key, algorithms=[settings.jwt_algorithm])
    except jwt.PyJWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail=f"Invalid or expired token: {exc}"
        ) from exc
    if payload.get("type") != expected_type:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token type."
        )
    sub = payload.get("sub")
    if not sub:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing token subject.")
    return str(sub)


def verify_owner_credentials(username: str, password: str, settings: Settings) -> bool:
    user_ok = hmac.compare_digest(username.strip().lower(), settings.owner_username.strip().lower())
    pass_ok = hmac.compare_digest(password, settings.owner_password)
    return user_ok and pass_ok


async def require_owner(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
    settings: Settings = Depends(get_settings),
) -> str:
    if credentials is None or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing bearer token."
        )
    return verify_token(credentials.credentials, expected_type="access", settings=settings)


def verify_waha_hmac(raw_body: bytes, signature_header: str | None, secret: str) -> bool:
    """Verify WAHA X-Webhook-Hmac supporting both HMAC-SHA512 (WAHA Core default) and HMAC-SHA256."""
    if not secret:
        return True
    if not signature_header:
        return False
    provided = signature_header.strip().lower()
    for prefix in ("sha512=", "sha256="):
        if provided.startswith(prefix):
            provided = provided[len(prefix) :]
    expected_512 = hmac.new(secret.encode("utf-8"), raw_body, hashlib.sha512).hexdigest()
    expected_256 = hmac.new(secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(provided, expected_512) or hmac.compare_digest(provided, expected_256)
