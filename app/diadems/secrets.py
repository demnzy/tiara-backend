"""Symmetric Fernet encryption & safe masking for per-Diadem credentials stored in DB."""

from __future__ import annotations

import base64
import hashlib
from typing import Any

from cryptography.fernet import Fernet, InvalidToken

_ENC_PREFIX = "enc:v1:"
_MASK_PREFIX = "••••"


def _fernet_from_secret(master_secret: str) -> Fernet:
    digest = hashlib.sha256(master_secret.encode("utf-8")).digest()
    return Fernet(base64.urlsafe_b64encode(digest))


def encrypt_secret(value: str, master_secret: str) -> str:
    if not value:
        return ""
    if value.startswith(_ENC_PREFIX):
        return value
    token = _fernet_from_secret(master_secret).encrypt(value.encode("utf-8")).decode("ascii")
    return f"{_ENC_PREFIX}{token}"


def decrypt_secret(value: str, master_secret: str) -> str:
    if not value:
        return ""
    if not value.startswith(_ENC_PREFIX):
        return value
    token = value[len(_ENC_PREFIX) :].encode("ascii")
    try:
        return _fernet_from_secret(master_secret).decrypt(token).decode("utf-8")
    except InvalidToken:
        return ""


def mask_secret(plaintext: str) -> str:
    if not plaintext:
        return ""
    if len(plaintext) <= 4:
        return _MASK_PREFIX
    return f"{_MASK_PREFIX}{plaintext[-4:]}"


def is_masked(value: Any) -> bool:
    return isinstance(value, str) and value.startswith(_MASK_PREFIX)
