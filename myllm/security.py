"""Admin token + API key authentication."""

from __future__ import annotations

import hashlib
import hmac
import secrets
import time
from dataclasses import dataclass

from fastapi import HTTPException, Request

from .db import Database, now

KEY_PREFIX = "sk-myllm-"


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def create_api_key(db: Database, name: str) -> tuple[int, str]:
    key = KEY_PREFIX + secrets.token_urlsafe(32)
    key_id = db.insert(
        "api_keys",
        {"name": name, "prefix": key[: len(KEY_PREFIX) + 6], "hash": hash_key(key), "created_at": now()},
    )
    return key_id, key


@dataclass
class Caller:
    is_admin: bool
    key_id: int | None = None


def _bearer(request: Request) -> str | None:
    header = request.headers.get("authorization", "")
    if header.lower().startswith("bearer "):
        return header[7:].strip()
    return request.headers.get("x-api-key")


def _unauthorized(message: str) -> HTTPException:
    return HTTPException(status_code=401, detail=message, headers={"WWW-Authenticate": "Bearer"})


def require_admin(request: Request) -> Caller:
    token = _bearer(request)
    admin = request.app.state.settings.admin_token
    if not token or not hmac.compare_digest(token, admin):
        raise _unauthorized("Admin token required")
    return Caller(is_admin=True)


def require_api_key(request: Request) -> Caller:
    """Accepts the admin token or any non-revoked API key."""
    token = _bearer(request)
    if not token:
        raise _unauthorized("Missing API key. Send 'Authorization: Bearer <key>'.")
    if hmac.compare_digest(token, request.app.state.settings.admin_token):
        return Caller(is_admin=True)
    db: Database = request.app.state.db
    row = db.one("SELECT id, revoked FROM api_keys WHERE hash = ?", [hash_key(token)])
    if not row or row["revoked"]:
        raise _unauthorized("Invalid or revoked API key")
    # "last used" only needs minute precision: skip the write on every single request
    stamp = time.monotonic()
    if stamp - _last_used_written.get(row["id"], -1e9) > 60:
        _last_used_written[row["id"]] = stamp
        db.update("api_keys", row["id"], {"last_used_at": now()})
    return Caller(is_admin=False, key_id=row["id"])


_last_used_written: dict[int, float] = {}
