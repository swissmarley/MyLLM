"""Inference services: OpenAI-compatible servers (vLLM, SGLang, llama.cpp's llama-server, LM Studio, TGI, cloud
APIs) registered in MyLLM.

Each service becomes a backend named after it, so its models are addressed as ``<service>:<model id>`` and can
back versions of your models. Services come from the dashboard / API (stored in the database) or from the
``MYLLM_SERVICES`` environment variable (read-only in the dashboard, updated at every start).
"""

from __future__ import annotations

import re
from typing import Any

from ..backends.openai_compat import KINDS, api_base
from ..db import Database, now
from .registry import RAW_BACKENDS, Invalid, NotFound

NAME_RE = re.compile(r"^[a-z][a-z0-9_-]{0,31}$")
RESERVED = set(RAW_BACKENDS) | {"http", "https", "data", "file", "myllm"}
OPTION_KEYS = ("extra_body", "timeout", "adapter_root")


def mask(key: str) -> str:
    """Enough of an API key to recognise it, never the key itself."""
    if not key:
        return ""
    return f"{key[:3]}…{key[-4:]}" if len(key) >= 12 else "••••"


def view(row: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in row.items() if k != "api_key"}
    out["api_key"] = mask(row.get("api_key") or "")
    out["has_api_key"] = bool(row.get("api_key"))
    return out


def check_name(name: str) -> str:
    name = (name or "").strip().lower()
    if not NAME_RE.match(name):
        raise Invalid("Service name: a lowercase letter, then letters, digits, '-' or '_' (max 32), e.g. 'gpu' "
                      "or 'vllm-qwen'")
    if name in RESERVED:
        raise Invalid(f"'{name}' is reserved: choose another service name")
    return name


def check_url(url: str) -> str:
    try:
        api_base(url)
    except ValueError as exc:
        raise Invalid(str(exc)) from None
    return url.strip().rstrip("/")


def check_kind(kind: str) -> str:
    kind = (kind or "auto").strip().lower()
    if kind not in KINDS:
        raise Invalid(f"Service kind must be one of: {', '.join(KINDS)}")
    return kind


def check_options(options: dict[str, Any] | None) -> dict[str, Any]:
    options = {k: v for k, v in (options or {}).items() if v not in (None, "")}
    unknown = set(options) - set(OPTION_KEYS)
    if unknown:
        raise Invalid(f"Unknown service option(s): {', '.join(sorted(unknown))}. Allowed: {', '.join(OPTION_KEYS)}")
    if "extra_body" in options and not isinstance(options["extra_body"], dict):
        raise Invalid('extra_body must be a JSON object, e.g. {"chat_template_kwargs": {"reasoning_effort": "low"}}')
    if "timeout" in options:
        try:
            options["timeout"] = float(options["timeout"])
        except (TypeError, ValueError):
            raise Invalid("timeout must be a number of seconds") from None
        if options["timeout"] <= 0:
            raise Invalid("timeout must be a number of seconds") from None
    if "adapter_root" in options and not isinstance(options["adapter_root"], str):
        raise Invalid("adapter_root must be a path: where the service sees MyLLM's data folder")
    return options


def list_services(db: Database) -> list[dict[str, Any]]:
    return db.all("SELECT * FROM services ORDER BY name")


def get_service(db: Database, service_id: int) -> dict[str, Any]:
    row = db.get("services", service_id)
    if not row:
        raise NotFound(f"Service {service_id} not found")
    return row


def get_by_name(db: Database, name: str) -> dict[str, Any] | None:
    return db.one("SELECT * FROM services WHERE name = ?", [name])


def users(db: Database, name: str) -> int:
    return int(db.scalar("SELECT COUNT(*) FROM versions WHERE backend = ?", [name]) or 0)


def create_service(db: Database, *, name: str, base_url: str, kind: str = "auto", api_key: str = "",
                   options: dict[str, Any] | None = None, origin: str = "api") -> dict[str, Any]:
    name = check_name(name)
    if get_by_name(db, name):
        raise Invalid(f"A service named '{name}' already exists")
    ts = now()
    service_id = db.insert("services", {
        "name": name, "kind": check_kind(kind), "base_url": check_url(base_url), "api_key": (api_key or "").strip(),
        "options": check_options(options), "origin": origin, "created_at": ts, "updated_at": ts,
    })
    return get_service(db, service_id)


def update_service(db: Database, service_id: int, *, base_url: str | None = None, kind: str | None = None,
                   api_key: str | None = None, options: dict[str, Any] | None = None) -> dict[str, Any]:
    row = get_service(db, service_id)
    if row["origin"] == "env":
        raise Invalid(f"Service '{row['name']}' is defined by MYLLM_SERVICES: change it there and restart MyLLM")
    values: dict[str, Any] = {"updated_at": now()}
    if base_url is not None:
        values["base_url"] = check_url(base_url)
    if kind is not None:
        values["kind"] = check_kind(kind)
    if api_key is not None:  # "" removes the key
        values["api_key"] = api_key.strip()
    if options is not None:
        values["options"] = check_options(options)
    db.update("services", service_id, values)
    return get_service(db, service_id)


def delete_service(db: Database, service_id: int, force: bool = False) -> dict[str, Any]:
    row = get_service(db, service_id)
    if row["origin"] == "env":
        raise Invalid(f"Service '{row['name']}' is defined by MYLLM_SERVICES: remove it there and restart MyLLM")
    count = users(db, row["name"])
    if count and not force:
        raise Invalid(f"{count} model version(s) are served by '{row['name']}': delete them first, or delete the "
                      f"service with force=true (those versions then stop working)")
    db.execute("DELETE FROM services WHERE id = ?", [service_id])
    return row


def sync_env(db: Database, specs: list[dict[str, Any]]) -> None:
    """Make the services defined in MYLLM_SERVICES match the database (they win over ones of the same name)."""
    wanted = set()
    ts = now()
    for spec in specs:
        name = check_name(spec["name"])
        wanted.add(name)
        values = {"kind": check_kind(spec.get("kind") or "auto"), "base_url": check_url(spec["base_url"]),
                  "api_key": spec.get("api_key") or "", "options": check_options(spec.get("options")),
                  "origin": "env", "updated_at": ts}
        row = get_by_name(db, name)
        if row:
            db.update("services", row["id"], values)
        else:
            db.insert("services", {"name": name, "created_at": ts, **values})
    for row in db.all("SELECT * FROM services WHERE origin = 'env'"):
        if row["name"] not in wanted:
            db.execute("DELETE FROM services WHERE id = ?", [row["id"]])

