"""Custom models, their versions and the ``prod`` alias.

Addressing scheme used by the API (``model`` field):
  ``assistant``            -> production version of model "assistant" (or newest if none promoted)
  ``assistant@prod``       -> same
  ``assistant@latest``     -> newest version
  ``assistant@3`` / ``@v3`` -> version 3
  ``ollama:llama3.2``      -> a raw backend model, no customisation (also ``hf:<path>``, ``echo:x``)
  ``gpu:Qwen/Qwen4-35B-A3B`` -> a model of the inference service named "gpu" (vLLM, SGLang, ...; see endpoints.py)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from ..backends.base import PARAM_KEYS, BackendError
from ..db import Database, now

NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,62}$")
WINDOWS_RESERVED = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}
RAW_BACKENDS = ("ollama", "hf", "echo")


class NotFound(BackendError):
    def __init__(self, message: str):
        super().__init__(message, status=404)


class Invalid(BackendError):
    def __init__(self, message: str):
        super().__init__(message, status=400)


@dataclass
class Resolved:
    spec: str
    backend: str
    ref: str
    model: dict[str, Any] | None = None
    version: dict[str, Any] | None = None
    system_prompt: str = ""
    params: dict[str, Any] = field(default_factory=dict)

    @property
    def label(self) -> str:
        if self.model and self.version:
            return f"{self.model['name']}@v{self.version['number']}"
        return self.spec


def is_service(db: Database, name: str) -> bool:
    """Whether ``name`` is a registered inference service (each one is a backend of its own)."""
    return bool(name) and db.one("SELECT id FROM services WHERE name = ?", [name]) is not None


def check_backend(db: Database, backend: str) -> str:
    if backend not in RAW_BACKENDS and not is_service(db, backend):
        raise Invalid(f"Unknown backend '{backend}': use ollama, hf, echo or the name of an inference service")
    return backend


def clean_params(params: dict[str, Any] | None) -> dict[str, Any]:
    params = params or {}
    unknown = set(params) - set(PARAM_KEYS)
    if unknown:
        raise Invalid(f"Unknown parameter(s): {', '.join(sorted(unknown))}. Allowed: {', '.join(PARAM_KEYS)}")
    return {k: v for k, v in params.items() if v is not None and v != ""}


# -- models -----------------------------------------------------------------

def create_model(db: Database, name: str, description: str = "", capture: bool = False) -> dict[str, Any]:
    name = name.strip().lower()
    if not NAME_RE.match(name):
        raise Invalid("Model name must be lowercase letters, digits, '.', '_' or '-' (max 63 chars)")
    if name.split(".")[0] in WINDOWS_RESERVED or name.endswith("."):
        # model files live in a folder of this name: keep data folders and backups usable on every OS
        raise Invalid(f"'{name}' cannot be a folder name on Windows: choose another model name")
    if db.one("SELECT id FROM models WHERE name = ?", [name]):
        raise Invalid(f"Model '{name}' already exists")
    ts = now()
    model_id = db.insert(
        "models", {"name": name, "description": description, "capture": capture, "created_at": ts, "updated_at": ts}
    )
    return get_model(db, model_id)


def get_model(db: Database, model_id: int) -> dict[str, Any]:
    model = db.get("models", model_id)
    if not model:
        raise NotFound(f"Model {model_id} not found")
    model["capture"] = bool(model["capture"])
    model["versions"] = list_versions(db, model_id)
    return model


def get_model_by_name(db: Database, name: str) -> dict[str, Any]:
    row = db.one("SELECT id FROM models WHERE name = ?", [name.lower()])
    if not row:
        raise NotFound(f"Model '{name}' not found")
    return get_model(db, row["id"])


def list_models(db: Database) -> list[dict[str, Any]]:
    rows = db.all(
        """SELECT m.*, (SELECT COUNT(*) FROM versions v WHERE v.model_id = m.id) AS version_count,
                  (SELECT number FROM versions v WHERE v.id = m.prod_version_id) AS prod_number
           FROM models m ORDER BY m.name"""
    )
    for row in rows:
        row["capture"] = bool(row["capture"])
    return rows


def update_model(db: Database, model_id: int, **fields: Any) -> dict[str, Any]:
    get_model(db, model_id)
    values = {k: v for k, v in fields.items() if k in {"description", "capture"} and v is not None}
    values["updated_at"] = now()
    db.update("models", model_id, values)
    return get_model(db, model_id)


def delete_model(db: Database, model_id: int) -> None:
    get_model(db, model_id)
    db.execute("DELETE FROM models WHERE id = ?", [model_id])


# -- versions ---------------------------------------------------------------

def list_versions(db: Database, model_id: int) -> list[dict[str, Any]]:
    return db.all("SELECT * FROM versions WHERE model_id = ? ORDER BY number DESC", [model_id])


def get_version(db: Database, version_id: int) -> dict[str, Any]:
    version = db.get("versions", version_id)
    if not version:
        raise NotFound(f"Version {version_id} not found")
    return version


def next_version_number(db: Database, model_id: int) -> int:
    return int(db.scalar("SELECT COALESCE(MAX(number), 0) FROM versions WHERE model_id = ?", [model_id])) + 1


def create_version(
    db: Database,
    model_id: int,
    *,
    backend: str,
    ref: str,
    system_prompt: str = "",
    params: dict[str, Any] | None = None,
    notes: str = "",
    source: dict[str, Any] | None = None,
    number: int | None = None,
    promote: bool = False,
) -> dict[str, Any]:
    model = get_model(db, model_id)
    check_backend(db, backend)
    if not ref.strip():
        raise Invalid("Backend model reference (ref) is required")
    version_id = db.insert(
        "versions",
        {
            "model_id": model_id,
            "number": number or next_version_number(db, model_id),
            "backend": backend,
            "ref": ref.strip(),
            "system_prompt": system_prompt,
            "params": clean_params(params),
            "notes": notes,
            "source": source or {"type": "manual"},
            "created_at": now(),
        },
    )
    if promote or model["prod_version_id"] is None:
        promote_version(db, model_id, version_id)
    return get_version(db, version_id)


def update_version(db: Database, version_id: int, **fields: Any) -> dict[str, Any]:
    get_version(db, version_id)
    values: dict[str, Any] = {}
    for key in ("system_prompt", "notes", "ref", "backend"):
        if fields.get(key) is not None:
            values[key] = fields[key]
    if "backend" in values:
        check_backend(db, values["backend"])
    if fields.get("params") is not None:
        values["params"] = clean_params(fields["params"])
    db.update("versions", version_id, values)
    return get_version(db, version_id)


def delete_version(db: Database, version_id: int) -> dict[str, Any]:
    version = get_version(db, version_id)
    db.execute("DELETE FROM versions WHERE id = ?", [version_id])
    model = db.get("models", version["model_id"])
    if model and model["prod_version_id"] == version_id:
        newest = db.one("SELECT id FROM versions WHERE model_id = ? ORDER BY number DESC LIMIT 1", [model["id"]])
        db.update("models", model["id"], {"prod_version_id": newest["id"] if newest else None, "updated_at": now()})
    return version


def promote_version(db: Database, model_id: int, version_id: int) -> dict[str, Any]:
    version = get_version(db, version_id)
    if version["model_id"] != model_id:
        raise Invalid("Version does not belong to this model")
    db.update("models", model_id, {"prod_version_id": version_id, "updated_at": now()})
    return get_model(db, model_id)


# -- resolution -------------------------------------------------------------

def resolve(db: Database, spec: str) -> Resolved:
    spec = (spec or "").strip()
    if not spec:
        raise Invalid("'model' is required")
    prefix, sep, rest = spec.partition(":")
    if sep and rest and (prefix in RAW_BACKENDS or is_service(db, prefix)):
        return Resolved(spec=spec, backend=prefix, ref=rest)

    name, _, selector = spec.partition("@")
    row = db.one("SELECT * FROM models WHERE name = ?", [name.lower()])
    if not row and sep and rest:
        raise NotFound(f"Unknown backend '{prefix}' in '{spec}': use ollama:, hf:, echo: or the name of an "
                       f"inference service, e.g. 'gpu:Qwen/Qwen4-35B-A3B'")
    if not row:
        raise NotFound(
            f"Model '{name}' not found. Create it in the dashboard, or address a raw backend model "
            f"as 'ollama:<name>'."
        )
    selector = selector.lower()
    if selector in ("", "prod", "production"):
        version = db.get("versions", row["prod_version_id"]) if row["prod_version_id"] else None
        if version is None:
            version = db.one("SELECT * FROM versions WHERE model_id = ? ORDER BY number DESC LIMIT 1", [row["id"]])
    elif selector == "latest":
        version = db.one("SELECT * FROM versions WHERE model_id = ? ORDER BY number DESC LIMIT 1", [row["id"]])
    else:
        try:
            number = int(selector.lstrip("v"))
        except ValueError:
            raise Invalid(f"Bad version selector '{selector}'") from None
        version = db.one("SELECT * FROM versions WHERE model_id = ? AND number = ?", [row["id"], number])
    if not version:
        raise NotFound(f"Model '{name}' has no version matching '{selector or 'prod'}'")
    return Resolved(
        spec=spec,
        backend=version["backend"],
        ref=version["ref"],
        model=row,
        version=version,
        system_prompt=version["system_prompt"],
        params=dict(version["params"] or {}),
    )


def apply_system_prompt(messages: list[dict[str, str]], system_prompt: str) -> list[dict[str, str]]:
    if not system_prompt:
        return messages
    if messages and messages[0]["role"] == "system":
        merged = system_prompt + "\n\n" + messages[0]["content"] if messages[0]["content"] else system_prompt
        return [{"role": "system", "content": merged}, *messages[1:]]
    return [{"role": "system", "content": system_prompt}, *messages]
