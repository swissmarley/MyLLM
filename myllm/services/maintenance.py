"""Keep an instance consistent after a restore or a move to another machine.

* ``repair_paths``: the database stores absolute paths (datasets, models served by transformers). When the data
  folder is restored somewhere else they point to the old location; they are mapped back into the current one.
* ``resync_ollama``: fine-tuned models live inside Ollama's own storage, not in MyLLM's data folder (or backup).
  Versions whose Ollama model is missing are re-imported from the GGUF / model folder kept in the data folder,
  and missing base models are pulled again.
"""

from __future__ import annotations

import asyncio
import logging
import re
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from ..backends.base import BackendError
from ..platform import Platform

log = logging.getLogger("myllm.maintenance")
DATA_SUBDIRS = ("datasets", "jobs", "models", "uploads", "tools")


def relocate(path: str | None, data_dir: Path) -> Path | None:
    """Map a path under some old data folder onto the current one (by its datasets/jobs/models/... suffix).
    The old path may come from another OS (a Windows backup restored on Linux or the other way round)."""
    if not path:
        return None
    p = Path(path)
    if p.exists():
        return p
    parts = [part for part in re.split(r"[\\/]+", path) if part]
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] in DATA_SUBDIRS:
            candidate = data_dir.joinpath(*parts[i:])
            return candidate if candidate.exists() else None
    return None


def is_local_path(ref: str) -> bool:
    """An absolute path on any OS (/srv/..., C:\\..., \\\\server\\share), not a Hugging Face id like org/name."""
    return PurePosixPath(ref).is_absolute() or PureWindowsPath(ref).is_absolute()


def repair_paths(platform: Platform) -> int:
    db, data_dir = platform.db, platform.settings.data_dir
    fixed = 0
    for row in db.all("SELECT id, path FROM datasets"):
        if not Path(row["path"]).exists():
            new = relocate(row["path"], data_dir)
            if new is not None:
                db.update("datasets", row["id"], {"path": str(new)})
                fixed += 1
    for row in db.all("SELECT id, ref FROM versions WHERE backend = 'hf'"):
        if is_local_path(row["ref"]) and not Path(row["ref"]).exists():
            new = relocate(row["ref"], data_dir)
            if new is not None:
                db.update("versions", row["id"], {"ref": str(new)})
                fixed += 1
    for row in db.all("SELECT id, source FROM versions"):
        source = row["source"] if isinstance(row["source"], dict) else {}
        adapter = source.get("adapter_dir")  # LoRA adapters served by an inference service
        if adapter and not Path(adapter).exists():
            new = relocate(adapter, data_dir)
            if new is not None:
                db.update("versions", row["id"], {"source": {**source, "adapter_dir": str(new)}})
                fixed += 1
    if fixed:
        log.info("Repaired %d stored path(s) after the data folder moved", fixed)
    return fixed


def locate_weights(platform: Platform, version: dict[str, Any], model_name: str) -> tuple[Path | None, Path | None]:
    """(gguf file, HF model folder) for a version MyLLM created, searched in the data folder."""
    from .jobs import find_gguf, find_model_dir

    settings = platform.settings
    source = version.get("source") or {}
    gguf = relocate(source.get("gguf"), settings.data_dir)
    model_dir = None
    roots: list[Path] = []
    if source.get("job_id"):
        roots.append(settings.jobs_dir / str(source["job_id"]) / "output")
    roots.append(settings.models_dir / model_name / f"v{version['number']}")
    for root in roots:
        if not root.exists():
            continue
        gguf = gguf or find_gguf(root)
        model_dir = model_dir or find_model_dir(root)
    return gguf, model_dir


async def resync_ollama(platform: Platform) -> dict[str, Any]:
    from .jobs import JobError, convert_to_gguf, model_identity, ollama_chat_profile

    ollama = platform.ollama
    try:
        present = {m["name"] for m in await ollama.list_models()}
    except BackendError as exc:
        return {"skipped": f"Ollama is not reachable ({exc})"}

    def installed(ref: str) -> bool:
        return ref in present or (":" not in ref and f"{ref}:latest" in present)

    rows = platform.db.all(
        "SELECT v.*, m.name AS model_name FROM versions v JOIN models m ON m.id = v.model_id "
        "WHERE v.backend = 'ollama' ORDER BY v.id"
    )
    result: dict[str, Any] = {"reimported": [], "pulled": [], "failed": []}
    seen: set[str] = set()
    for version in rows:
        ref = version["ref"]
        if ref in seen or installed(ref):
            continue
        seen.add(ref)
        try:
            if ref.startswith("myllm-"):
                gguf, model_dir = locate_weights(platform, version, version["model_name"])
                if gguf is None and model_dir is not None and platform.settings.gguf_enabled:
                    gguf = await convert_to_gguf(platform, model_dir)
                if gguf is None and model_dir is None:
                    raise JobError("its weights are not in the data folder")
                arch, hint = model_identity(model_dir, gguf)
                profile = ollama_chat_profile(arch, f"{hint} {(version.get('source') or {}).get('base_model') or ''}")
                note = await ollama.import_directory(ref, gguf or model_dir, **profile)
                if note:
                    log.warning("%s: %s", ref, note)
                result["reimported"].append(ref)
            else:
                async for event in ollama.pull(ref):
                    if event.get("error"):
                        raise BackendError(str(event["error"]))
                result["pulled"].append(ref)
            log.info("Restored Ollama model %s", ref)
        except Exception as exc:  # noqa: BLE001 - report and continue with the others
            log.warning("Could not restore Ollama model %s: %s", ref, exc)
            result["failed"].append({"ref": ref, "error": str(exc)[:500]})
    return result


async def resync_on_startup(platform: Platform, attempts: int = 6, delay: float = 10.0) -> dict[str, Any]:
    """Run resync_ollama, waiting for Ollama to come up (it may start after MyLLM)."""
    result: dict[str, Any] = {}
    for attempt in range(attempts):
        result = await resync_ollama(platform)
        if "skipped" not in result:
            break
        await asyncio.sleep(delay)
    return result
