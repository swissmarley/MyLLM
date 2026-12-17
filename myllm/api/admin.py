"""Management API used by the dashboard (admin token required)."""

from __future__ import annotations

import asyncio
import json
import re
import shutil
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from .. import __version__
from ..backends.base import BackendError
from ..security import create_api_key, require_admin
from ..backends.openai_compat import KINDS
from ..platform import Platform
from ..services import bundle, datasets as ds, endpoints, maintenance, registry, system

router = APIRouter(prefix="/api", tags=["Management"], dependencies=[Depends(require_admin)])


def _platform(request: Request):
    return request.app.state.platform


def _runner(request: Request):
    return request.app.state.runner


# ---------------------------------------------------------------------------- schemas

class VersionIn(BaseModel):
    backend: str = "ollama"  # ollama | hf | echo | the name of an inference service
    ref: str
    system_prompt: str = ""
    params: dict[str, Any] = Field(default_factory=dict)
    notes: str = ""
    promote: bool = False


class ModelIn(BaseModel):
    name: str
    description: str = ""
    capture: bool = False
    initial_version: VersionIn | None = None


class ModelPatch(BaseModel):
    description: str | None = None
    capture: bool | None = None


class VersionPatch(BaseModel):
    system_prompt: str | None = None
    params: dict[str, Any] | None = None
    notes: str | None = None


class PromoteIn(BaseModel):
    version_id: int


class PullIn(BaseModel):
    name: str


class ServiceIn(BaseModel):
    name: str
    base_url: str
    kind: Literal[KINDS] = "auto"  # type: ignore[valid-type]
    api_key: str = ""
    options: dict[str, Any] = Field(default_factory=dict)


class ServicePatch(BaseModel):
    base_url: str | None = None
    kind: Literal[KINDS] | None = None  # type: ignore[valid-type]
    api_key: str | None = None  # "" removes the key
    options: dict[str, Any] | None = None


class DatasetTextIn(BaseModel):
    name: str
    kind: Literal["train", "eval"] = "train"
    text: str
    filename: str = "data.jsonl"


class FromInteractionsIn(BaseModel):
    name: str
    model: str | None = None
    kind: Literal["train", "eval"] = "train"
    include_unrated: bool = False


class TrainIn(BaseModel):
    model_id: int
    base_model: str
    dataset_id: int
    method: Literal["lora", "qlora", "full"] = "lora"
    epochs: float = 3
    learning_rate: float = 2e-4
    batch_size: int = Field(4, ge=1)
    grad_accum: int = Field(4, ge=1)
    max_seq_len: int = Field(1024, ge=32)
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    val_split: float = 0.05
    seed: int = 42
    max_steps: int | None = None
    precision: Literal["auto", "bf16", "fp16", "fp32"] = "auto"
    chunked_loss: bool | Literal["auto"] = "auto"  # the loss in chunks, for large vocabularies on small GPUs
    target: str = "ollama"  # ollama | hf | an inference service that loads LoRA adapters (vLLM, SGLang)
    system_prompt: str | None = None
    params: dict[str, Any] | None = None
    notes: str = ""
    eval_dataset_id: int | None = None
    judge_model: str | None = None
    auto_promote: bool = False
    sample_prompts: list[str] | None = Field(None, max_length=8)


class EvalIn(BaseModel):
    dataset_id: int
    models: list[str] = Field(min_length=1)
    judge_model: str | None = None
    max_items: int | None = None
    params: dict[str, Any] = Field(default_factory=lambda: {"temperature": 0, "max_tokens": 512})


class KeyIn(BaseModel):
    name: str = Field(min_length=1, max_length=80)


class InteractionPatch(BaseModel):
    rating: int | None = Field(None, ge=-1, le=1)
    correction: str | None = None


# ---------------------------------------------------------------------------- status

@router.get("/status")
async def status(request: Request, refresh: bool = False):
    platform = _platform(request)
    health = {}
    checks = await asyncio.gather(*(backend.health() for backend in platform.backends.values()))
    for name, h in zip(platform.backends, checks):
        health[name] = {"ok": h.ok, "detail": h.detail}
        if name in platform.services:
            health[name]["service"] = True
    db = platform.db
    since = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat(timespec="seconds")
    return {
        "version": __version__,
        "backends": health,
        "training": await system.training_environment(platform.settings.python_executable, refresh),
        "counts": {
            "models": db.scalar("SELECT COUNT(*) FROM models"),
            "versions": db.scalar("SELECT COUNT(*) FROM versions"),
            "datasets": db.scalar("SELECT COUNT(*) FROM datasets"),
            "jobs_active": db.scalar("SELECT COUNT(*) FROM jobs WHERE status IN ('queued','running')"),
            "api_keys": db.scalar("SELECT COUNT(*) FROM api_keys WHERE revoked = 0"),
            "requests_24h": db.scalar("SELECT COUNT(*) FROM usage WHERE created_at >= ?", [since]),
            "feedback_pending": db.scalar(
                "SELECT COUNT(*) FROM interactions WHERE rating IS NULL AND response != ''"),
        },
        "data_dir": str(platform.settings.data_dir),
        "disk_free_gb": round(shutil.disk_usage(platform.settings.data_dir).free / 1024**3, 1),
        "maintenance": getattr(request.app.state, "maintenance", None),
    }


@router.post("/maintenance/resync-ollama")
async def resync_ollama(request: Request):
    """Re-import fine-tuned models missing from Ollama and pull missing base models (e.g. after a restore)."""
    result = await maintenance.resync_ollama(_platform(request))
    request.app.state.maintenance["ollama_resync"] = result
    return result


# ---------------------------------------------------------------------------- models

@router.get("/models")
async def list_models(request: Request, include_versions: bool = False):
    db = _platform(request).db
    models = registry.list_models(db)
    if include_versions:
        versions: dict[int, list] = {}
        for v in db.all("SELECT * FROM versions ORDER BY number DESC"):
            versions.setdefault(v["model_id"], []).append(v)
        for m in models:
            m["versions"] = versions.get(m["id"], [])
    return models


@router.post("/models", status_code=201)
async def create_model(body: ModelIn, request: Request):
    db = _platform(request).db
    model = registry.create_model(db, body.name, body.description, body.capture)
    if body.initial_version:
        v = body.initial_version
        registry.create_version(db, model["id"], backend=v.backend, ref=v.ref, system_prompt=v.system_prompt,
                                params=v.params, notes=v.notes or "Initial version", promote=True)
    return registry.get_model(db, model["id"])


@router.get("/models/{model_id}")
async def get_model(model_id: int, request: Request):
    return registry.get_model(_platform(request).db, model_id)


@router.patch("/models/{model_id}")
async def patch_model(model_id: int, body: ModelPatch, request: Request):
    return registry.update_model(_platform(request).db, model_id, **body.model_dump())


@router.delete("/models/{model_id}", status_code=204)
async def delete_model(model_id: int, request: Request):
    registry.delete_model(_platform(request).db, model_id)
    return Response(status_code=204)


@router.post("/models/{model_id}/versions", status_code=201)
async def create_version(model_id: int, body: VersionIn, request: Request):
    db = _platform(request).db
    return registry.create_version(db, model_id, backend=body.backend, ref=body.ref,
                                   system_prompt=body.system_prompt, params=body.params, notes=body.notes,
                                   promote=body.promote)


@router.post("/models/{model_id}/promote")
async def promote(model_id: int, body: PromoteIn, request: Request):
    return registry.promote_version(_platform(request).db, model_id, body.version_id)


@router.post("/models/{model_id}/import", status_code=202)
async def import_model(
    model_id: int,
    request: Request,
    file: UploadFile = File(...),
    target: str = Form("ollama"),  # ollama | hf | an inference service that loads LoRA adapters
    system_prompt: str | None = Form(None),
    notes: str = Form(""),
    promote: bool = Form(False),
):
    platform = _platform(request)
    registry.get_model(platform.db, model_id)
    await _check_target(platform, target)
    filename = Path(file.filename or "upload.bin").name
    if not filename.lower().endswith((".gguf", ".zip", ".tar.gz", ".tgz", ".tar")):
        raise HTTPException(400, "Upload a .gguf file or a .zip/.tar.gz archive (e.g. myllm-artifacts.tar.gz)")
    # stored under a plain name: e.g. ':' would be refused, or open an alternate data stream, on Windows
    dest = platform.settings.uploads_dir / f"{uuid.uuid4().hex}-{re.sub(r'[^A-Za-z0-9._-]+', '_', filename)}"
    await _save_upload(file, dest, platform.settings.max_upload_mb)
    return _runner(request).submit(
        "import",
        {"upload_path": str(dest), "target": target, "system_prompt": system_prompt or None, "notes": notes,
         "promote": promote, "filename": filename},
        model_id,
    )


@router.patch("/versions/{version_id}")
async def patch_version(version_id: int, body: VersionPatch, request: Request):
    return registry.update_version(_platform(request).db, version_id, **body.model_dump())


@router.delete("/versions/{version_id}", status_code=204)
async def delete_version(version_id: int, request: Request, delete_files: bool = True):
    platform = _platform(request)
    version = registry.delete_version(platform.db, version_id)
    if delete_files:
        still_used = platform.db.one("SELECT id FROM versions WHERE backend = ? AND ref = ?",
                                     [version["backend"], version["ref"]])
        if not still_used and version["backend"] == "ollama" and version["ref"].startswith("myllm-"):
            try:
                await platform.ollama.delete_model(version["ref"])
            except BackendError:
                pass
        models_dir = str(platform.settings.models_dir)
        if not still_used and version["backend"] == "hf" and version["ref"].startswith(models_dir):
            shutil.rmtree(version["ref"], ignore_errors=True)
        adapter = (version.get("source") or {}).get("adapter_dir")
        if not still_used and adapter and version["backend"] in platform.services:
            try:
                await platform.services[version["backend"]].unload_lora(version["ref"])
            except BackendError:
                pass  # not loaded (e.g. the service restarted) or the service is down: nothing to unload
            if adapter.startswith(models_dir):
                shutil.rmtree(adapter, ignore_errors=True)
    return Response(status_code=204)


# ---------------------------------------------------------------------------- base models (Ollama)

@router.get("/backends/ollama/models")
async def ollama_models(request: Request):
    return await _platform(request).ollama.list_models()


@router.post("/backends/ollama/pull")
async def ollama_pull(body: PullIn, request: Request):
    ollama = _platform(request).ollama

    async def progress():
        try:
            async for event in ollama.pull(body.name.strip()):
                yield json.dumps(event) + "\n"
        except BackendError as exc:
            yield json.dumps({"error": str(exc)}) + "\n"

    return StreamingResponse(progress(), media_type="application/x-ndjson")


@router.delete("/backends/ollama/models/{name:path}", status_code=204)
async def ollama_delete(name: str, request: Request):
    await _platform(request).ollama.delete_model(name)
    return Response(status_code=204)


# ---------------------------------------------------------------------------- inference services

async def _service_view(platform, row: dict[str, Any], check: bool) -> dict[str, Any]:
    out = endpoints.view(row)
    out["versions"] = endpoints.users(platform.db, row["name"])
    backend = platform.services.get(row["name"])
    if check and backend is not None:
        health = await backend.health()
        out.update(ok=health.ok, detail=health.detail, models=health.extra.get("models", []))
    if backend is not None:
        out["detected_kind"] = backend.kind
        out["api_base"] = backend.base_url
        out["supports_lora"] = backend.supports_lora
    return out


@router.get("/services")
async def list_services(request: Request, check: bool = True):
    """Inference services (vLLM, SGLang, llama.cpp server, LM Studio, TGI, cloud APIs) and, with check, whether
    they answer and which models they serve. Their models are addressed as '<service>:<model id>'."""
    platform = _platform(request)
    rows = endpoints.list_services(platform.db)
    return list(await asyncio.gather(*(_service_view(platform, row, check) for row in rows)))


@router.post("/services", status_code=201)
async def create_service(body: ServiceIn, request: Request):
    platform = _platform(request)
    row = endpoints.create_service(platform.db, name=body.name, base_url=body.base_url, kind=body.kind,
                                   api_key=body.api_key, options=body.options)
    platform.add_service(row)
    return await _service_view(platform, row, True)


@router.get("/services/{service_id}")
async def get_service(service_id: int, request: Request, check: bool = True):
    platform = _platform(request)
    return await _service_view(platform, endpoints.get_service(platform.db, service_id), check)


@router.patch("/services/{service_id}")
async def patch_service(service_id: int, body: ServicePatch, request: Request):
    platform = _platform(request)
    row = endpoints.update_service(platform.db, service_id, **body.model_dump())
    platform.add_service(row)
    return await _service_view(platform, row, True)


@router.delete("/services/{service_id}", status_code=204)
async def delete_service(service_id: int, request: Request, force: bool = False):
    platform = _platform(request)
    row = endpoints.delete_service(platform.db, service_id, force=force)
    await platform.remove_service(row["name"])
    return Response(status_code=204)


@router.get("/services/{service_id}/models")
async def service_models(service_id: int, request: Request):
    platform = _platform(request)
    row = endpoints.get_service(platform.db, service_id)
    return await platform.service(row["name"]).list_models()


# ---------------------------------------------------------------------------- datasets

@router.get("/datasets")
async def list_datasets(request: Request, kind: str | None = None):
    db = _platform(request).db
    if kind:
        return db.all("SELECT * FROM datasets WHERE kind = ? ORDER BY id DESC", [kind])
    return db.all("SELECT * FROM datasets ORDER BY id DESC")


@router.post("/datasets", status_code=201)
async def upload_dataset(
    request: Request,
    file: UploadFile = File(...),
    name: str = Form(...),
    kind: Literal["train", "eval"] = Form("train"),
):
    platform = _platform(request)
    raw = await file.read()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise HTTPException(400, "Dataset must be UTF-8 text (JSONL, JSON or CSV)") from None
    rows, stats = ds.parse(text, file.filename or "data.jsonl", kind)
    return ds.save(platform.db, platform.settings.datasets_dir, name, kind, rows, stats,
                   {"type": "upload", "filename": file.filename})


@router.post("/datasets/text", status_code=201)
async def dataset_from_text(body: DatasetTextIn, request: Request):
    platform = _platform(request)
    rows, stats = ds.parse(body.text, body.filename, body.kind)
    return ds.save(platform.db, platform.settings.datasets_dir, body.name, body.kind, rows, stats,
                   {"type": "pasted"})


@router.post("/datasets/from-interactions", status_code=201)
async def dataset_from_interactions(body: FromInteractionsIn, request: Request):
    platform = _platform(request)
    return ds.from_interactions(platform.db, platform.settings.datasets_dir, body.name, body.model, body.kind,
                                body.include_unrated)


@router.get("/datasets/{dataset_id}")
async def get_dataset(dataset_id: int, request: Request, limit: int = Query(20, ge=1, le=500)):
    dataset = ds.get(_platform(request).db, dataset_id)
    return {**dataset, "preview": ds.read_rows(dataset, limit)}


@router.get("/datasets/{dataset_id}/download")
async def download_dataset(dataset_id: int, request: Request):
    dataset = ds.get(_platform(request).db, dataset_id)
    if not Path(dataset["path"]).exists():
        raise registry.NotFound(f"The file of dataset '{dataset['name']}' is missing ({dataset['path']})")
    return FileResponse(dataset["path"], media_type="application/x-ndjson",
                        filename=f"{dataset['name'].replace(' ', '_')}.jsonl")


@router.delete("/datasets/{dataset_id}", status_code=204)
async def delete_dataset(dataset_id: int, request: Request):
    ds.delete(_platform(request).db, dataset_id)
    return Response(status_code=204)


# ---------------------------------------------------------------------------- jobs

def _validate_train(body: TrainIn, request: Request) -> tuple[dict, dict]:
    db = _platform(request).db
    model = registry.get_model(db, body.model_id)
    dataset = ds.get(db, body.dataset_id)
    if dataset["kind"] != "train":
        raise registry.Invalid("Pick a training dataset (kind 'train')")
    if body.eval_dataset_id is not None and ds.get(db, body.eval_dataset_id)["kind"] != "eval":
        raise registry.Invalid("The evaluation dataset must be of kind 'eval'")
    if not body.base_model.strip():
        raise registry.Invalid("base_model is required (Hugging Face id or local folder)")
    if body.params:
        registry.clean_params(body.params)
    return model, dataset


async def _check_target(platform: Platform, target: str, method: str = "lora") -> None:
    """Weights deploy to Ollama, transformers, or as a LoRA adapter to a vLLM / SGLang service."""
    if target in ("ollama", "hf"):
        return
    backend = platform.services.get(target)
    if backend is None:
        raise registry.Invalid(f"Unknown deployment target '{target}': ollama, hf or the name of an inference "
                               f"service that loads LoRA adapters (vLLM, SGLang)")
    if method == "full":
        raise registry.Invalid("A full fine-tune makes a whole new model: deploy it to ollama or hf. Inference "
                               "services get LoRA / QLoRA adapters.")
    if not backend.supports_lora:  # kind 'auto': ask the server what it is
        health = await backend.health()
        if not health.ok:
            raise registry.Invalid(f"Cannot check that '{target}' loads LoRA adapters: {health.detail}. Start it, "
                                   f"or set its kind to vllm or sglang.")
    if not backend.supports_lora:
        unsure = getattr(backend, "configured_kind", "") == "auto"  # recognised from /v1/models: may be wrong
        raise registry.Invalid(f"'{target}' ({backend.label}) cannot load LoRA adapters at runtime: that needs "
                               f"vLLM (--enable-lora) or SGLang." + (" If it is one, set its kind to vllm or sglang."
                                                                     if unsure else "")
                               + " Deploy to ollama or hf instead.")


@router.get("/jobs")
async def list_jobs(request: Request, type: str | None = None, model_id: int | None = None,
                    limit: int = Query(100, ge=1, le=1000)):
    sql, params = "SELECT * FROM jobs WHERE 1=1", []
    if type:
        sql += " AND type = ?"
        params.append(type)
    if model_id:
        sql += " AND model_id = ?"
        params.append(model_id)
    sql += " ORDER BY id DESC LIMIT ?"
    params.append(limit)
    jobs = _platform(request).db.all(sql, params)
    for job in jobs:  # keep list responses small
        if isinstance(job.get("metrics"), dict):
            job["metrics"] = {k: v for k, v in job["metrics"].items() if k not in ("history", "val")}
    return jobs


@router.post("/jobs/train", status_code=201)
async def create_train_job(body: TrainIn, request: Request):
    _validate_train(body, request)
    await _check_target(_platform(request), body.target, body.method)
    env = await system.training_environment(_platform(request).settings.python_executable)
    if not env.get("can_train"):
        raise registry.Invalid(
            "This server cannot train (torch/transformers/peft are not installed). Install them with "
            "pip install 'myllm[train]', use the GPU Docker image, or download a remote training bundle "
            "and run it on a free/rented GPU."
        )
    return _runner(request).submit("train", body.model_dump(), body.model_id)


@router.post("/jobs/train/bundle")
async def train_bundle(body: TrainIn, request: Request):
    model, dataset = _validate_train(body, request)
    data, filename = bundle.build_bundle(body.model_dump(), dataset, model["name"])
    return Response(content=data, media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="{filename}"'})


@router.post("/jobs/eval", status_code=201)
async def create_eval_job(body: EvalIn, request: Request):
    db = _platform(request).db
    if ds.get(db, body.dataset_id)["kind"] != "eval":
        raise registry.Invalid("Pick an evaluation dataset (kind 'eval')")
    model_id = None
    for spec in body.models + ([body.judge_model] if body.judge_model else []):
        resolved = registry.resolve(db, spec)
        if model_id is None and resolved.model:
            model_id = resolved.model["id"]
    registry.clean_params(body.params)
    return _runner(request).submit("eval", body.model_dump(), model_id)


@router.get("/jobs/{job_id}")
async def get_job(job_id: int, request: Request):
    return _runner(request).get(job_id)


@router.get("/jobs/{job_id}/logs", response_class=PlainTextResponse)
async def job_logs(job_id: int, request: Request, tail: int = Query(300, ge=1, le=20000)):
    runner = _runner(request)
    runner.get(job_id)
    path = runner.job_dir(job_id) / "train.log"
    if not path.exists():
        return ""
    with open(path, "rb") as fh:
        fh.seek(0, 2)
        size = fh.tell()
        fh.seek(max(0, size - 400_000))
        lines = fh.read().decode("utf-8", "replace").replace("\r", "\n").splitlines()
    return "\n".join(line for line in lines[-tail:])


@router.get("/jobs/{job_id}/results")
async def job_results(job_id: int, request: Request, model: str | None = None,
                      limit: int = Query(200, ge=1, le=5000)):
    runner = _runner(request)
    runner.get(job_id)
    path = runner.job_dir(job_id) / "results.jsonl"
    if not path.exists():
        return []
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            item = json.loads(line)
            if model and item["model"] != model:
                continue
            out.append(item)
            if len(out) >= limit:
                break
    return out


@router.post("/jobs/{job_id}/cancel")
async def cancel_job(job_id: int, request: Request):
    return await _runner(request).cancel(job_id)


@router.post("/jobs/{job_id}/retry", status_code=201)
async def retry_job(job_id: int, request: Request):
    return _runner(request).retry(job_id)


@router.delete("/jobs/{job_id}", status_code=204)
async def delete_job(job_id: int, request: Request):
    _runner(request).delete(job_id)
    return Response(status_code=204)


# ---------------------------------------------------------------------------- API keys

@router.get("/keys")
async def list_keys(request: Request):
    return _platform(request).db.all(
        """SELECT k.id, k.name, k.prefix, k.revoked, k.created_at, k.last_used_at,
                  (SELECT COUNT(*) FROM usage u WHERE u.key_id = k.id) AS requests
           FROM api_keys k ORDER BY k.id DESC"""
    )


@router.post("/keys", status_code=201)
async def create_key(body: KeyIn, request: Request):
    key_id, key = create_api_key(_platform(request).db, body.name)
    return {"id": key_id, "name": body.name, "key": key,
            "note": "Copy this key now - it is stored hashed and cannot be shown again."}


@router.delete("/keys/{key_id}", status_code=204)
async def revoke_key(key_id: int, request: Request):
    db = _platform(request).db
    if not db.get("api_keys", key_id):
        raise registry.NotFound("Key not found")
    db.update("api_keys", key_id, {"revoked": 1})
    return Response(status_code=204)


# ---------------------------------------------------------------------------- feedback

@router.get("/interactions")
async def list_interactions(request: Request, model: str | None = None,
                            rated: Literal["any", "yes", "no", "up", "down"] = "any",
                            limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0)):
    sql, params = "SELECT * FROM interactions WHERE response != ''", []
    if model:
        sql += " AND model = ?"
        params.append(model)
    sql += {"any": "", "yes": " AND rating IS NOT NULL", "no": " AND rating IS NULL",
            "up": " AND rating > 0", "down": " AND rating < 0"}[rated]
    sql += " ORDER BY id DESC LIMIT ? OFFSET ?"
    params += [limit, offset]
    return _platform(request).db.all(sql, params)


@router.patch("/interactions/{interaction_id}")
async def patch_interaction(interaction_id: int, body: InteractionPatch, request: Request):
    db = _platform(request).db
    if not db.get("interactions", interaction_id):
        raise registry.NotFound("Interaction not found")
    values = body.model_dump(exclude_unset=True)
    db.update("interactions", interaction_id, values)
    return db.get("interactions", interaction_id)


@router.delete("/interactions/{interaction_id}", status_code=204)
async def delete_interaction(interaction_id: int, request: Request):
    _platform(request).db.execute("DELETE FROM interactions WHERE id = ?", [interaction_id])
    return Response(status_code=204)


# ---------------------------------------------------------------------------- usage

@router.get("/usage")
async def usage(request: Request, days: int = Query(7, ge=1, le=365)):
    db = _platform(request).db
    since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(timespec="seconds")
    totals = db.one(
        """SELECT COUNT(*) AS requests, COALESCE(SUM(prompt_tokens),0) AS prompt_tokens,
                  COALESCE(SUM(completion_tokens),0) AS completion_tokens,
                  COALESCE(AVG(latency_ms),0) AS avg_latency_ms, COALESCE(SUM(1-ok),0) AS errors
           FROM usage WHERE created_at >= ?""", [since])
    by_model = db.all(
        """SELECT model, COUNT(*) AS requests, SUM(prompt_tokens) AS prompt_tokens,
                  SUM(completion_tokens) AS completion_tokens, CAST(AVG(latency_ms) AS INTEGER) AS avg_latency_ms
           FROM usage WHERE created_at >= ? GROUP BY model ORDER BY requests DESC""", [since])
    by_day = db.all(
        """SELECT substr(created_at, 1, 10) AS day, COUNT(*) AS requests,
                  SUM(prompt_tokens + completion_tokens) AS tokens
           FROM usage WHERE created_at >= ? GROUP BY day ORDER BY day""", [since])
    return {"days": days, "totals": totals, "by_model": by_model, "by_day": by_day}


# ---------------------------------------------------------------------------- helpers

async def _save_upload(file: UploadFile, dest: Path, max_mb: int) -> None:
    limit = max_mb * 1024 * 1024
    written = 0
    with open(dest, "wb") as out:
        while chunk := await file.read(8 * 1024 * 1024):
            written += len(chunk)
            if written > limit:
                out.close()
                dest.unlink(missing_ok=True)
                raise HTTPException(413, f"File larger than {max_mb} MB")
            out.write(chunk)
