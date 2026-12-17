"""Background job runner: fine-tuning (subprocess), evaluations and model imports.

Training jobs run one at a time (they usually own the GPU); evaluations and imports run alongside.
Job state lives in SQLite, so the queue survives restarts.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import zipfile
from pathlib import Path
from typing import Any

from ..backends.base import BackendError
from ..backends.hf import hf_available
from ..db import now
from ..platform import Platform
from . import datasets as ds
from . import evals, registry, system
from .inference import chat_once

log = logging.getLogger("myllm.jobs")

TRAIN_SCRIPT = Path(__file__).resolve().parent.parent / "training" / "train.py"
EVENT_PREFIX = "@@MYLLM "
TRAIN_KEYS = (
    "method", "epochs", "learning_rate", "batch_size", "grad_accum", "max_seq_len", "lora_r", "lora_alpha",
    "lora_dropout", "lora_target_modules", "warmup_ratio", "weight_decay", "val_split", "seed", "max_steps",
    "gradient_checkpointing", "train_on_prompt", "precision", "logging_steps", "max_grad_norm", "sample_prompts",
    "chunked_loss",
)
# The trainer runs in its own process group: Ctrl+C in the server's terminal reaches the server only, which then
# stops the trainer itself (and marks the job as interrupted).
SEPARATE_PROCESS_GROUP: dict[str, Any] = (
    {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if sys.platform == "win32" else {"start_new_session": True})
MAX_HISTORY = 400
EVAL_MAX_TOKENS = 512  # answer length cap of the evaluation that follows a training job
SHUTDOWN_MESSAGE = "Interrupted because the server was stopped - use Retry"


class JobError(RuntimeError):
    pass


def train_script_config(cfg: dict[str, Any], dataset_path: str, output_dir: str, *, gguf: str | None = None,
                        llama_cpp_dir: str | None = None, llama_cpp_ref: str | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"base_model": cfg["base_model"], "dataset_path": dataset_path, "output_dir": output_dir,
                           "merge": True}
    for key in TRAIN_KEYS:
        if cfg.get(key) is not None:
            out[key] = cfg[key]
    if gguf:
        out["gguf"] = gguf
        if llama_cpp_dir:
            out["llama_cpp_dir"] = llama_cpp_dir
        if llama_cpp_ref:
            out["llama_cpp_ref"] = llama_cpp_ref
    return out


def ollama_model_name(model_name: str, number: int) -> str:
    return f"myllm-{model_name}:v{number}"


def adapter_model_name(model_name: str, number: int) -> str:
    """The name a LoRA adapter gets on an inference service (vLLM serves it as a model of that name)."""
    return f"myllm-{model_name}-v{number}"


def is_service_target(target: str) -> bool:
    return target not in ("ollama", "hf")


def ollama_chat_profile(arch: str | None, name_hint: str = "") -> dict[str, str]:
    """Ollama renderer/parser for families that Ollama formats with built-in code instead of a template.

    Values match Ollama's official models (qwen3.8:27b -> qwen3.8/qwen3.5, gemma4:* -> gemma4/gemma4). Without
    them an imported Gemma 4 gets a bare '{{ .Prompt }}' template (no turn markers) and reasoning is not split
    from the answer. Older families (Llama, Qwen2.5, Qwen3, Gemma 3, ...) ship a template Ollama detects itself.
    """
    arch = (arch or "").lower().replace("-", "_")
    hint = name_hint.lower()
    if arch.startswith("gemma4"):
        return {"renderer": "gemma4", "parser": "gemma4"}
    if arch in ("qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text", "qwen35", "qwen35moe"):
        return {"renderer": "qwen3.8" if "3.8" in hint else "qwen3.5", "parser": "qwen3.5"}
    if arch.startswith("qwen4"):  # qwen4_moe / qwen4_moe_text (Hugging Face), qwen4exp (GGUF), as Ollama's qwen4:*
        return {"renderer": "qwen4", "parser": "qwen4"}
    return {}


def model_identity(model_dir: Path | None, gguf: Path | None) -> tuple[str | None, str]:
    """(architecture, name hint) from a HF folder's config.json or a GGUF file's metadata."""
    if model_dir is not None and (model_dir / "config.json").exists():
        try:
            config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
            hint = ""
            meta = model_dir / "myllm_meta.json"
            if meta.exists():
                hint = str(json.loads(meta.read_text(encoding="utf-8")).get("base_model") or "")
            return config.get("model_type"), hint or str(config.get("_name_or_path") or "")
        except (OSError, json.JSONDecodeError):
            pass
    if gguf is not None:
        meta = gguf_metadata(gguf, ("general.architecture", "general.basename", "general.name"))
        hint = " ".join(str(meta.get(k) or "") for k in ("general.basename", "general.name"))
        return meta.get("general.architecture"), hint
    return None, ""


_GGUF_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def gguf_metadata(path: Path, wanted: tuple[str, ...]) -> dict[str, Any]:
    """Read a few header keys of a GGUF file (stops as soon as they are found; never loads tensors)."""
    import struct

    found: dict[str, Any] = {}
    try:
        with open(path, "rb") as fh:
            if fh.read(4) != b"GGUF":
                return found
            _version, _tensors, kv_count = struct.unpack("<IQQ", fh.read(20))

            def read_str() -> str:
                (length,) = struct.unpack("<Q", fh.read(8))
                return fh.read(length).decode("utf-8", "replace")

            def read_value(vtype: int) -> Any:
                if vtype == 8:
                    return read_str()
                if vtype == 9:
                    item_type, count = struct.unpack("<IQ", fh.read(12))
                    if item_type in _GGUF_SCALARS:
                        fh.seek(count * struct.calcsize(_GGUF_SCALARS[item_type]), 1)
                    else:
                        for _ in range(count):
                            read_value(item_type)
                    return None
                fmt = _GGUF_SCALARS[vtype]
                return struct.unpack(fmt, fh.read(struct.calcsize(fmt)))[0]

            for _ in range(kv_count):
                key = read_str()
                (vtype,) = struct.unpack("<I", fh.read(4))
                value = read_value(vtype)
                if key in wanted:
                    found[key] = value
                    if len(found) == len(wanted):
                        break
    except (OSError, struct.error, KeyError):
        pass
    return found


class JobRunner:
    def __init__(self, platform: Platform):
        self.platform = platform
        self.db = platform.db
        self.settings = platform.settings
        self._wake = asyncio.Event()
        self._loop_task: asyncio.Task | None = None
        self._running: dict[int, asyncio.Task] = {}
        self._types: dict[int, str] = {}
        self._procs: dict[int, asyncio.subprocess.Process] = {}
        self._cancel_requested: set[int] = set()
        self._stopping = False

    # -- lifecycle ---------------------------------------------------------
    async def start(self) -> None:
        self.db.execute(
            "UPDATE jobs SET status = 'failed', error = 'Interrupted by a server restart - use Retry', "
            "finished_at = ? WHERE status = 'running'",
            [now()],
        )
        self._loop_task = asyncio.create_task(self._loop(), name="myllm-job-loop")

    async def stop(self) -> None:
        self._stopping = True
        if self._loop_task:
            self._loop_task.cancel()
        for proc in list(self._procs.values()):
            _terminate(proc)
        for task in list(self._running.values()):
            task.cancel()
        await asyncio.gather(*self._running.values(), return_exceptions=True)

    # -- public API --------------------------------------------------------
    def submit(self, job_type: str, config: dict[str, Any], model_id: int | None = None) -> dict[str, Any]:
        job_id = self.db.insert(
            "jobs", {"type": job_type, "status": "queued", "model_id": model_id, "config": config,
                     "metrics": {}, "result": {}, "created_at": now()},
        )
        self._wake.set()
        return self.get(job_id)

    def get(self, job_id: int) -> dict[str, Any]:
        job = self.db.get("jobs", job_id)
        if not job:
            raise registry.NotFound(f"Job {job_id} not found")
        return job

    def job_dir(self, job_id: int) -> Path:
        return self.settings.jobs_dir / str(job_id)

    async def cancel(self, job_id: int) -> dict[str, Any]:
        job = self.get(job_id)
        if job["status"] == "queued":
            self.db.update("jobs", job_id, {"status": "cancelled", "finished_at": now()})
        elif job["status"] == "running":
            self._cancel_requested.add(job_id)
            proc = self._procs.get(job_id)
            if proc:
                _terminate(proc)
            task = self._running.get(job_id)
            if task and job["type"] != "train":
                task.cancel()
        return self.get(job_id)

    def retry(self, job_id: int) -> dict[str, Any]:
        job = self.get(job_id)
        if job["status"] in ("queued", "running"):
            raise registry.Invalid("Job is still active")
        return self.submit(job["type"], job["config"], job["model_id"])

    def delete(self, job_id: int) -> None:
        job = self.get(job_id)
        if job["status"] in ("queued", "running"):
            raise registry.Invalid("Cancel the job before deleting it")
        job_dir = self.job_dir(job_id)
        in_use = self.db.one(
            "SELECT id FROM versions WHERE backend = 'hf' AND ref LIKE ?", [str(job_dir) + "%"]
        )
        if in_use:
            raise registry.Invalid("A model version is served from this job's files - delete that version first")
        shutil.rmtree(job_dir, ignore_errors=True)
        self.db.execute("DELETE FROM jobs WHERE id = ?", [job_id])

    # -- scheduling --------------------------------------------------------
    async def _loop(self) -> None:
        while True:
            try:
                self._schedule()
            except Exception:  # noqa: BLE001
                log.exception("job scheduler error")
            try:
                await asyncio.wait_for(self._wake.wait(), timeout=2.0)
            except asyncio.TimeoutError:
                pass
            self._wake.clear()

    def _schedule(self) -> None:
        train_busy = any(t == "train" for t in self._types.values())
        misc_busy = sum(1 for t in self._types.values() if t != "train")
        for job in self.db.all("SELECT * FROM jobs WHERE status = 'queued' ORDER BY id"):
            if job["id"] in self._running:
                continue
            if job["type"] == "train":
                if train_busy:
                    continue
                train_busy = True
            else:
                if misc_busy >= max(1, self.settings.eval_concurrency):
                    continue
                misc_busy += 1
            self._types[job["id"]] = job["type"]
            self._running[job["id"]] = asyncio.create_task(self._run(job), name=f"myllm-job-{job['id']}")

    async def _run(self, job: dict[str, Any]) -> None:
        job_id = job["id"]
        self.db.update("jobs", job_id, {"status": "running", "started_at": now(), "error": None, "progress": 0})
        handler = {"train": self._run_train, "eval": self._run_eval, "import": self._run_import}.get(job["type"])
        try:
            if handler is None:
                raise JobError(f"Unknown job type {job['type']}")
            result = await handler(job)
            if job_id in self._cancel_requested:
                raise asyncio.CancelledError
            self.db.update("jobs", job_id, {"status": "succeeded", "progress": 1.0, "result": result or {},
                                            "finished_at": now()})
        except asyncio.CancelledError:
            if self._stopping and job_id not in self._cancel_requested:
                self.db.update("jobs", job_id, {"status": "failed", "error": SHUTDOWN_MESSAGE, "finished_at": now()})
            else:
                self.db.update("jobs", job_id, {"status": "cancelled", "finished_at": now()})
        except Exception as exc:  # noqa: BLE001
            log.warning("job %s failed: %s", job_id, exc)
            error = SHUTDOWN_MESSAGE if self._stopping else str(exc)
            self.db.update("jobs", job_id, {"status": "failed", "error": error, "finished_at": now()})
        finally:
            self._running.pop(job_id, None)
            self._types.pop(job_id, None)
            self._procs.pop(job_id, None)
            self._cancel_requested.discard(job_id)
            self._wake.set()

    # -- training ----------------------------------------------------------
    async def _free_gpu_for_training(self) -> list[str]:
        """Models that Ollama keeps on the GPU (30 minutes after their last use) can leave too little memory for
        training, e.g. on an 8 GB card: unload them when the training will run on a GPU."""
        if not self.settings.free_gpu_for_training:
            return []
        env = await system.training_environment(self.settings.python_executable)
        if not (env.get("cuda") or env.get("mps")):
            return []
        return await self.platform.ollama.free_gpu()

    async def _run_train(self, job: dict[str, Any]) -> dict[str, Any]:
        cfg = job["config"]
        model = registry.get_model(self.db, job["model_id"])
        dataset = ds.get(self.db, cfg["dataset_id"])
        job_dir = self.job_dir(job["id"])
        if job_dir.exists():
            shutil.rmtree(job_dir)
        job_dir.mkdir(parents=True)
        output_dir = job_dir / "output"
        config_path = job_dir / "config.json"
        target = cfg.get("target", "ollama")
        want_gguf = target == "ollama" and self.settings.gguf_enabled
        script_config = train_script_config(
            cfg, dataset["path"], str(output_dir), gguf=self.settings.gguf_type if want_gguf else None,
            llama_cpp_dir=str(self.settings.llama_cpp_dir), llama_cpp_ref=self.settings.llama_cpp_ref or None,
        )
        if is_service_target(target):
            script_config["merge"] = False  # the service runs the base model and serves the adapter on top of it
        config_path.write_text(json.dumps(script_config, indent=2))

        freed = await self._free_gpu_for_training()
        if freed:
            with open(job_dir / "train.log", "a", encoding="utf-8") as fh:
                fh.write(f"Unloaded from Ollama to free GPU memory for training: {', '.join(freed)}\n")

        env = {**os.environ, "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false",
               # UTF-8 output on every OS (Windows would use its ANSI code page and fail on e.g. emoji)
               "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8",
               "MYLLM_PARENT_PID": str(os.getpid())}  # the trainer stops if this server dies
        proc = await asyncio.create_subprocess_exec(
            self.settings.python_executable, "-u", str(TRAIN_SCRIPT), "--config", str(config_path),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT, cwd=str(job_dir), env=env,
            limit=1024 * 1024, **SEPARATE_PROCESS_GROUP,
        )
        self._procs[job["id"]] = proc
        metrics: dict[str, Any] = {"history": [], "val": []}
        last_error = None
        done: dict[str, Any] | None = None
        last_flush = 0.0
        with open(job_dir / "train.log", "ab") as log_file:
            assert proc.stdout is not None
            async for raw in proc.stdout:
                log_file.write(raw)
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith(EVENT_PREFIX):
                    continue
                try:
                    event = json.loads(line[len(EVENT_PREFIX):])
                except json.JSONDecodeError:
                    continue
                kind = event.get("event")
                update: dict[str, Any] = {}
                if kind == "start":
                    metrics.update({k: event.get(k) for k in ("total_steps", "train_examples", "val_examples",
                                                              "trainable_params", "total_params", "device")})
                    metrics["stage"] = "training"
                elif kind == "status":
                    metrics["stage"] = event.get("stage")
                elif kind == "progress":
                    metrics["history"].append({k: event[k] for k in ("step", "loss", "lr", "epoch") if k in event})
                    metrics["history"] = metrics["history"][-MAX_HISTORY:]
                    metrics["loss"] = event.get("loss")
                    metrics["eta_seconds"] = event.get("eta_seconds")
                    if event.get("gpu_memory_gb") is not None:
                        metrics["gpu_memory_gb"] = event["gpu_memory_gb"]
                    if event.get("total_steps"):
                        update["progress"] = round(0.95 * event["step"] / event["total_steps"], 4)
                elif kind == "eval":
                    metrics["val"].append({"epoch": event.get("epoch"), "val_loss": event.get("val_loss")})
                    metrics["val_loss"] = event.get("val_loss")
                elif kind == "error":
                    last_error = event.get("message")
                elif kind == "sample":
                    metrics.setdefault("samples", []).append({"prompt": event.get("prompt"),
                                                              "answer": event.get("answer")})
                elif kind == "warning":
                    metrics.setdefault("warnings", []).append(event.get("message"))
                elif kind == "done":
                    done = event
                if time.monotonic() - last_flush > 1.0 or kind in ("start", "eval", "done", "status"):
                    update["metrics"] = metrics
                    last_flush = time.monotonic()
                if update:
                    self.db.update("jobs", job["id"], update)
        rc = await proc.wait()
        self.db.update("jobs", job["id"], {"metrics": metrics})
        if job["id"] in self._cancel_requested:
            raise asyncio.CancelledError
        if rc != 0 or done is None:
            raise JobError(last_error or f"Trainer exited with code {rc} - see the job log")

        merged, adapter = done.get("merged_dir"), done.get("adapter_dir")
        if is_service_target(target) and not adapter:
            raise JobError("Training finished but produced no LoRA adapter")
        if not is_service_target(target) and not merged:
            raise JobError("Training finished but produced no merged model")
        metrics["stage"] = "registering"
        self.db.update("jobs", job["id"], {"metrics": metrics, "progress": 0.97})
        source = {"type": "fine-tune", "job_id": job["id"], "base_model": cfg["base_model"],
                  "dataset_id": dataset["id"], "dataset": dataset["name"], "method": cfg.get("method", "lora"),
                  "metrics": done.get("metrics", {})}
        gguf_path = Path(done["gguf_path"]) if done.get("gguf_path") else None
        version, warning = await register_model(
            self.platform, model, target, model_dir=Path(merged) if merged else None, gguf=gguf_path,
            adapter_dir=Path(adapter) if adapter else None,
            system_prompt=cfg.get("system_prompt"), params=cfg.get("params"),
            notes=cfg.get("notes") or f"Fine-tuned from {cfg['base_model']} on '{dataset['name']}'",
            source=source, promote=bool(cfg.get("auto_promote")) and not cfg.get("eval_dataset_id"),
        )
        result: dict[str, Any] = {"version_id": version["id"], "version": version["number"],
                                  "backend": version["backend"], "ref": version["ref"],
                                  "metrics": done.get("metrics", {})}
        if warning:
            result["warning"] = warning
        if cfg.get("eval_dataset_id"):
            result["eval_job_id"] = self._queue_followup_eval(model, version, cfg)["id"]
        return result

    def _queue_followup_eval(self, model, version, cfg) -> dict[str, Any]:
        specs = [f"{model['name']}@{version['number']}"]
        baseline = None
        if model.get("prod_version_id"):
            prod = registry.get_version(self.db, model["prod_version_id"])
            if prod["id"] != version["id"]:
                baseline = prod
                specs.append(f"{model['name']}@{prod['number']}")
        # a cap on the answer length: a fresh fine-tune that never stops talking would otherwise keep the GPU busy
        # for minutes per question (an evaluation needs short answers anyway)
        eval_cfg: dict[str, Any] = {"dataset_id": cfg["eval_dataset_id"], "models": specs,
                                    "judge_model": cfg.get("judge_model") or None,
                                    "params": {"temperature": 0, "max_tokens": EVAL_MAX_TOKENS}}
        if cfg.get("auto_promote"):
            eval_cfg["promote"] = {"model_id": model["id"], "candidate_version_id": version["id"],
                                   "candidate": specs[0], "baseline": specs[1] if baseline else None}
        return self.submit("eval", eval_cfg, model["id"])

    # -- evaluation --------------------------------------------------------
    async def _run_eval(self, job: dict[str, Any]) -> dict[str, Any]:
        cfg = job["config"]
        dataset = ds.get(self.db, cfg["dataset_id"])
        rows = ds.read_rows(dataset)
        if cfg.get("max_items"):
            rows = rows[: int(cfg["max_items"])]
        specs: list[str] = list(dict.fromkeys(cfg.get("models") or []))
        if not specs:
            raise JobError("No models to evaluate")
        for spec in specs + ([cfg["judge_model"]] if cfg.get("judge_model") else []):
            registry.resolve(self.db, spec)  # validate before spending time
        params = cfg.get("params") or {"temperature": 0}
        # the evaluation's answer-length cap applies only where a version sets none of its own
        spec_params = {spec: {k: v for k, v in params.items()
                              if not (k == "max_tokens" and registry.resolve(self.db, spec).params.get("max_tokens"))}
                       for spec in specs}
        job_dir = self.job_dir(job["id"])
        job_dir.mkdir(parents=True, exist_ok=True)
        total = len(rows) * len(specs)
        completed = 0
        semaphore = asyncio.Semaphore(4)
        all_items: dict[str, list[dict[str, Any]]] = {s: [] for s in specs}

        async def run_one(spec: str, index: int, row: dict[str, Any]) -> dict[str, Any]:
            nonlocal completed
            async with semaphore:
                item: dict[str, Any] = {"model": spec, "index": index}
                started = time.perf_counter()
                try:
                    result = await chat_once(self.platform, spec, row["messages"], spec_params[spec])
                    item["output"] = result.content
                    item["latency_ms"] = int((time.perf_counter() - started) * 1000)
                    item["completion_tokens"] = result.completion_tokens
                    judge_score = None
                    if cfg.get("judge_model"):
                        question = "\n".join(f"{m['role']}: {m['content']}" for m in row["messages"])
                        verdict = await chat_once(
                            self.platform, cfg["judge_model"],
                            evals.judge_messages(question, result.content, row.get("expected")),
                            {"temperature": 0, "max_tokens": 16, "think": False},
                        )
                        judge_score = evals.parse_judge_score(verdict.content)
                        item["judge_reply"] = verdict.content.strip()[:200]  # to see why it graded so
                    item.update(evals.score_item(result.content, row, judge_score))
                except Exception as exc:  # noqa: BLE001
                    item.update({"error": str(exc), "score": 0.0})
                completed += 1
                if completed % 5 == 0 or completed == total:
                    self.db.update("jobs", job["id"], {"progress": round(completed / total, 4)})
                return item

        tasks = [run_one(spec, i, row) for spec in specs for i, row in enumerate(rows)]
        for item in await asyncio.gather(*tasks):
            all_items[item["model"]].append(item)
        with open(job_dir / "results.jsonl", "w", encoding="utf-8") as fh:
            for spec in specs:
                for item in sorted(all_items[spec], key=lambda x: x["index"]):
                    row = rows[item["index"]]
                    fh.write(json.dumps({**item, "prompt": row["messages"], "expected": row.get("expected")},
                                        ensure_ascii=False) + "\n")
        summaries = {spec: evals.summarize(all_items[spec]) for spec in specs}
        result: dict[str, Any] = {"dataset": dataset["name"], "items": len(rows), "models": summaries}
        failed = [s for s, summary in summaries.items() if summary["errors"] == summary["items"]]
        if failed and len(failed) == len(specs):
            first_error = next(i["error"] for i in all_items[specs[0]] if i.get("error"))
            raise JobError(f"Every request failed, e.g.: {first_error}")
        promote = cfg.get("promote")
        if promote:
            result["promotion"] = self._maybe_promote(promote, summaries)
        return result

    def _maybe_promote(self, promote: dict[str, Any], summaries: dict[str, Any]) -> dict[str, Any]:
        candidate = summaries.get(promote["candidate"], {})
        baseline = summaries.get(promote["baseline"]) if promote.get("baseline") else None
        cand_score = candidate.get("score", 0.0)
        base_score = baseline.get("score", 0.0) if baseline else None
        if base_score is None or cand_score >= base_score:
            registry.promote_version(self.db, promote["model_id"], promote["candidate_version_id"])
            return {"promoted": True, "candidate_score": cand_score, "baseline_score": base_score}
        return {"promoted": False, "candidate_score": cand_score, "baseline_score": base_score,
                "reason": "candidate scored lower than the current production version"}

    # -- import ------------------------------------------------------------
    async def _run_import(self, job: dict[str, Any]) -> dict[str, Any]:
        cfg = job["config"]
        model = registry.get_model(self.db, job["model_id"])
        upload = Path(cfg["upload_path"])
        if not upload.exists():
            raise JobError("Uploaded file is gone")
        number = registry.next_version_number(self.db, model["id"])
        dest = self.settings.models_dir / model["name"] / f"v{number}"
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True)
        try:
            result = await self._import_files(job, model, upload, dest, number)
        except BaseException:
            shutil.rmtree(dest, ignore_errors=True)  # nothing half-imported is left behind
            raise
        if is_service_target(cfg.get("target", "ollama")):
            shutil.rmtree(dest, ignore_errors=True)  # the adapter was copied to v<N>-adapter: the rest is not needed
        return result

    async def _import_files(self, job: dict[str, Any], model: dict[str, Any], upload: Path, dest: Path,
                            number: int) -> dict[str, Any]:
        cfg = job["config"]
        original_name = Path(cfg.get("filename") or upload.name).name
        target = cfg.get("target", "ollama")
        adapter = None
        if original_name.lower().endswith(".gguf"):
            if is_service_target(target):
                raise JobError(f"'{target}' loads LoRA adapters: upload the archive of a training run (with its "
                               f"adapter/ folder), or import the .gguf into ollama")
            gguf = dest / original_name
            shutil.move(str(upload), gguf)
            model_dir = None
            target = "ollama"
        else:
            await asyncio.to_thread(safe_extract, upload, dest)
            upload.unlink(missing_ok=True)
            model_dir = find_model_dir(dest)
            gguf = find_gguf(dest)
            adapter = find_adapter_dir(dest)
            if is_service_target(target) and adapter is None:
                raise JobError(f"No LoRA adapter (adapter_config.json + adapter_model.safetensors) in the archive: "
                               f"'{target}' loads adapters on top of its base model")
            if not is_service_target(target) and model_dir is None and gguf is None:
                raise JobError("No model found in the archive (expected a folder with config.json + "
                               "*.safetensors, or a .gguf file)")
            if model_dir is None and not is_service_target(target):
                target = "ollama"
        self.db.update("jobs", job["id"], {"progress": 0.5})
        meta = {}
        meta_file = (model_dir or (gguf.parent if gguf else adapter)) / "myllm_meta.json"
        if not meta_file.exists() and gguf is not None:
            meta_file = next(iter(sorted(dest.rglob("myllm_meta.json"))), meta_file)
        if meta_file.exists():
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                meta = {}
        if not meta.get("base_model") and adapter is not None:
            try:  # PEFT records the base model the adapter was trained on
                base = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8")).get(
                    "base_model_name_or_path")
            except (OSError, json.JSONDecodeError):
                base = None
            if base:
                meta = {**meta, "base_model": base}
        source = {"type": "import", "file": original_name, "base_model": meta.get("base_model"),
                  "metrics": meta.get("metrics")}
        version, warning = await register_model(
            self.platform, model, target, model_dir=model_dir, gguf=gguf, adapter_dir=adapter,
            system_prompt=cfg.get("system_prompt"),
            params=cfg.get("params"), notes=cfg.get("notes") or f"Imported from {original_name}", source=source,
            promote=bool(cfg.get("promote")), number=number,
        )
        result = {"version_id": version["id"], "version": version["number"], "backend": version["backend"],
                  "ref": version["ref"]}
        if warning:
            result["warning"] = warning
        return result


async def convert_to_gguf(platform: Platform, model_dir: Path) -> Path:
    """Run llama.cpp's converter (through train.py --gguf-only) in the training Python environment."""
    settings = platform.settings
    out = model_dir.parent / f"model-{settings.gguf_type}.gguf"
    proc = await asyncio.create_subprocess_exec(
        settings.python_executable, str(TRAIN_SCRIPT), "--gguf-only", str(model_dir), "--outtype",
        settings.gguf_type, "--outfile", str(out), "--llama-cpp-dir", str(settings.llama_cpp_dir),
        *(["--llama-cpp-ref", settings.llama_cpp_ref] if settings.llama_cpp_ref else []),
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "MYLLM_PARENT_PID": str(os.getpid())},
    )
    _, err = await proc.communicate()
    if proc.returncode != 0 or not out.exists():
        raise JobError(err.decode("utf-8", "replace").strip()[-800:] or "GGUF conversion failed")
    return out


async def register_model(
    platform: Platform,
    model: dict[str, Any],
    target: str,
    *,
    model_dir: Path | None = None,
    gguf: Path | None = None,
    adapter_dir: Path | None = None,
    system_prompt: str | None,
    params: dict[str, Any] | None,
    notes: str,
    source: dict[str, Any],
    promote: bool,
    number: int | None = None,
) -> tuple[dict[str, Any], str | None]:
    """Make trained weights servable and register them as a new version.

    For an inference service (vLLM, SGLang) the LoRA adapter is copied next to the model's other versions and
    loaded into the running server, which serves it on top of the base model it runs.

    For Ollama the weights go in as GGUF: recent Ollama releases only import raw safetensors through their MLX
    engine, which most Linux servers do not have. Order of attempts: existing GGUF -> convert the HF folder to
    GGUF -> direct safetensors import -> serve the HF folder with transformers ('hf' backend). An Ollama import
    only counts once the model has answered (see _try_model).
    """
    number = number or registry.next_version_number(platform.db, model["id"])
    problems: list[str] = []
    if system_prompt is None:
        prod = model.get("prod_version_id")
        system_prompt = registry.get_version(platform.db, prod)["system_prompt"] if prod else ""

    if target == "ollama":
        name = ollama_model_name(model["name"], number)
        backend = ref = None
        arch, hint = model_identity(model_dir, gguf)
        profile = ollama_chat_profile(arch, " ".join([hint, str(source.get("base_model") or "")]))
        if gguf is None and model_dir is not None and platform.settings.gguf_enabled:
            try:
                gguf = await convert_to_gguf(platform, model_dir)
            except JobError as exc:
                problems.append(f"GGUF conversion failed: {exc}")
        for path, what in ((gguf, "GGUF file"), (model_dir, "safetensors folder")):
            if path is None or backend is not None:
                continue
            try:
                note = await platform.ollama.import_directory(name, path, **profile)
            except BackendError as exc:
                problems.append(f"Ollama rejected the {what}: {exc}")
                continue
            problem = await _try_model(platform, name, what)
            if problem is not None and problem.startswith("Ollama cannot run"):
                problems.append(problem)
                continue
            backend, ref = "ollama", name
            problems.extend(p for p in (note, problem) if p)
            if path is gguf:
                source = {**source, "gguf": str(gguf)}  # lets a restore re-create the Ollama model later
        if backend is None:
            if model_dir is not None and hf_available() and "hf" in platform.backends:
                backend, ref = "hf", str(model_dir)
                problems.append("serving with the 'hf' (transformers) backend instead")
            else:
                raise JobError("; ".join(problems) or "Nothing to import")
    elif target == "hf":
        if model_dir is None:
            raise JobError("The 'hf' backend needs a Hugging Face model folder, not a .gguf file")
        backend, ref = "hf", str(model_dir)
    elif target in platform.services:
        if adapter_dir is None:
            raise JobError(f"'{target}' serves LoRA adapters on top of its base model: fine-tune with method "
                           f"lora or qlora, or deploy to ollama / hf")
        ref, dest = adapter_model_name(model["name"], number), None
        try:
            dest = await deploy_adapter(platform, target, ref, adapter_dir, model["name"], number,
                                        source.get("base_model"), problems)
        except BackendError as exc:
            raise JobError(f"The inference service '{target}' could not load the adapter: {exc}") from exc
        backend, source = target, {**source, "adapter_dir": str(dest)}
    else:
        raise JobError(f"Unknown deployment target '{target}'")
    version = registry.create_version(
        platform.db, model["id"], backend=backend, ref=ref, system_prompt=system_prompt or "",
        params=params, notes=notes, source=source, number=number, promote=promote,
    )
    return version, "\n".join(problems) or None


async def deploy_adapter(platform: Platform, service: str, name: str, adapter_dir: Path, model_name: str,
                         number: int, base_model: str | None, problems: list[str]) -> Path:
    """Copy a LoRA adapter to <data>/models/<model>/v<N>-adapter and load it into the service as ``name``."""
    backend = platform.services[service]
    dest = platform.settings.models_dir / model_name / f"v{number}-adapter"
    if Path(adapter_dir).resolve() != dest.resolve():
        shutil.rmtree(dest, ignore_errors=True)
        await asyncio.to_thread(shutil.copytree, adapter_dir, dest)
    try:
        served = await backend.list_models()
    except BackendError:
        served = []
    names = {str(m.get("id")) for m in served} | {str(m.get("root")) for m in served if m.get("root")}
    if base_model and served and base_model not in names:
        problems.append(f"'{service}' runs {', '.join(sorted(str(m['id']) for m in served))}, not {base_model} that "
                        f"the adapter was trained on: start it with that base model for the adapter to work")
    try:  # an adapter left under this name (e.g. its version was deleted while the service was down) is stale
        await backend.unload_lora(name)
    except BackendError:
        pass
    try:
        await backend.load_lora(name, platform.service_path(service, dest))
    except BackendError as exc:
        shutil.rmtree(dest, ignore_errors=True)
        if "rank" in str(exc).lower():
            exc = BackendError(f"{exc} - start vLLM with a larger --max-lora-rank (at least the LoRA rank r)",
                               status=exc.status)
        raise exc
    return dest


# Ollama errors that say "not now" (memory, a slow load) rather than "never" (a file or format it cannot use)
_TRANSIENT_ERRORS = ("memory", "alloc", "timed out", "signal: killed", "no space")
# ...and those that mean the GGUF file itself is in a layout this Ollama's llama.cpp cannot read
_FORMAT_ERRORS = ("error loading model", "check_tensor_dims", "unknown model architecture", "wrong number of tensors")


async def _try_model(platform: Platform, name: str, what: str) -> str | None:
    """Run a freshly imported model once, so that a model Ollama cannot use fails the import, not the first chat.

    Returns None if it answered, a warning if it could not run for now (e.g. memory), or a message starting with
    "Ollama cannot run" if it never will (the model is then removed from Ollama again).
    """
    try:
        await platform.ollama.try_model(name)
        return None
    except BackendError as exc:
        # Ollama often repeats llama.cpp's error on a second line
        text = "; ".join(dict.fromkeys(line.strip() for line in str(exc).splitlines() if line.strip()))
    if any(marker in text.lower() for marker in _TRANSIENT_ERRORS):
        return f"imported into Ollama, but it could not run the model right now: {text}"
    try:
        await platform.ollama.delete_model(name)
    except BackendError:
        pass
    version = await platform.ollama.version() or "?"
    hint = ""
    if what == "GGUF file" and any(marker in text for marker in _FORMAT_ERRORS):
        hint = (f" - the GGUF converter (llama.cpp) is newer than the one inside Ollama {version}: update Ollama, or "
                f"set MYLLM_LLAMA_CPP_REF to the llama.cpp commit it bundles ('llama-server --version' in Ollama's "
                f"lib folder shows it) and import again")
    elif "unknown renderer" in text or "unknown parser" in text:
        hint = f" - Ollama {version} does not know this model family's chat format yet: update Ollama"
    return f"Ollama cannot run the {what}: {text}{hint}"


def safe_extract(archive: Path, dest: Path) -> None:
    dest = dest.resolve()
    name = archive.name.lower()
    if name.endswith(".zip"):
        with zipfile.ZipFile(archive) as zf:
            for member in zf.namelist():
                target = (dest / member).resolve()
                if not str(target).startswith(str(dest) + os.sep) and target != dest:
                    raise JobError(f"Unsafe path in archive: {member}")
            zf.extractall(dest)
        return
    if not (name.endswith(".tar.gz") or name.endswith(".tgz") or name.endswith(".tar")):
        raise JobError("Unsupported file type. Upload .gguf, .zip, .tar.gz or .tar")
    with tarfile.open(archive) as tf:
        for member in tf.getmembers():
            target = (dest / member.name).resolve()
            if not str(target).startswith(str(dest) + os.sep) and target != dest:
                raise JobError(f"Unsafe path in archive: {member.name}")
            if member.issym() or member.islnk() or member.isdev():
                raise JobError(f"Links/devices are not allowed in archives: {member.name}")
        try:
            tf.extractall(dest, filter="data")
        except TypeError:  # Python without extraction filters
            tf.extractall(dest)


def find_model_dir(root: Path) -> Path | None:
    """A Hugging Face model folder (config.json + weights), preferring one called 'merged'."""
    candidates = []
    for config in root.rglob("config.json"):
        folder = config.parent
        if any(folder.glob("*.safetensors")) or any(folder.glob("*.bin")):
            candidates.append(folder)
    if candidates:
        candidates.sort(key=lambda p: (p.name != "merged", len(p.parts)))
        return candidates[0]
    return None


def find_adapter_dir(root: Path) -> Path | None:
    """A PEFT LoRA adapter folder (adapter_config.json + weights), e.g. 'adapter/' in a remote run's archive."""
    folders = sorted((c.parent for c in root.rglob("adapter_config.json")
                      if any(c.parent.glob("adapter_model.*"))), key=lambda p: len(p.parts))
    return folders[0] if folders else None


def find_gguf(root: Path) -> Path | None:
    ggufs = sorted(root.rglob("*.gguf"), key=lambda p: (len(p.parts), p.name))
    return ggufs[0] if ggufs else None


def _terminate(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    if sys.platform == "win32":
        # the whole tree: a venv's python.exe is a launcher that runs the real interpreter as its child, and the
        # trainer may be running llama.cpp's converter
        result = subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
        if result.returncode == 0:
            return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, AttributeError):
        try:
            proc.terminate()
        except ProcessLookupError:
            pass
