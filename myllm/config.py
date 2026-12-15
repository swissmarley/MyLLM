"""Runtime settings, read from environment variables (prefix ``MYLLM_``)."""

from __future__ import annotations

import os
import re
import secrets
import sys
from dataclasses import dataclass, field
from pathlib import Path


def _env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(f"MYLLM_{name}")
    return value if value not in (None, "") else default


def _env_bool(name: str, default: bool) -> bool:
    value = _env(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    data_dir: Path
    ollama_url: str = "http://localhost:11434"
    admin_token: str = ""
    host: str = "127.0.0.1"  # this machine only; the Docker image sets MYLLM_HOST=0.0.0.0 inside the container
    port: int = 8000
    request_timeout: float = 600.0
    ollama_keep_alive: str = "30m"
    enable_echo_backend: bool = True
    enable_hf_backend: bool = True
    hf_max_loaded: int = 1
    python_executable: str = sys.executable
    max_upload_mb: int = 50_000
    cors_origins: list[str] = field(default_factory=list)
    eval_concurrency: int = 2
    gguf_type: str = "q8_0"
    llama_cpp_dir_override: Path | None = None
    llama_cpp_ref: str = ""
    image_urls: str = "public"  # "public": download http(s) image URLs from public hosts; "off": data: URLs only
    max_image_mb: int = 20
    free_gpu_for_training: bool = True  # unload Ollama's models from the GPU before a training job that uses it
    services: list[dict] = field(default_factory=list)  # inference services from MYLLM_SERVICES (see parse_services)

    # -- derived paths -------------------------------------------------
    @property
    def db_path(self) -> Path:
        return self.data_dir / "myllm.db"

    @property
    def datasets_dir(self) -> Path:
        return self.data_dir / "datasets"

    @property
    def jobs_dir(self) -> Path:
        return self.data_dir / "jobs"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def llama_cpp_dir(self) -> Path:
        if self.llama_cpp_dir_override:
            return self.llama_cpp_dir_override
        # one folder per pinned version, so that changing MYLLM_LLAMA_CPP_REF takes effect
        ref = re.sub(r"[^A-Za-z0-9._-]", "_", self.llama_cpp_ref)
        return self.data_dir / "tools" / (f"llama.cpp-{ref}" if ref else "llama.cpp")

    @property
    def gguf_enabled(self) -> bool:
        return self.gguf_type not in ("", "none", "off")

    def ensure_dirs(self) -> None:
        for path in (self.data_dir, self.datasets_dir, self.jobs_dir, self.models_dir, self.uploads_dir):
            path.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(cls) -> "Settings":
        data_dir = Path(_env("DATA_DIR", "./data")).expanduser().resolve()
        cors = _env("CORS_ORIGINS", "") or ""
        settings = cls(
            data_dir=data_dir,
            ollama_url=_env("OLLAMA_URL", "http://localhost:11434").rstrip("/"),
            admin_token=_env("ADMIN_TOKEN", "") or "",
            host=_env("HOST", "127.0.0.1"),
            port=int(_env("PORT", "8000")),
            request_timeout=float(_env("REQUEST_TIMEOUT", "600")),
            ollama_keep_alive=_env("OLLAMA_KEEP_ALIVE", "30m"),
            enable_echo_backend=_env_bool("ENABLE_ECHO", True),
            enable_hf_backend=_env_bool("ENABLE_HF", True),
            hf_max_loaded=int(_env("HF_MAX_LOADED", "1")),
            python_executable=_env("PYTHON", sys.executable),
            max_upload_mb=int(_env("MAX_UPLOAD_MB", "50000")),
            cors_origins=[o.strip() for o in cors.split(",") if o.strip()],
            eval_concurrency=int(_env("EVAL_CONCURRENCY", "2")),
            gguf_type=(_env("GGUF_TYPE", "q8_0") or "q8_0").lower(),
            llama_cpp_dir_override=Path(_env("LLAMA_CPP_DIR")).expanduser() if _env("LLAMA_CPP_DIR") else None,
            llama_cpp_ref=_env("LLAMA_CPP_REF", "") or "",
            image_urls=(_env("IMAGE_URLS", "public") or "public").lower(),
            max_image_mb=int(_env("MAX_IMAGE_MB", "20")),
            free_gpu_for_training=_env_bool("FREE_GPU_FOR_TRAINING", True),
            services=parse_services(_env("SERVICES", "") or "", os.environ),
        )
        return settings

    def resolve_admin_token(self) -> str:
        """Use MYLLM_ADMIN_TOKEN, else a token persisted in the data dir (created on first run)."""
        if self.admin_token:
            return self.admin_token
        self.ensure_dirs()
        token_file = self.data_dir / "admin_token"
        if token_file.exists():
            self.admin_token = token_file.read_text().strip()
        if not self.admin_token:
            self.admin_token = "myllm-admin-" + secrets.token_urlsafe(24)
            token_file.write_text(self.admin_token + "\n")
            try:
                token_file.chmod(0o600)
            except OSError:
                pass
        return self.admin_token


def parse_services(value: str, environ) -> list[dict]:
    """``MYLLM_SERVICES="gpu=http://gpu-box:8000/v1, cloud:openai=https://api.example.com/v1"`` -> service specs.

    Each entry is ``name=url`` or ``name:kind=url`` (kind: vllm, sglang, llamacpp, lmstudio, tgi, openai, other;
    default: recognised automatically). A service's API key, if it needs one, goes in
    ``MYLLM_SERVICE_<NAME>_API_KEY`` (the name upper-cased, '-' written as '_').
    """
    specs = []
    for entry in (value or "").split(","):
        entry = entry.strip()
        if not entry:
            continue
        left, sep, url = entry.partition("=")
        if not sep or not url.strip() or not left.strip():
            raise ValueError(f"MYLLM_SERVICES: '{entry}' should look like name=http://host:8000/v1")
        name, _, kind = left.strip().partition(":")
        key_var = "MYLLM_SERVICE_" + re.sub(r"[^A-Za-z0-9]", "_", name.strip()).upper() + "_API_KEY"
        specs.append({"name": name.strip().lower(), "kind": kind.strip().lower() or "auto",
                      "base_url": url.strip(), "api_key": environ.get(key_var, "")})
    return specs
