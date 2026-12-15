"""The Platform object ties settings, database and backends together."""

from __future__ import annotations

import posixpath
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .backends import Backend, BackendError, EchoBackend, HFBackend, OllamaBackend, OpenAIServiceBackend
from .config import Settings
from .db import Database
from .services import endpoints


@dataclass
class Platform:
    settings: Settings
    db: Database
    backends: dict[str, Backend] = field(default_factory=dict)
    service_transport: Any = None  # tests: an httpx transport that stands in for the inference services
    _retired: list[Backend] = field(default_factory=list)

    @classmethod
    def create(cls, settings: Settings, ollama_transport=None, service_transport=None) -> "Platform":
        settings.ensure_dirs()
        settings.resolve_admin_token()
        db = Database(settings.db_path)
        backends: dict[str, Backend] = {
            "ollama": OllamaBackend(
                settings.ollama_url,
                timeout=settings.request_timeout,
                keep_alive=settings.ollama_keep_alive,
                transport=ollama_transport,
            )
        }
        if settings.enable_hf_backend:
            backends["hf"] = HFBackend(max_loaded=settings.hf_max_loaded)
        if settings.enable_echo_backend:
            backends["echo"] = EchoBackend()
        platform = cls(settings=settings, db=db, backends=backends, service_transport=service_transport)
        endpoints.sync_env(db, settings.services)
        for service in endpoints.list_services(db):
            platform.add_service(service)
        return platform

    def backend(self, name: str) -> Backend:
        try:
            return self.backends[name]
        except KeyError:
            raise BackendError(f"Unknown or disabled backend '{name}'", status=400) from None

    @property
    def ollama(self) -> OllamaBackend:
        return self.backends["ollama"]  # type: ignore[return-value]

    # -- inference services ------------------------------------------------
    def add_service(self, service: dict[str, Any]) -> OpenAIServiceBackend:
        """(Re)create the backend of a registered inference service."""
        backend = OpenAIServiceBackend(
            service["name"], service["base_url"], kind=service["kind"], api_key=service["api_key"],
            options=service["options"], timeout=self.settings.request_timeout, transport=self.service_transport,
        )
        backend.adapter_lookup = lambda ref, name=service["name"]: self.adapter_path(name, ref)
        old = self.backends.get(service["name"])
        if old is not None:
            self._retired.append(old)  # closed with the platform: requests may still be using its connections
        self.backends[service["name"]] = backend
        return backend

    async def remove_service(self, name: str) -> None:
        backend = self.backends.pop(name, None)
        if isinstance(backend, OpenAIServiceBackend):
            await backend.close()

    def service(self, name: str) -> OpenAIServiceBackend:
        backend = self.backends.get(name)
        if not isinstance(backend, OpenAIServiceBackend):
            raise BackendError(f"'{name}' is not an inference service", status=400)
        return backend

    @property
    def services(self) -> dict[str, OpenAIServiceBackend]:
        return {n: b for n, b in self.backends.items() if isinstance(b, OpenAIServiceBackend)}

    def service_path(self, service: str, local: Path | str) -> str:
        """Where a service sees a file of MyLLM's data folder: the same path, unless the service's adapter_root
        option says where that folder is mounted on its side (e.g. another container)."""
        backend = self.services.get(service)
        root = (backend.options.get("adapter_root") if backend else None) or ""
        local = Path(local)
        if not root:
            return str(local)
        try:
            relative = local.resolve().relative_to(self.settings.data_dir.resolve())
        except ValueError:
            return str(local)
        return posixpath.join(root.rstrip("/\\") or "/", *relative.parts)

    def adapter_path(self, service: str, ref: str) -> str | None:
        """The LoRA adapter behind a version that a service serves as ``ref``, as the service sees it."""
        row = self.db.one("SELECT source FROM versions WHERE backend = ? AND ref = ? ORDER BY id DESC LIMIT 1",
                          [service, ref])
        adapter = ((row or {}).get("source") or {}).get("adapter_dir")
        if not adapter or not Path(adapter).exists():
            return None
        return self.service_path(service, adapter)

    async def close(self) -> None:
        for backend in [*self.backends.values(), *self._retired]:
            await backend.close()
        self.db.close()
