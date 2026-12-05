"""The Platform object ties settings, database and backends together."""

from __future__ import annotations

from dataclasses import dataclass, field

from .backends import Backend, BackendError, EchoBackend, HFBackend, OllamaBackend
from .config import Settings
from .db import Database


@dataclass
class Platform:
    settings: Settings
    db: Database
    backends: dict[str, Backend] = field(default_factory=dict)

    @classmethod
    def create(cls, settings: Settings, ollama_transport=None) -> "Platform":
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
        return cls(settings=settings, db=db, backends=backends)

    def backend(self, name: str) -> Backend:
        try:
            return self.backends[name]
        except KeyError:
            raise BackendError(f"Unknown or disabled backend '{name}'", status=400) from None

    @property
    def ollama(self) -> OllamaBackend:
        return self.backends["ollama"]  # type: ignore[return-value]

    async def close(self) -> None:
        for backend in self.backends.values():
            await backend.close()
        self.db.close()
