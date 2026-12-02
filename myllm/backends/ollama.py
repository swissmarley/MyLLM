"""Ollama backend: runs open-weight models (Llama, Qwen, Mistral, Gemma, ...) locally, CPU or GPU."""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from typing import Any, AsyncIterator

import httpx

from .base import Backend, BackendError, BackendHealth, ChatResult, StreamChunk

_OPTION_MAP = {
    "temperature": "temperature",
    "top_p": "top_p",
    "top_k": "top_k",
    "max_tokens": "num_predict",
    "seed": "seed",
    "presence_penalty": "presence_penalty",
    "frequency_penalty": "frequency_penalty",
    "repeat_penalty": "repeat_penalty",
    "num_ctx": "num_ctx",
}

_CHUNK = 4 * 1024 * 1024


def to_options(params: dict[str, Any]) -> dict[str, Any]:
    options: dict[str, Any] = {}
    for key, target in _OPTION_MAP.items():
        if params.get(key) is not None:
            options[target] = params[key]
    stop = params.get("stop")
    if stop:
        options["stop"] = [stop] if isinstance(stop, str) else list(stop)
    return options


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(_CHUNK), b""):
            digest.update(block)
    return "sha256:" + digest.hexdigest()


async def _file_chunks(path: Path) -> AsyncIterator[bytes]:
    with open(path, "rb") as fh:
        while True:
            block = await asyncio.to_thread(fh.read, _CHUNK)
            if not block:
                break
            yield block


class OllamaBackend(Backend):
    name = "ollama"

    def __init__(self, base_url: str, timeout: float = 600.0, keep_alive: str = "30m",
                 transport: httpx.AsyncBaseTransport | None = None):
        self.base_url = base_url
        self.keep_alive = keep_alive
        self._client = httpx.AsyncClient(
            base_url=base_url,
            timeout=httpx.Timeout(timeout, connect=10.0),
            transport=transport,
        )

    async def close(self) -> None:
        await self._client.aclose()

    # -- helpers -----------------------------------------------------------
    async def _request(self, method: str, path: str, **kwargs) -> httpx.Response:
        try:
            response = await self._client.request(method, path, **kwargs)
        except httpx.ConnectError as exc:
            raise BackendError(f"Cannot reach Ollama at {self.base_url}: {exc}", status=503) from exc
        except httpx.TimeoutException as exc:
            raise BackendError("Ollama request timed out", status=504) from exc
        if response.status_code >= 400:
            raise BackendError(self._error_text(response), status=response.status_code)
        return response

    @staticmethod
    def _error_text(response: httpx.Response) -> str:
        try:
            return "Ollama: " + str(response.json().get("error", response.text))
        except Exception:
            return f"Ollama HTTP {response.status_code}: {response.text[:300]}"

    def _chat_body(self, ref, messages, params, stream: bool) -> dict[str, Any]:
        body = {
            "model": ref,
            "messages": messages,
            "stream": stream,
            "options": to_options(params),
            "keep_alive": self.keep_alive,
        }
        if params.get("think") is not None:
            body["think"] = bool(params["think"])
        return body

    @staticmethod
    def _no_thinking_support(exc: BackendError) -> bool:
        return "does not support thinking" in str(exc)

    # -- inference ---------------------------------------------------------
    async def chat(self, ref, messages, params) -> ChatResult:
        body = self._chat_body(ref, messages, params, False)
        try:
            response = await self._request("POST", "/api/chat", json=body)
        except BackendError as exc:
            if not (body.get("think") and self._no_thinking_support(exc)):
                raise
            body.pop("think")  # asked to think, but this model cannot: answer normally
            response = await self._request("POST", "/api/chat", json=body)
        data = response.json()
        message = data.get("message", {})
        return ChatResult(
            content=message.get("content", ""),
            reasoning=message.get("thinking") or "",
            prompt_tokens=int(data.get("prompt_eval_count") or 0),
            completion_tokens=int(data.get("eval_count") or 0),
            finish_reason=_finish(data.get("done_reason")),
        )

    async def stream_chat(self, ref, messages, params) -> AsyncIterator[StreamChunk]:
        body = self._chat_body(ref, messages, params, True)
        try:
            async for chunk in self._stream(body):
                yield chunk
        except BackendError as exc:
            if not (body.get("think") and self._no_thinking_support(exc)):
                raise
            body.pop("think")
            async for chunk in self._stream(body):
                yield chunk

    async def _stream(self, body: dict[str, Any]) -> AsyncIterator[StreamChunk]:
        try:
            async with self._client.stream("POST", "/api/chat", json=body) as response:
                if response.status_code >= 400:
                    await response.aread()
                    raise BackendError(self._error_text(response), status=response.status_code)
                async for line in response.aiter_lines():
                    if not line.strip():
                        continue
                    data = json.loads(line)
                    if data.get("error"):
                        raise BackendError("Ollama: " + str(data["error"]))
                    message = data.get("message", {})
                    delta, thinking = message.get("content", ""), message.get("thinking") or ""
                    if delta or thinking:
                        yield StreamChunk(delta=delta, reasoning=thinking)
                    if data.get("done"):
                        yield StreamChunk(
                            done=True,
                            prompt_tokens=int(data.get("prompt_eval_count") or 0),
                            completion_tokens=int(data.get("eval_count") or 0),
                            finish_reason=_finish(data.get("done_reason")),
                        )
                        return
        except httpx.ConnectError as exc:
            raise BackendError(f"Cannot reach Ollama at {self.base_url}: {exc}", status=503) from exc

    async def embed(self, ref, inputs):
        response = await self._request("POST", "/api/embed", json={"model": ref, "input": inputs})
        return response.json().get("embeddings", [])

    # -- model management --------------------------------------------------
    async def list_models(self):
        response = await self._request("GET", "/api/tags")
        return response.json().get("models", [])

    async def health(self) -> BackendHealth:
        try:
            response = await self._client.get("/api/version", timeout=5.0)
            response.raise_for_status()
            return BackendHealth(self.name, True, f"Ollama {response.json().get('version', '?')} at {self.base_url}")
        except Exception as exc:  # noqa: BLE001
            return BackendHealth(self.name, False, f"not reachable at {self.base_url} ({type(exc).__name__})")

    async def pull(self, model: str) -> AsyncIterator[dict[str, Any]]:
        try:
            async with self._client.stream("POST", "/api/pull", json={"model": model, "stream": True},
                                           timeout=None) as response:
                if response.status_code >= 400:
                    await response.aread()
                    raise BackendError(self._error_text(response), status=response.status_code)
                async for line in response.aiter_lines():
                    if line.strip():
                        yield json.loads(line)
        except httpx.ConnectError as exc:
            raise BackendError(f"Cannot reach Ollama at {self.base_url}: {exc}", status=503) from exc

    async def delete_model(self, model: str) -> None:
        await self._request("DELETE", "/api/delete", json={"model": model})

    async def show(self, model: str) -> dict[str, Any]:
        response = await self._request("POST", "/api/show", json={"model": model})
        return response.json()

    async def push_blob(self, path: Path) -> str:
        digest = await asyncio.to_thread(sha256_file, path)
        try:
            head = await self._client.head(f"/api/blobs/{digest}")
            if head.status_code == 200:
                return digest
        except httpx.ConnectError as exc:
            raise BackendError(f"Cannot reach Ollama at {self.base_url}: {exc}", status=503) from exc
        await self._request("POST", f"/api/blobs/{digest}", content=_file_chunks(path), timeout=None)
        return digest

    async def create_model(
        self,
        name: str,
        *,
        files: dict[str, str] | None = None,
        from_model: str | None = None,
        system: str | None = None,
        parameters: dict[str, Any] | None = None,
        renderer: str | None = None,
        parser: str | None = None,
    ) -> None:
        body: dict[str, Any] = {"model": name, "stream": False}
        if renderer:
            body["renderer"] = renderer  # Ollama's built-in chat formatting for newer families (Gemma 4, Qwen3.5+)
        if parser:
            body["parser"] = parser  # splits reasoning / tool calls out of the raw output
        if files:
            body["files"] = files
        if from_model:
            body["from"] = from_model
        if system:
            body["system"] = system
        if parameters:
            body["parameters"] = parameters
        response = await self._request("POST", "/api/create", json=body, timeout=None)
        data = response.json() if response.content else {}
        if data.get("error"):
            raise BackendError("Ollama: " + str(data["error"]))

    async def import_directory(self, name: str, directory: Path, *, renderer: str | None = None,
                               parser: str | None = None) -> None:
        """Import a Hugging Face (safetensors) model directory or a single .gguf into Ollama."""
        directory = Path(directory)
        if directory.is_file():
            files = {directory.name: await self.push_blob(directory)}
        else:
            ggufs = sorted(directory.glob("*.gguf"))
            if ggufs:
                candidates = ggufs[:1]
            else:
                candidates = [
                    p for p in sorted(directory.iterdir())
                    if p.is_file() and (p.suffix in {".json", ".safetensors", ".model", ".txt", ".jinja"})
                    and p.name != "myllm_meta.json"
                ]
            if not candidates:
                raise BackendError(f"No model files found in {directory}", status=400)
            files = {}
            for path in candidates:
                files[path.name] = await self.push_blob(path)
        await self.create_model(name, files=files, renderer=renderer, parser=parser)


def _finish(reason: str | None) -> str:
    if reason in (None, "", "stop", "unload"):
        return "stop"
    if reason == "length":
        return "length"
    return reason
