"""Ollama backend: runs open-weight models (Llama, Qwen, Mistral, Gemma, ...) locally, CPU or GPU."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from pathlib import Path
from typing import Any, AsyncIterator

import httpx

from .base import Backend, BackendError, BackendHealth, ChatResult, StreamChunk, normalize_tool_calls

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
    "min_p": "min_p",
}

_CHUNK = 4 * 1024 * 1024

# Ollama formats newer families with built-in code ("renderers") instead of a chat template. First release that
# knows each one, from the "requires" field of Ollama's official models (qwen3.5 / qwen3.6: 0.30.0, gemma4: 0.30.9,
# qwen3.8: 0.32.12), and an older renderer of the same architecture to use on an Ollama that is too old.
RENDERER_MIN_VERSION = {"qwen3.5": (0, 30, 0), "gemma4": (0, 30, 9), "qwen3.8": (0, 32, 12), "qwen4": (0, 40, 21)}
RENDERER_FALLBACK = {"qwen3.8": "qwen3.5"}


def parse_version(text: str | None) -> tuple[int, int, int] | None:
    """'0.32.11' -> (0, 32, 11); None if unknown or a development build ('0.0.0')."""
    match = re.match(r"\s*v?(\d+)\.(\d+)(?:\.(\d+))?", text or "")
    if not match:
        return None
    version = tuple(int(x or 0) for x in match.groups())
    return None if version == (0, 0, 0) else version  # type: ignore[return-value]


def _dotted(version: tuple[int, ...]) -> str:
    return ".".join(map(str, version))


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
    supports_tools = True
    supports_images = True  # if the model itself has vision; Ollama answers with a clear error otherwise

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

    def _chat_body(self, ref, messages, params, stream: bool, tools=None) -> dict[str, Any]:
        body = {
            "model": ref,
            "messages": ollama_messages(messages),
            "stream": stream,
            "options": to_options(params),
            "keep_alive": self.keep_alive,
        }
        think = params.get("think")
        if think is None and params.get("reasoning_effort"):
            think = str(params["reasoning_effort"]).lower() not in ("none", "minimal", "off")
        if think is not None:
            body["think"] = bool(think)
        if tools:
            body["tools"] = tools
        return body

    @staticmethod
    def _no_thinking_support(exc: BackendError) -> bool:
        return "does not support thinking" in str(exc)

    # -- inference ---------------------------------------------------------
    async def chat(self, ref, messages, params, tools=None) -> ChatResult:
        body = self._chat_body(ref, messages, params, False, tools)
        try:
            response = await self._request("POST", "/api/chat", json=body)
        except BackendError as exc:
            if not (body.get("think") and self._no_thinking_support(exc)):
                raise
            body.pop("think")  # asked to think, but this model cannot: answer normally
            response = await self._request("POST", "/api/chat", json=body)
        data = response.json()
        message = data.get("message", {})
        tool_calls = normalize_tool_calls(message.get("tool_calls"))
        return ChatResult(
            content=message.get("content", ""),
            reasoning=message.get("thinking") or "",
            tool_calls=tool_calls,
            prompt_tokens=int(data.get("prompt_eval_count") or 0),
            completion_tokens=int(data.get("eval_count") or 0),
            finish_reason="tool_calls" if tool_calls else _finish(data.get("done_reason")),
        )

    async def stream_chat(self, ref, messages, params, tools=None) -> AsyncIterator[StreamChunk]:
        body = self._chat_body(ref, messages, params, True, tools)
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
                called_tools = False
                async for line in response.aiter_lines():
                    if not line.strip():
                        continue
                    data = json.loads(line)
                    if data.get("error"):
                        raise BackendError("Ollama: " + str(data["error"]))
                    message = data.get("message", {})
                    delta, thinking = message.get("content", ""), message.get("thinking") or ""
                    tool_calls = normalize_tool_calls(message.get("tool_calls"))
                    called_tools = called_tools or bool(tool_calls)
                    if delta or thinking or tool_calls:
                        yield StreamChunk(delta=delta, reasoning=thinking, tool_calls=tool_calls)
                    if data.get("done"):
                        yield StreamChunk(
                            done=True,
                            prompt_tokens=int(data.get("prompt_eval_count") or 0),
                            completion_tokens=int(data.get("eval_count") or 0),
                            finish_reason="tool_calls" if called_tools else _finish(data.get("done_reason")),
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

    async def version(self) -> str | None:
        try:
            response = await self._client.get("/api/version", timeout=5.0)
            response.raise_for_status()
            return str(response.json().get("version") or "") or None
        except Exception:  # noqa: BLE001
            return None

    async def fit_renderer(self, renderer: str | None) -> tuple[str | None, str | None]:
        """The renderer to use with this Ollama: an older one of the same family if this Ollama predates it
        (Qwen3.8 -> Qwen3.5 before 0.32.12), plus a note saying so."""
        if not renderer:
            return renderer, None
        raw = await self.version()
        current = parse_version(raw)
        if current is None:
            return renderer, None
        chosen = renderer
        while chosen in RENDERER_FALLBACK and current < RENDERER_MIN_VERSION.get(chosen, (0, 0, 0)):
            chosen = RENDERER_FALLBACK[chosen]
        needed = RENDERER_MIN_VERSION.get(renderer, (0, 0, 0))
        if chosen != renderer:
            return chosen, (f"Ollama {raw} predates the '{renderer}' chat format (Ollama {_dotted(needed)}+), "
                            f"so the model uses '{chosen}' instead; update Ollama and retrain/re-import for the "
                            f"exact format")
        if current < RENDERER_MIN_VERSION.get(chosen, (0, 0, 0)):
            return chosen, (f"Ollama {raw} is older than {_dotted(RENDERER_MIN_VERSION[chosen])}, which this model "
                            f"family needs: update Ollama if the model does not load")
        return chosen, None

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

    async def free_gpu(self) -> list[str]:
        """Unload the models Ollama holds in GPU memory (they load again on their next request), so that a
        training job can use it. Returns their names; an unreachable Ollama has nothing to free."""
        try:
            response = await self._client.get("/api/ps", timeout=10.0)
            response.raise_for_status()
            loaded = response.json().get("models") or []
        except Exception:  # noqa: BLE001
            return []
        freed = []
        for model in loaded:
            name = model.get("name") or model.get("model")
            if not name or not model.get("size_vram"):
                continue
            try:  # an empty request with keep_alive 0 unloads the model
                await self._request("POST", "/api/generate", json={"model": name, "keep_alive": 0}, timeout=60.0)
                freed.append(name)
            except BackendError:
                pass
        return freed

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

    async def try_model(self, name: str) -> None:
        """Have the model answer one token: BackendError if Ollama cannot load or format it. Loading alone would
        miss a chat format this Ollama does not know (it accepts any renderer name when creating the model)."""
        await self._request("POST", "/api/chat", json={
            "model": name, "messages": [{"role": "user", "content": "Hi"}], "stream": False, "think": False,
            "options": {"num_predict": 1}, "keep_alive": self.keep_alive})

    async def import_directory(self, name: str, directory: Path, *, renderer: str | None = None,
                               parser: str | None = None) -> str | None:
        """Import a Hugging Face (safetensors) model directory or a single .gguf into Ollama.

        Returns a note when the chat format had to be adapted to an older Ollama, else None.
        """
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
        renderer, note = await self.fit_renderer(renderer)
        await self.create_model(name, files=files, renderer=renderer, parser=parser)
        return note


def ollama_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """MyLLM's neutral messages -> Ollama's: tool calls carry their arguments as an object and tool results
    name the tool (Ollama matches results by tool_name, OpenAI clients by tool_call_id)."""
    names: dict[str, str] = {}
    out = []
    for m in messages:
        msg: dict[str, Any] = {"role": m["role"], "content": m.get("content", "")}
        if m.get("images"):
            msg["images"] = m["images"]
        if m.get("tool_calls"):
            msg["tool_calls"] = [{"function": {"name": c["name"], "arguments": c["arguments"]}}
                                 for c in m["tool_calls"]]
            names.update({c["id"]: c["name"] for c in m["tool_calls"]})
        if m["role"] == "tool":
            name = m.get("name") or names.get(m.get("tool_call_id", ""))
            if name:
                msg["tool_name"] = name
        out.append(msg)
    return out


def _finish(reason: str | None) -> str:
    if reason in (None, "", "stop", "unload"):
        return "stop"
    if reason == "length":
        return "length"
    return reason
