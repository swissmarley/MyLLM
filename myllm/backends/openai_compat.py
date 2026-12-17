"""Inference services: OpenAI-compatible servers whose models MyLLM serves next to Ollama's.

vLLM, SGLang, llama.cpp's llama-server, LM Studio, Hugging Face TGI or a cloud API all expose
``/v1/chat/completions`` and ``/v1/models``. Each service registered in MyLLM becomes a backend named after it, so
its models are addressed as ``<service>:<model id>`` (e.g. ``gpu:Qwen/Qwen4-35B-A3B``) and can back the versions
of your own models like Ollama or transformers can.
"""

from __future__ import annotations

import base64
import binascii
import json
import logging
import re
from typing import Any, AsyncIterator, Callable
from urllib.parse import urlsplit, urlunsplit

import httpx

from .base import Backend, BackendError, BackendHealth, ChatResult, StreamChunk, new_call_id, normalize_tool_calls, \
    parse_arguments

log = logging.getLogger("myllm.services")

KINDS = ("auto", "vllm", "sglang", "llamacpp", "lmstudio", "tgi", "openai", "other")
# how "owned_by" in /v1/models starts on each server, to recognise it ("auto"): vLLM's Rust front end, its default
# for text-only models from 0.36, says "vllm-frontend-rs"
_OWNERS = {"vllm": "vllm", "sglang": "sglang", "llamacpp": "llamacpp"}
# servers that take sampling extras (top_k, min_p, repetition_penalty) and chat_template_kwargs; OpenAI's own API
# and some others refuse fields they do not know, so they get the standard ones only
EXTRAS_KINDS = {"vllm", "sglang", "llamacpp"}
# servers that load LoRA adapters at runtime: where the endpoint is (vLLM: under /v1, SGLang: at the server root)
_LORA_ENDPOINTS = {"vllm": "api", "sglang": "root"}
_LABELS = {"vllm": "vLLM", "sglang": "SGLang", "llamacpp": "llama.cpp server", "lmstudio": "LM Studio",
           "tgi": "TGI", "openai": "OpenAI-compatible API", "other": "OpenAI-compatible server",
           "auto": "OpenAI-compatible server"}
# reasoning efforts from least to most. A model may know only some of them (Qwen 4: off, low, high, xhigh): its server
# refuses the others, unless told what they stand for (vLLM's --reasoning-effort-map)
_EFFORT_LEVELS = {"none": 0, "off": 0, "minimal": 1, "low": 2, "medium": 3, "high": 4, "xhigh": 5, "max": 6}
# where such a refusal lists the efforts the model knows. vLLM's Python front end: "unsupported reasoning_effort
# value: 'medium', expected one of ('xhigh', 'high', 'low', 'off')"; its Rust one: "...; expected xhigh, high, low,
# or off", "Supported values are: low, medium, high.", "must be minimal, low, medium, high, xhigh, or max, got none"
_EFFORT_LIST = re.compile(r"\b(?:expected|supported values are|must be)\b(.*?)(?:,?\s*\bgot\b|$)", re.I | re.S)
_EFFORT_WORD = re.compile(r"\b(none|off|minimal|low|medium|high|xhigh|max)\b", re.I)


def api_base(url: str) -> str:
    """The URL requests go to: ``http://host:8000`` -> ``http://host:8000/v1``; a URL with a path is kept as is
    (``https://openrouter.ai/api/v1``)."""
    url = (url or "").strip()
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise ValueError("The service URL must start with http:// or https://, e.g. http://localhost:8000/v1")
    path = parts.path.rstrip("/")
    return urlunsplit((parts.scheme, parts.netloc, path or "/v1", "", ""))


def _image_format(b64: str) -> str:
    try:
        head = base64.b64decode(b64[:24] + "=" * (-len(b64[:24]) % 4))
    except (binascii.Error, ValueError):
        return "png"
    for magic, fmt in ((b"\x89PNG", "png"), (b"\xff\xd8\xff", "jpeg"), (b"GIF8", "gif"), (b"BM", "bmp")):
        if head.startswith(magic):
            return fmt
    return "webp" if head[8:12] == b"WEBP" else "png"


def openai_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """MyLLM's neutral messages -> OpenAI's: images as data: URL parts (already downloaded and checked by MyLLM,
    so the service needs no internet access), tool-call arguments as JSON strings, tool results by call id."""
    out = []
    for m in messages:
        msg: dict[str, Any] = {"role": m["role"], "content": m.get("content", "")}
        images = m.get("images") or []
        if images:
            parts: list[dict[str, Any]] = [
                {"type": "image_url", "image_url": {"url": f"data:image/{_image_format(b64)};base64,{b64}"}}
                for b64 in images]
            if m.get("content"):
                parts.append({"type": "text", "text": m["content"]})
            msg["content"] = parts
        if m.get("reasoning"):
            msg["reasoning_content"] = m["reasoning"]  # for chat templates that keep earlier thinking (Qwen 4)
        if m.get("tool_calls"):
            msg["tool_calls"] = [{"id": c["id"], "type": "function",
                                  "function": {"name": c["name"],
                                               "arguments": json.dumps(c["arguments"], ensure_ascii=False)}}
                                 for c in m["tool_calls"]]
            if not msg["content"]:
                msg["content"] = None
        if m["role"] == "tool":
            msg["tool_call_id"] = m.get("tool_call_id") or ""
            if m.get("name"):
                msg["name"] = m["name"]
        out.append(msg)
    return out


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """``override`` on top of ``base``, merging nested objects (e.g. chat_template_kwargs) instead of replacing."""
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def request_body(ref: str, messages: list[dict[str, Any]], params: dict[str, Any],
                 tools: list[dict[str, Any]] | None, *, kind: str, stream: bool,
                 extra_body: dict[str, Any] | None = None) -> dict[str, Any]:
    body: dict[str, Any] = {"model": ref, "messages": openai_messages(messages)}
    for key in ("temperature", "top_p", "seed", "presence_penalty", "frequency_penalty"):
        if params.get(key) is not None:
            body[key] = params[key]
    if params.get("max_tokens") is not None:
        body["max_completion_tokens" if kind == "openai" else "max_tokens"] = params["max_tokens"]
    stop = params.get("stop")
    if stop:
        body["stop"] = [stop] if isinstance(stop, str) else list(stop)
    template_kwargs = dict(params.get("chat_template_kwargs") or {})
    if kind in EXTRAS_KINDS:
        for key, target in (("top_k", "top_k"), ("min_p", "min_p"), ("repeat_penalty", "repetition_penalty")):
            if params.get(key) is not None:
                body[target] = params[key]
    effort = params.get("reasoning_effort")
    if effort:
        effort = "none" if str(effort).lower() in ("off", "none") else str(effort).lower()
        if kind == "llamacpp":  # llama-server hands it to the chat template
            template_kwargs.setdefault("reasoning_effort", effort)
        elif kind != "tgi":
            body["reasoning_effort"] = effort
        if kind in ("sglang", "llamacpp"):
            # chat templates with a plain on/off switch (Qwen 3.x, GLM, Gemma 4) ignore the effort: set the switch
            # too (only "none" turns thinking off). Not for vLLM: it does the same itself, after applying its
            # --reasoning-effort-map (which may map an effort to "none")
            template_kwargs.setdefault("enable_thinking", effort != "none")
    elif params.get("think") is not None and kind in EXTRAS_KINDS:
        # the switch Qwen 3.x / Qwen 4, GLM and Gemma 4 chat templates read (Qwen 4: False = reasoning_effort "off")
        template_kwargs.setdefault("enable_thinking", bool(params["think"]))
    if template_kwargs and kind in EXTRAS_KINDS:
        body["chat_template_kwargs"] = template_kwargs
    if tools:
        body["tools"] = tools
        if params.get("tool_choice") is not None:
            body["tool_choice"] = params["tool_choice"]
    if stream:
        body["stream"] = True
        body["stream_options"] = {"include_usage": True}
    return _merge(extra_body or {}, body)


def known_effort(asked: str, refusal: str) -> str | None:
    """The reasoning effort to ask for instead of ``asked``, when the service refused it because its model does not
    know it: the closest one the model knows, the higher of two as close (Qwen 4: medium -> high, minimal -> low,
    max -> xhigh). None when the refusal is about something else."""
    level = _EFFORT_LEVELS.get(str(asked).lower())
    if level is None or not re.search(r"reasoning[_ ]effort", refusal, re.I):
        return None
    match = _EFFORT_LIST.search(refusal)
    known = {word.lower() for word in _EFFORT_WORD.findall(match.group(1))} if match else set()
    if not known:
        return None
    best = min(known, key=lambda name: (abs(_EFFORT_LEVELS[name] - level), -_EFFORT_LEVELS[name]))
    if _EFFORT_LEVELS[best] == level:  # it knows this one: refused for another reason
        return None
    return "none" if _EFFORT_LEVELS[best] == 0 else best


def with_known_effort(body: dict[str, Any], refusal: str) -> dict[str, Any] | None:
    """``body`` again with an effort its model knows, if the service refused the one it asked for; else None."""
    kwargs = dict(body.get("chat_template_kwargs") or {})
    asked = body.get("reasoning_effort") or kwargs.get("reasoning_effort")
    effort = known_effort(asked, refusal) if isinstance(asked, str) else None
    if effort is None:
        return None
    retry = dict(body)
    if "reasoning_effort" in retry:
        retry["reasoning_effort"] = effort
    if "reasoning_effort" in kwargs:
        kwargs["reasoning_effort"] = effort
    if "enable_thinking" in kwargs:
        kwargs["enable_thinking"] = effort != "none"
    if kwargs:
        retry["chat_template_kwargs"] = kwargs
    return retry


def _finish(reason: str | None, called_tools: bool) -> str:
    if called_tools:
        return "tool_calls"
    return reason or "stop"


class OpenAIServiceBackend(Backend):
    supports_tools = True  # if the server was started with tool calling on (vLLM: --enable-auto-tool-choice)
    supports_images = True  # if the model has vision; the server answers with a clear error otherwise

    def __init__(self, name: str, base_url: str, *, kind: str = "auto", api_key: str = "",
                 options: dict[str, Any] | None = None, timeout: float = 600.0,
                 transport: httpx.AsyncBaseTransport | None = None):
        self.name = name
        self.base_url = api_base(base_url)
        self.configured_kind = kind if kind in KINDS else "auto"
        self.detected_kind: str | None = None
        self._effort_warned: set[tuple[str, str]] = set()  # (model, effort) already logged as unknown
        self.options = dict(options or {})
        # maps a model ref to the LoRA adapter to load when the service does not know it (after a restart)
        self.adapter_lookup: Callable[[str], str | None] | None = None
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        timeout = float(self.options.get("timeout") or timeout)
        self._client = httpx.AsyncClient(base_url=self.base_url + "/", headers=headers,
                                         timeout=httpx.Timeout(timeout, connect=10.0), transport=transport)

    @property
    def kind(self) -> str:
        if self.configured_kind != "auto":
            return self.configured_kind
        return self.detected_kind or "other"

    @property
    def label(self) -> str:
        return f"{self.name} ({_LABELS.get(self.kind, self.kind)})"

    async def close(self) -> None:
        await self._client.aclose()

    # -- helpers -----------------------------------------------------------
    def _error_text(self, response: httpx.Response) -> str:
        try:
            data = response.json()
            err = data.get("error") if isinstance(data, dict) else None
            text = (err.get("message") if isinstance(err, dict) else err) or data.get("detail") or data.get("message")
            text = text if isinstance(text, str) else json.dumps(text)
        except Exception:  # noqa: BLE001
            text = response.text[:300] or f"HTTP {response.status_code}"
        return f"{self.label}: {text}"

    def _status(self, code: int) -> int:
        # the service refusing MyLLM's key is a server-side problem, not the API caller's credentials
        return 502 if code in (401, 403) or code >= 500 else code

    def _fail(self, response: httpx.Response) -> BackendError:
        message = self._error_text(response)
        if response.status_code in (401, 403):
            message += " - check the API key set for this service in MyLLM"
        return BackendError(message, status=self._status(response.status_code))

    async def _request(self, method: str, path: str, **kwargs) -> httpx.Response:
        try:
            response = await self._client.request(method, path, **kwargs)
        except httpx.ConnectError as exc:
            raise BackendError(f"Cannot reach the inference service '{self.name}' at {self.base_url}: {exc}",
                               status=503) from exc
        except httpx.TimeoutException as exc:
            raise BackendError(f"The inference service '{self.name}' timed out", status=504) from exc
        if response.status_code >= 400:
            raise self._fail(response)
        return response

    async def _ensure_kind(self) -> None:
        if self.configured_kind == "auto" and self.detected_kind is None:
            try:
                await self.list_models()
            except BackendError:
                pass

    async def _recover(self, ref: str, body: dict[str, Any], exc: BackendError,
                       tried: set[str]) -> dict[str, Any] | None:
        """What to send after the service refused ``body``, at most once per cause: the request with a reasoning
        effort its model knows, or the same request once a LoRA adapter the service forgot is loaded again."""
        if exc.status == 400 and "effort" not in tried:
            retry = with_known_effort(body, str(exc))
            if retry is not None:
                tried.add("effort")
                asked = body.get("reasoning_effort") or (body.get("chat_template_kwargs") or {}).get("reasoning_effort")
                if (ref, asked) not in self._effort_warned:
                    self._effort_warned.add((ref, asked))
                    effort = retry.get("reasoning_effort") or retry["chat_template_kwargs"]["reasoning_effort"]
                    log.warning("%s: %s does not know the reasoning effort '%s', '%s' is used instead (on vLLM, "
                                "--reasoning-effort-map chooses)", self.label, ref, asked, effort)
                return retry
        if "adapter" not in tried and await self._reload_adapter(ref, exc):
            tried.add("adapter")
            return body
        return None

    async def _reload_adapter(self, ref: str, exc: BackendError) -> bool:
        """The service forgot a LoRA adapter MyLLM loaded (e.g. it restarted): load it again. True if it did."""
        if exc.status != 404 or self.adapter_lookup is None:
            return False
        path = self.adapter_lookup(ref)
        if not path:
            return False
        await self.load_lora(ref, path)
        return True

    # -- inference ---------------------------------------------------------
    def _body(self, ref, messages, params, tools, stream: bool) -> dict[str, Any]:
        return request_body(ref, messages, params, tools, kind=self.kind, stream=stream,
                            extra_body=self.options.get("extra_body"))

    async def chat(self, ref, messages, params, tools=None) -> ChatResult:
        await self._ensure_kind()
        body = self._body(ref, messages, params, tools, False)
        tried: set[str] = set()
        while True:
            try:
                response = await self._request("POST", "chat/completions", json=body)
                break
            except BackendError as exc:
                retry = await self._recover(ref, body, exc, tried)
                if retry is None:
                    raise
                body = retry
        data = response.json()
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        tool_calls = normalize_tool_calls(message.get("tool_calls"))
        usage = data.get("usage") or {}
        return ChatResult(
            content=message.get("content") or "",
            reasoning=message.get("reasoning_content") or message.get("reasoning") or "",
            tool_calls=tool_calls,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            finish_reason=_finish(choice.get("finish_reason"), bool(tool_calls)),
        )

    async def stream_chat(self, ref, messages, params, tools=None) -> AsyncIterator[StreamChunk]:
        await self._ensure_kind()
        body = self._body(ref, messages, params, tools, True)
        tried: set[str] = set()
        while True:
            started = False
            try:
                async for chunk in self._stream(body):
                    started = True
                    yield chunk
                return
            except BackendError as exc:
                retry = None if started else await self._recover(ref, body, exc, tried)
                if retry is None:
                    raise
                body = retry

    async def _stream(self, body: dict[str, Any]) -> AsyncIterator[StreamChunk]:
        calls: dict[int, dict[str, Any]] = {}  # tool calls arrive in pieces: index -> {id, name, arguments}
        usage: dict[str, Any] = {}
        finish: str | None = None
        pieces = 0
        try:
            async with self._client.stream("POST", "chat/completions", json=body) as response:
                if response.status_code >= 400:
                    await response.aread()
                    raise self._fail(response)
                async for line in response.aiter_lines():
                    line = line.strip()
                    if not line.startswith("data:"):
                        continue  # blank separators, ": keep-alive" comments, "event:" lines
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        data = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    if data.get("error"):
                        err = data["error"]
                        raise BackendError(f"{self.label}: {err.get('message') if isinstance(err, dict) else err}")
                    if data.get("usage"):
                        usage = data["usage"]
                    for choice in data.get("choices") or []:
                        delta = choice.get("delta") or {}
                        text = delta.get("content") or ""
                        reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
                        for call in delta.get("tool_calls") or []:
                            slot = calls.setdefault(int(call.get("index") or 0), {"id": None, "name": "",
                                                                                  "arguments": ""})
                            slot["id"] = slot["id"] or call.get("id")
                            fn = call.get("function") or {}
                            if fn.get("name") and not slot["name"]:
                                slot["name"] = fn["name"]
                            args = fn.get("arguments")
                            if args:
                                slot["arguments"] += args if isinstance(args, str) else json.dumps(args)
                        if text or reasoning:
                            pieces += 1
                            yield StreamChunk(delta=text, reasoning=reasoning)
                        if choice.get("finish_reason"):
                            finish = choice["finish_reason"]
        except httpx.ConnectError as exc:
            raise BackendError(f"Cannot reach the inference service '{self.name}' at {self.base_url}: {exc}",
                               status=503) from exc
        except httpx.TimeoutException as exc:
            raise BackendError(f"The inference service '{self.name}' timed out", status=504) from exc
        if calls:  # MyLLM hands tool calls on whole, once their arguments are complete
            yield StreamChunk(tool_calls=[{"id": slot["id"] or new_call_id(), "name": slot["name"],
                                           "arguments": parse_arguments(slot["arguments"])}
                                          for _, slot in sorted(calls.items())])
        yield StreamChunk(done=True, prompt_tokens=int(usage.get("prompt_tokens") or 0),
                          completion_tokens=int(usage.get("completion_tokens") or pieces),
                          finish_reason=_finish(finish, bool(calls)))

    async def embed(self, ref, inputs):
        response = await self._request("POST", "embeddings", json={"model": ref, "input": inputs})
        rows = sorted(response.json().get("data") or [], key=lambda row: row.get("index", 0))
        return [row.get("embedding") or [] for row in rows]

    # -- models, health ----------------------------------------------------
    async def list_models(self, timeout: float = 15.0) -> list[dict[str, Any]]:
        response = await self._request("GET", "models", timeout=timeout)
        models = [m for m in (response.json().get("data") or []) if isinstance(m, dict) and m.get("id")]
        if self.configured_kind == "auto" and self.detected_kind is None:
            owners = {str(m.get("owned_by") or "").lower() for m in models}
            self.detected_kind = next((kind for owner, kind in _OWNERS.items()
                                       if any(name.startswith(owner) for name in owners)), "other")
        return models

    async def health(self) -> BackendHealth:
        try:
            models = await self.list_models(timeout=5.0)
        except BackendError as exc:
            return BackendHealth(self.name, False, str(exc), {"kind": self.kind, "url": self.base_url})
        names = ", ".join(m["id"] for m in models[:4]) + (f" (+{len(models) - 4})" if len(models) > 4 else "")
        detail = f"{_LABELS.get(self.kind, self.kind)} at {self.base_url} - " + (names or "no models loaded")
        return BackendHealth(self.name, True, detail, {"kind": self.kind, "url": self.base_url,
                                                       "models": [m["id"] for m in models]})

    # -- LoRA adapters (vLLM started with --enable-lora and VLLM_ALLOW_RUNTIME_LORA_UPDATING=True; SGLang) ----
    @property
    def supports_lora(self) -> bool:
        return self.kind in _LORA_ENDPOINTS

    def _lora_path(self, action: str) -> str:
        where = _LORA_ENDPOINTS.get(self.kind)
        if where is None:
            raise BackendError(f"Loading LoRA adapters at runtime needs a vLLM or SGLang service; '{self.name}' is "
                               f"{_LABELS.get(self.kind, self.kind)}", status=400)
        if where == "api":
            return f"{action}_lora_adapter"
        parts = urlsplit(self.base_url)  # http://host:30000/v1 -> http://host:30000/load_lora_adapter
        root = parts.path.rsplit("/", 1)[0]
        return urlunsplit((parts.scheme, parts.netloc, f"{root}/{action}_lora_adapter", "", ""))

    async def load_lora(self, name: str, path: str) -> None:
        await self._ensure_kind()
        try:
            await self._request("POST", self._lora_path("load"), json={"lora_name": name, "lora_path": path},
                                timeout=600.0)
        except BackendError as exc:
            if "already" in str(exc).lower():  # vLLM: "The lora adapter '...' has already been loaded."
                return
            if exc.status in (404, 405):
                exc = BackendError(f"{exc} - start vLLM with --enable-lora and the environment variable "
                                   f"VLLM_ALLOW_RUNTIME_LORA_UPDATING=True", status=502)
            raise exc

    async def unload_lora(self, name: str) -> None:
        await self._ensure_kind()
        await self._request("POST", self._lora_path("unload"), json={"lora_name": name})
