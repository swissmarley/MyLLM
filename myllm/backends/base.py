"""Common interface every inference backend implements."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

# Generation parameters MyLLM understands (OpenAI names + a few common extras).
PARAM_KEYS = (
    "temperature",
    "top_p",
    "top_k",
    "max_tokens",
    "stop",
    "seed",
    "presence_penalty",
    "frequency_penalty",
    "repeat_penalty",
    "num_ctx",
    "min_p",
    "think",  # reasoning models (Qwen3.x, Gemma 4, ...): True / False; None = the model's default
    "reasoning_effort",  # finer control where the model has levels (Qwen 4: "off", "low", "high", "xhigh")
    "chat_template_kwargs",  # inference services (vLLM, SGLang, llama.cpp): extra variables for the chat template
)


class BackendError(RuntimeError):
    """Raised when a backend fails. ``status`` is used as the HTTP status code."""

    def __init__(self, message: str, status: int = 502):
        super().__init__(message)
        self.status = status


@dataclass
class ChatResult:
    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str = "stop"
    reasoning: str = ""  # the "thinking" of reasoning models, kept apart from the answer
    tool_calls: list[dict[str, Any]] = field(default_factory=list)  # [{id, name, arguments: dict}]


@dataclass
class StreamChunk:
    delta: str = ""
    reasoning: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    done: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str | None = None


@dataclass
class BackendHealth:
    name: str
    ok: bool
    detail: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


def message_text(content: Any) -> str:
    """OpenAI allows ``content`` to be a list of parts; we keep the text parts."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") in ("text", "input_text"):
                parts.append(str(part.get("text", "")))
            elif isinstance(part, str):
                parts.append(part)
        return "".join(parts)
    return str(content)


def message_images(message: dict[str, Any]) -> list[str]:
    """Image URLs of a message: OpenAI image_url / input_image parts, or Ollama-style ``images`` (base64)."""
    urls: list[str] = []
    content = message.get("content")
    if isinstance(content, list):
        for part in content:
            if isinstance(part, dict) and part.get("type") in ("image_url", "input_image"):
                value = part.get("image_url")
                url = value.get("url") if isinstance(value, dict) else value
                if url:
                    urls.append(str(url))
    for raw in message.get("images") or []:
        if isinstance(raw, str) and raw:
            urls.append(raw if raw.startswith(("data:", "http://", "https://")) else "data:image;base64," + raw)
    return urls


def new_call_id() -> str:
    return "call_" + uuid.uuid4().hex[:24]


def parse_arguments(raw: Any) -> dict[str, Any]:
    """Tool-call arguments: OpenAI sends a JSON string, Ollama an object."""
    if isinstance(raw, dict):
        return raw
    if raw in (None, ""):
        return {}
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        return {"input": str(raw)}
    return value if isinstance(value, dict) else {"input": value}


def normalize_tool_calls(calls: Any) -> list[dict[str, Any]]:
    """[{id, name, arguments: dict}] from OpenAI- or Ollama-style tool calls."""
    out = []
    for call in calls or []:
        if not isinstance(call, dict):
            continue
        fn = call.get("function") or {}
        out.append({"id": call.get("id") or new_call_id(), "name": str(fn.get("name") or ""),
                    "arguments": parse_arguments(fn.get("arguments"))})
    return out


def normalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Backend-neutral messages: {role, content} plus, when present, tool_calls / tool_call_id / name / reasoning."""
    out = []
    for m in messages:
        role = m.get("role", "user")
        if role == "developer":  # newer OpenAI clients send this instead of "system"
            role = "system"
        msg: dict[str, Any] = {"role": role, "content": message_text(m.get("content"))}
        images = message_images(m)
        if images:
            msg["image_urls"] = images  # turned into base64 by services.images before reaching a backend
        reasoning = m.get("reasoning_content") or m.get("reasoning")
        if role == "assistant" and isinstance(reasoning, str) and reasoning:
            msg["reasoning"] = reasoning  # earlier thinking, which some chat templates keep (Qwen 4)
        if m.get("tool_calls"):
            msg["tool_calls"] = normalize_tool_calls(m["tool_calls"])
        if role == "tool":
            for key in ("tool_call_id", "name"):
                if m.get(key):
                    msg[key] = str(m[key])
        out.append(msg)
    return out


class Backend:
    name: str = "base"
    supports_tools = False
    supports_images = False

    async def chat(self, ref: str, messages: list[dict[str, Any]], params: dict[str, Any],
                   tools: list[dict[str, Any]] | None = None) -> ChatResult:
        raise NotImplementedError

    def stream_chat(
        self, ref: str, messages: list[dict[str, Any]], params: dict[str, Any],
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[StreamChunk]:
        raise NotImplementedError

    async def embed(self, ref: str, inputs: list[str]) -> list[list[float]]:
        raise BackendError(f"Backend '{self.name}' does not support embeddings", status=400)

    async def list_models(self) -> list[dict[str, Any]]:
        return []

    async def health(self) -> BackendHealth:
        return BackendHealth(self.name, True)

    async def close(self) -> None:
        return None
