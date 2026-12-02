"""Common interface every inference backend implements."""

from __future__ import annotations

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
    "think",  # reasoning models (Qwen3.x, Gemma 4, ...): True / False; None = the model's default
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


@dataclass
class StreamChunk:
    delta: str = ""
    reasoning: str = ""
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


def normalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    out = []
    for m in messages:
        role = m.get("role", "user")
        if role == "developer":  # newer OpenAI clients send this instead of "system"
            role = "system"
        out.append({"role": role, "content": message_text(m.get("content"))})
    return out


class Backend:
    name: str = "base"

    async def chat(self, ref: str, messages: list[dict[str, str]], params: dict[str, Any]) -> ChatResult:
        raise NotImplementedError

    def stream_chat(
        self, ref: str, messages: list[dict[str, str]], params: dict[str, Any]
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
