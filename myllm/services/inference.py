"""Run chat requests against a resolved model, with usage logging and optional capture."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, AsyncIterator

from ..backends.base import ChatResult, StreamChunk, normalize_messages
from ..db import now
from ..platform import Platform
from .registry import Resolved, apply_system_prompt, resolve


@dataclass
class Prepared:
    resolved: Resolved
    messages: list[dict[str, str]]
    params: dict[str, Any]
    interaction_id: int | None


def prepare(
    platform: Platform,
    spec: str,
    messages: list[dict[str, Any]],
    request_params: dict[str, Any] | None = None,
    *,
    capture: bool = False,
    source: str = "api",
) -> Prepared:
    resolved = resolve(platform.db, spec)
    platform.backend(resolved.backend)  # fail early if the backend is disabled
    user_messages = normalize_messages(messages)
    full_messages = apply_system_prompt(user_messages, resolved.system_prompt)
    params = {**resolved.params, **{k: v for k, v in (request_params or {}).items() if v is not None}}
    interaction_id = None
    if capture or (resolved.model and resolved.model.get("capture")):
        interaction_id = platform.db.insert(
            "interactions",
            {
                "model": resolved.model["name"] if resolved.model else spec,
                "version_id": resolved.version["id"] if resolved.version else None,
                "messages": user_messages,
                "response": "",
                "source": source,
                "created_at": now(),
            },
        )
    return Prepared(resolved, full_messages, params, interaction_id)


def _record(platform: Platform, prepared: Prepared, key_id: int | None, prompt: int, completion: int,
            started: float, ok: bool, response: str | None = None) -> None:
    platform.db.insert(
        "usage",
        {
            "key_id": key_id,
            "model": prepared.resolved.label,
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "latency_ms": int((time.perf_counter() - started) * 1000),
            "ok": ok,
            "created_at": now(),
        },
    )
    if prepared.interaction_id and response is not None:
        platform.db.update("interactions", prepared.interaction_id, {"response": response})


async def complete(platform: Platform, prepared: Prepared, key_id: int | None = None) -> ChatResult:
    started = time.perf_counter()
    backend = platform.backend(prepared.resolved.backend)
    try:
        result = await backend.chat(prepared.resolved.ref, prepared.messages, prepared.params)
    except Exception:
        _record(platform, prepared, key_id, 0, 0, started, ok=False)
        raise
    _record(platform, prepared, key_id, result.prompt_tokens, result.completion_tokens, started, True, result.content)
    return result


async def stream(platform: Platform, prepared: Prepared, key_id: int | None = None) -> AsyncIterator[StreamChunk]:
    started = time.perf_counter()
    backend = platform.backend(prepared.resolved.backend)
    parts: list[str] = []
    final: StreamChunk | None = None
    failed = False
    try:
        async for chunk in backend.stream_chat(prepared.resolved.ref, prepared.messages, prepared.params):
            if chunk.done:
                final = chunk
            if chunk.delta:
                parts.append(chunk.delta)
            yield chunk
    except Exception:
        failed = True
        raise
    finally:
        # Also runs when the client disconnects mid-answer (the stream is cancelled): the tokens generated so far
        # still count as usage and the partial answer is kept for review.
        _record(
            platform,
            prepared,
            key_id,
            final.prompt_tokens if final else 0,
            final.completion_tokens if final else len(parts),
            started,
            not failed,
            "".join(parts) or None,
        )


async def chat_once(platform: Platform, spec: str, messages: list[dict[str, Any]],
                    params: dict[str, Any] | None = None) -> ChatResult:
    """Convenience for internal callers (evaluations, judges)."""
    prepared = prepare(platform, spec, messages, params, capture=False, source="eval")
    return await complete(platform, prepared)
