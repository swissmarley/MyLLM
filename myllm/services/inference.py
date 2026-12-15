"""Run chat requests against a resolved model, with usage logging and optional capture."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any, AsyncIterator

from ..backends.base import ChatResult, StreamChunk, normalize_messages
from ..db import now
from ..platform import Platform
from . import images as image_inputs
from .registry import Invalid, Resolved, apply_system_prompt, resolve


@dataclass
class Prepared:
    resolved: Resolved
    messages: list[dict[str, Any]]
    params: dict[str, Any]
    interaction_id: int | None
    tools: list[dict[str, Any]] | None = None


def validate_tools(tools: list[Any] | None) -> list[dict[str, Any]] | None:
    if not tools:
        return None
    out = []
    for tool in tools:
        fn = tool.get("function") if isinstance(tool, dict) else None
        if tool.get("type", "function") != "function" or not isinstance(fn, dict) or not fn.get("name"):
            raise Invalid('Each tool must look like {"type": "function", "function": {"name": "...", '
                          '"description": "...", "parameters": {...JSON schema...}}}')
        out.append({"type": "function", "function": fn})
    return out


def apply_tool_choice(tools: list[dict[str, Any]] | None, choice: Any) -> list[dict[str, Any]] | None:
    """OpenAI's tool_choice on top of Ollama, which has no such switch: "none" hides the tools, a named
    function leaves only that one. "auto" and "required" let the model decide (Ollama cannot force a call;
    inference services get "required" and named choices as they are, see prepare)."""
    if not tools or choice == "none":
        return None
    if isinstance(choice, dict):
        name = (choice.get("function") or {}).get("name")
        chosen = [t for t in tools if t["function"]["name"] == name]
        if not chosen:
            raise Invalid(f"tool_choice names a tool that is not in 'tools': {name!r}")
        return chosen
    return tools


def capture_view(message: dict[str, Any]) -> dict[str, Any]:
    """What a captured interaction keeps of a message: images are replaced by a marker, never stored."""
    view = {k: v for k, v in message.items() if k not in ("image_urls", "images")}
    n = len(message.get("image_urls") or message.get("images") or [])
    if n:
        view["content"] = (view.get("content") or "") + " [image]" * n
    return view


async def load_images(platform: Platform, prepared: Prepared) -> None:
    """Fetch/decode the request's images (before any response is sent, so problems are plain 400 errors)."""
    if not any(m.get("image_urls") for m in prepared.messages):
        return
    if not platform.backend(prepared.resolved.backend).supports_images:
        raise Invalid(f"Images need a vision model served by Ollama or an inference service; "
                      f"'{prepared.resolved.spec}' runs on the '{prepared.resolved.backend}' backend.")
    settings = platform.settings
    await image_inputs.load_images(prepared.messages, settings.max_image_mb * 1024**2, settings.image_urls)


def response_text(content: str, tool_calls: list[dict[str, Any]]) -> str:
    """What a captured interaction stores as the answer: the text plus any tool calls, readable."""
    calls = [f"[tool call] {c['name']}({json.dumps(c['arguments'], ensure_ascii=False)})" for c in tool_calls]
    return "\n".join([content, *calls] if content else calls)


def prepare(
    platform: Platform,
    spec: str,
    messages: list[dict[str, Any]],
    request_params: dict[str, Any] | None = None,
    *,
    capture: bool = False,
    source: str = "api",
    tools: list[Any] | None = None,
    tool_choice: Any = None,
) -> Prepared:
    resolved = resolve(platform.db, spec)
    backend = platform.backend(resolved.backend)  # fail early if the backend is disabled
    tools = apply_tool_choice(validate_tools(tools), tool_choice)
    if tools and not backend.supports_tools:
        raise Invalid(f"Tool calling needs a model served by Ollama or an inference service; '{spec}' runs on the "
                      f"'{resolved.backend}' backend.")
    user_messages = normalize_messages(messages)
    full_messages = apply_system_prompt(user_messages, resolved.system_prompt)
    params = {**resolved.params, **{k: v for k, v in (request_params or {}).items() if v is not None}}
    if tools and (tool_choice == "required" or isinstance(tool_choice, dict)):
        params["tool_choice"] = tool_choice  # inference services can force a call (Ollama cannot: apply_tool_choice)
    interaction_id = None
    if capture or (resolved.model and resolved.model.get("capture")):
        interaction_id = platform.db.insert(
            "interactions",
            {
                "model": resolved.model["name"] if resolved.model else spec,
                "version_id": resolved.version["id"] if resolved.version else None,
                "messages": [capture_view(m) for m in user_messages],
                "response": "",
                "source": source,
                "created_at": now(),
            },
        )
    return Prepared(resolved, full_messages, params, interaction_id, tools)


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
        result = await backend.chat(prepared.resolved.ref, prepared.messages, prepared.params, tools=prepared.tools)
    except Exception:
        _record(platform, prepared, key_id, 0, 0, started, ok=False)
        raise
    _record(platform, prepared, key_id, result.prompt_tokens, result.completion_tokens, started, True,
            response_text(result.content, result.tool_calls))
    return result


async def stream(platform: Platform, prepared: Prepared, key_id: int | None = None) -> AsyncIterator[StreamChunk]:
    started = time.perf_counter()
    backend = platform.backend(prepared.resolved.backend)
    parts: list[str] = []
    calls: list[dict[str, Any]] = []
    final: StreamChunk | None = None
    failed = False
    try:
        async for chunk in backend.stream_chat(prepared.resolved.ref, prepared.messages, prepared.params,
                                               tools=prepared.tools):
            if chunk.done:
                final = chunk
            if chunk.delta:
                parts.append(chunk.delta)
            calls.extend(chunk.tool_calls)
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
            response_text("".join(parts), calls) or None,
        )


async def chat_once(platform: Platform, spec: str, messages: list[dict[str, Any]],
                    params: dict[str, Any] | None = None) -> ChatResult:
    """Convenience for internal callers (evaluations, judges)."""
    prepared = prepare(platform, spec, messages, params, capture=False, source="eval")
    return await complete(platform, prepared)
