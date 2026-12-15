"""OpenAI-compatible endpoints, so any OpenAI SDK / tool can use your models.

    from openai import OpenAI
    client = OpenAI(base_url="http://your-server:8000/v1", api_key="sk-myllm-...")
    client.chat.completions.create(model="assistant", messages=[{"role": "user", "content": "Hi"}])
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from ..backends.base import BackendError
from ..security import Caller, require_api_key
from ..services import inference, registry

router = APIRouter(prefix="/v1", tags=["OpenAI compatible"])


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")
    role: str
    content: Any = None


class StreamOptions(BaseModel):
    include_usage: bool = False


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    model: str
    messages: list[ChatMessage] = Field(min_length=1)
    stream: bool = False
    stream_options: StreamOptions | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    stop: str | list[str] | None = None
    seed: int | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    repeat_penalty: float | None = None
    repetition_penalty: float | None = None  # vLLM / SGLang name for repeat_penalty
    min_p: float | None = None
    num_ctx: int | None = None
    # Function calling, as in OpenAI's API (served through Ollama or an inference service)
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    # Reasoning models: OpenAI's reasoning_effort ("none"/"minimal" turn thinking off) or MyLLM's plain `think`.
    reasoning_effort: str | None = None
    think: bool | None = None
    # Inference services (vLLM, SGLang, llama.cpp): extra chat template variables, e.g. {"reasoning_effort": "low"}
    chat_template_kwargs: dict[str, Any] | None = None

    def thinking(self) -> bool | None:
        if self.think is not None:
            return self.think
        if self.reasoning_effort:
            return self.reasoning_effort.lower() not in ("none", "minimal", "off")
        return None

    def params(self) -> dict[str, Any]:
        return {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "max_tokens": self.max_completion_tokens or self.max_tokens,
            "stop": self.stop,
            "seed": self.seed,
            "presence_penalty": self.presence_penalty,
            "frequency_penalty": self.frequency_penalty,
            "repeat_penalty": self.repeat_penalty if self.repeat_penalty is not None else self.repetition_penalty,
            "min_p": self.min_p,
            "num_ctx": self.num_ctx,
            "think": self.thinking(),
            "reasoning_effort": self.reasoning_effort,
            "chat_template_kwargs": self.chat_template_kwargs,
        }


class CompletionRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    model: str
    prompt: str | list[str]
    stream: bool = False
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    stop: str | list[str] | None = None
    seed: int | None = None


class EmbeddingRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    model: str
    input: str | list[str]


def openai_error(message: str, status: int, err_type: str = "invalid_request_error") -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"message": message, "type": err_type,
                                                               "code": status}})


def _usage(prompt: int, completion: int) -> dict[str, int]:
    return {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion}


def _tool_call(call: dict[str, Any], index: int | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"id": call["id"], "type": "function",
                           "function": {"name": call["name"],
                                        "arguments": json.dumps(call["arguments"], ensure_ascii=False)}}
    if index is not None:
        out["index"] = index
    return out


def _message(content: str, reasoning: str = "", tool_calls: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning:
        message["reasoning_content"] = reasoning  # the field Open WebUI, LibreChat & co. display as "thinking"
    if tool_calls:
        message["tool_calls"] = [_tool_call(c) for c in tool_calls]
        if not content:
            message["content"] = None  # what OpenAI returns when the model only calls tools
    return message


def _sse(data: dict[str, Any] | str) -> str:
    return f"data: {data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)}\n\n"


@router.get("/models")
async def list_models(request: Request, caller: Caller = Depends(require_api_key)):
    platform = request.app.state.platform
    created = int(time.time())
    data = []
    for model in registry.list_models(platform.db):
        if model["version_count"]:
            data.append({"id": model["name"], "object": "model", "created": created, "owned_by": "myllm",
                         "description": model["description"]})
    try:
        for m in await platform.ollama.list_models():
            data.append({"id": f"ollama:{m['name']}", "object": "model", "created": created, "owned_by": "ollama"})
    except BackendError:
        pass
    services = platform.services
    listed = await asyncio.gather(*(backend.list_models() for backend in services.values()), return_exceptions=True)
    for name, models in zip(services, listed):
        if isinstance(models, BaseException):
            continue  # a service that is down only hides its models
        for m in models:
            data.append({"id": f"{name}:{m['id']}", "object": "model", "created": created, "owned_by": name})
    return {"object": "list", "data": data}


@router.post("/chat/completions")
async def chat_completions(body: ChatRequest, request: Request, caller: Caller = Depends(require_api_key)):
    platform = request.app.state.platform
    capture = request.headers.get("x-myllm-capture") == "1" and caller.is_admin
    source = request.headers.get("x-myllm-source", "api")[:32]
    messages = [m.model_dump() for m in body.messages]
    try:
        prepared = inference.prepare(platform, body.model, messages, body.params(), capture=capture, source=source,
                                     tools=body.tools, tool_choice=body.tool_choice)
        await inference.load_images(platform, prepared)
    except BackendError as exc:
        return openai_error(str(exc), exc.status)
    completion_id = "chatcmpl-" + uuid.uuid4().hex[:24]
    created = int(time.time())
    headers = {"X-MyLLM-Model-Version": prepared.resolved.label}
    if prepared.interaction_id:
        headers["X-MyLLM-Interaction-Id"] = str(prepared.interaction_id)

    if not body.stream:
        try:
            result = await inference.complete(platform, prepared, caller.key_id)
        except BackendError as exc:
            return openai_error(str(exc), exc.status, "backend_error")
        return JSONResponse(headers=headers, content={
            "id": completion_id,
            "object": "chat.completion",
            "created": created,
            "model": body.model,
            "system_fingerprint": prepared.resolved.label,
            "choices": [{"index": 0, "message": _message(result.content, result.reasoning, result.tool_calls),
                         "finish_reason": result.finish_reason}],
            "usage": _usage(result.prompt_tokens, result.completion_tokens),
        })

    include_usage = bool(body.stream_options and body.stream_options.include_usage)

    async def events():
        base = {"id": completion_id, "object": "chat.completion.chunk", "created": created, "model": body.model,
                "system_fingerprint": prepared.resolved.label}
        yield _sse({**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""},
                                         "finish_reason": None}]})
        n_calls = 0
        try:
            async for chunk in inference.stream(platform, prepared, caller.key_id):
                if chunk.tool_calls:  # each call is sent whole, in one delta (clients concatenate per index)
                    deltas = [_tool_call(c, n_calls + i) for i, c in enumerate(chunk.tool_calls)]
                    n_calls += len(deltas)
                    yield _sse({**base, "choices": [{"index": 0, "delta": {"tool_calls": deltas},
                                                     "finish_reason": None}]})
                if chunk.reasoning:
                    yield _sse({**base, "choices": [{"index": 0, "delta": {"reasoning_content": chunk.reasoning},
                                                     "finish_reason": None}]})
                if chunk.delta:
                    yield _sse({**base, "choices": [{"index": 0, "delta": {"content": chunk.delta},
                                                     "finish_reason": None}]})
                if chunk.done:
                    yield _sse({**base, "choices": [{"index": 0, "delta": {},
                                                     "finish_reason": chunk.finish_reason or "stop"}]})
                    if include_usage:
                        yield _sse({**base, "choices": [],
                                    "usage": _usage(chunk.prompt_tokens, chunk.completion_tokens)})
        except BackendError as exc:
            yield _sse({"error": {"message": str(exc), "type": "backend_error", "code": exc.status}})
        yield _sse("[DONE]")

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={**headers, "Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.post("/completions")
async def completions(body: CompletionRequest, request: Request, caller: Caller = Depends(require_api_key)):
    """Legacy text completions, implemented on top of chat (the prompt becomes a user message)."""
    platform = request.app.state.platform
    prompts = [body.prompt] if isinstance(body.prompt, str) else body.prompt
    params = {"temperature": body.temperature, "top_p": body.top_p, "max_tokens": body.max_tokens,
              "stop": body.stop, "seed": body.seed}
    choices, prompt_tokens, completion_tokens = [], 0, 0
    try:
        for index, prompt in enumerate(prompts):
            prepared = inference.prepare(platform, body.model, [{"role": "user", "content": prompt}], params)
            result = await inference.complete(platform, prepared, caller.key_id)
            choices.append({"index": index, "text": result.content, "finish_reason": result.finish_reason,
                            "logprobs": None})
            prompt_tokens += result.prompt_tokens
            completion_tokens += result.completion_tokens
    except BackendError as exc:
        return openai_error(str(exc), exc.status)
    return {"id": "cmpl-" + uuid.uuid4().hex[:24], "object": "text_completion", "created": int(time.time()),
            "model": body.model, "choices": choices, "usage": _usage(prompt_tokens, completion_tokens)}


@router.post("/embeddings")
async def embeddings(body: EmbeddingRequest, request: Request, caller: Caller = Depends(require_api_key)):
    platform = request.app.state.platform
    inputs = [body.input] if isinstance(body.input, str) else body.input
    try:
        resolved = registry.resolve(platform.db, body.model)
        vectors = await platform.backend(resolved.backend).embed(resolved.ref, inputs)
    except BackendError as exc:
        return openai_error(str(exc), exc.status)
    tokens = sum(len(t.split()) for t in inputs)
    return {"object": "list", "model": body.model,
            "data": [{"object": "embedding", "index": i, "embedding": v} for i, v in enumerate(vectors)],
            "usage": {"prompt_tokens": tokens, "total_tokens": tokens}}
