"""A dependency-free backend that echoes the conversation. Handy for demos and tests."""

from __future__ import annotations

import asyncio
from typing import Any, AsyncIterator

from .base import Backend, BackendHealth, ChatResult, StreamChunk


def _count(text: str) -> int:
    return len(text.split())


class EchoBackend(Backend):
    name = "echo"
    supports_images = True  # it only counts them: handy to test image plumbing without a vision model

    def _reply(self, ref: str, messages: list[dict[str, str]], params: dict[str, Any]) -> str:
        last = next((m for m in reversed(messages) if m["role"] == "user"), {"content": ""})
        last_user = last["content"]
        if last.get("images"):
            n = len(last["images"])
            last_user += f" (+{n} image{'s' if n > 1 else ''})"
        system = next((m["content"] for m in messages if m["role"] == "system"), "")
        reply = f"[{ref}] {last_user}"
        if system:
            reply = f"[{ref} | system: {system[:60]}] {last_user}"
        max_tokens = params.get("max_tokens")
        if max_tokens:
            reply = " ".join(reply.split()[: int(max_tokens)])
        return reply

    async def chat(self, ref, messages, params, tools=None) -> ChatResult:
        reply = self._reply(ref, messages, params)
        prompt = sum(_count(m["content"]) for m in messages)
        return ChatResult(reply, prompt_tokens=prompt, completion_tokens=_count(reply))

    async def stream_chat(self, ref, messages, params, tools=None) -> AsyncIterator[StreamChunk]:
        reply = self._reply(ref, messages, params)
        words = reply.split(" ")
        for i, word in enumerate(words):
            await asyncio.sleep(0)
            yield StreamChunk(delta=word if i == 0 else " " + word)
        prompt = sum(_count(m["content"]) for m in messages)
        yield StreamChunk(done=True, prompt_tokens=prompt, completion_tokens=_count(reply), finish_reason="stop")

    async def embed(self, ref, inputs):
        # Deterministic toy embedding (bag of characters) - only for testing pipelines.
        vectors = []
        for text in inputs:
            vec = [0.0] * 16
            for ch in text:
                vec[ord(ch) % 16] += 1.0
            norm = sum(v * v for v in vec) ** 0.5 or 1.0
            vectors.append([v / norm for v in vec])
        return vectors

    async def list_models(self):
        return [{"name": "echo", "details": {"note": "development backend, repeats your message"}}]

    async def health(self) -> BackendHealth:
        return BackendHealth(self.name, True, "always available (dev/test backend)")
