"""Hugging Face transformers backend: serves fine-tuned checkpoints directly from disk.

Optional - needs ``pip install myllm[train]``. Models are loaded lazily and kept in a small LRU cache.
"""

from __future__ import annotations

import asyncio
import importlib.util
import os
import threading
from collections import OrderedDict
from typing import Any, AsyncIterator

from .base import Backend, BackendError, BackendHealth, ChatResult, StreamChunk

_SENTINEL = object()


def _dtype_kwarg(dtype) -> dict:
    import re

    import transformers

    major, minor = (int(x) for x in re.findall(r"\d+", transformers.__version__)[:2])
    return {"dtype": dtype} if (major, minor) >= (4, 56) else {"torch_dtype": dtype}


def hf_available() -> bool:
    return all(importlib.util.find_spec(m) is not None for m in ("torch", "transformers"))


class HFBackend(Backend):
    name = "hf"

    def __init__(self, max_loaded: int = 1):
        self.max_loaded = max(1, max_loaded)
        self._cache: OrderedDict[str, tuple[Any, Any]] = OrderedDict()
        self._lock = threading.Lock()
        self._gen_lock = threading.Lock()

    # -- loading -----------------------------------------------------------
    def _load(self, ref: str):
        with self._lock:
            if ref in self._cache:
                self._cache.move_to_end(ref)
                return self._cache[ref]
            if not hf_available():
                raise BackendError("The 'hf' backend needs torch + transformers (pip install 'myllm[train]')", 501)
            # plain PyTorch layers, as in training: no compiled kernels fetched from the Hub (USE_HUB_KERNELS=1 allows them)
            os.environ.setdefault("USE_HUB_KERNELS", "0")
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            while len(self._cache) >= self.max_loaded:
                _, (old_model, _) = self._cache.popitem(last=False)
                del old_model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            try:
                tokenizer = AutoTokenizer.from_pretrained(ref)
                kwargs: dict[str, Any] = {}
                if torch.cuda.is_available():
                    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                    kwargs.update(_dtype_kwarg(dtype))
                    kwargs["device_map"] = "auto"
                else:
                    # keep the checkpoint's precision (bf16 for most models): fp32 would double the RAM needed
                    kwargs.update(_dtype_kwarg("auto"))
                model = AutoModelForCausalLM.from_pretrained(ref, **kwargs)
            except Exception as exc:  # noqa: BLE001
                raise BackendError(f"Failed to load '{ref}': {exc}", status=404) from exc
            model.eval()
            self._cache[ref] = (model, tokenizer)
            return model, tokenizer

    # -- generation --------------------------------------------------------
    @staticmethod
    def _prompt(tokenizer, messages, think=None):
        if getattr(tokenizer, "chat_template", None):
            extra = {} if think is None else {"enable_thinking": bool(think)}  # Qwen3-style templates
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **extra)
        text = "".join(f"{m['role']}: {m['content']}\n" for m in messages)
        return text + "assistant:"

    @staticmethod
    def _gen_kwargs(tokenizer, params: dict[str, Any]) -> dict[str, Any]:
        temperature = params.get("temperature")
        temperature = 0.7 if temperature is None else float(temperature)
        kwargs: dict[str, Any] = {
            "max_new_tokens": int(params.get("max_tokens") or 512),
            "pad_token_id": tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
        }
        if temperature > 0:
            kwargs.update(do_sample=True, temperature=temperature)
            if params.get("top_p") is not None:
                kwargs["top_p"] = float(params["top_p"])
            if params.get("top_k") is not None:
                kwargs["top_k"] = int(params["top_k"])
        else:
            kwargs["do_sample"] = False
        if params.get("repeat_penalty") is not None:
            kwargs["repetition_penalty"] = float(params["repeat_penalty"])
        stop = params.get("stop")
        if stop:
            kwargs["stop_strings"] = [stop] if isinstance(stop, str) else list(stop)
            kwargs["tokenizer"] = tokenizer
        return kwargs

    def _encode(self, model, tokenizer, messages, think=None):
        prompt = self._prompt(tokenizer, messages, think)
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        return {k: v.to(model.device) for k, v in inputs.items()}

    def _generate(self, ref, messages, params) -> ChatResult:
        import torch

        model, tokenizer = self._load(ref)
        if params.get("seed") is not None:
            torch.manual_seed(int(params["seed"]))
        inputs = self._encode(model, tokenizer, messages, params.get("think"))
        with self._gen_lock, torch.no_grad():
            output = model.generate(**inputs, **self._gen_kwargs(tokenizer, params))
        new_tokens = output[0][inputs["input_ids"].shape[1]:]
        text = tokenizer.decode(new_tokens, skip_special_tokens=True)
        max_new = int(params.get("max_tokens") or 512)
        return ChatResult(
            content=text,
            prompt_tokens=int(inputs["input_ids"].shape[1]),
            completion_tokens=int(new_tokens.shape[0]),
            finish_reason="length" if new_tokens.shape[0] >= max_new else "stop",
        )

    async def chat(self, ref, messages, params, tools=None) -> ChatResult:
        return await asyncio.to_thread(self._generate, ref, messages, params)

    async def stream_chat(self, ref, messages, params, tools=None) -> AsyncIterator[StreamChunk]:
        model, tokenizer = await asyncio.to_thread(self._load, ref)
        from transformers import TextIteratorStreamer

        inputs = self._encode(model, tokenizer, messages, params.get("think"))
        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
        kwargs = {**inputs, **self._gen_kwargs(tokenizer, params), "streamer": streamer}
        errors: list[BaseException] = []

        def run():
            import torch

            try:
                with self._gen_lock, torch.no_grad():
                    model.generate(**kwargs)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)
                streamer.end()

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        pieces = 0
        iterator = iter(streamer)
        while True:
            piece = await asyncio.to_thread(next, iterator, _SENTINEL)
            if piece is _SENTINEL:
                break
            if piece:
                pieces += 1
                yield StreamChunk(delta=piece)
        thread.join(timeout=1)
        if errors:
            raise BackendError(f"Generation failed: {errors[0]}")
        yield StreamChunk(done=True, prompt_tokens=int(inputs["input_ids"].shape[1]),
                          completion_tokens=pieces, finish_reason="stop")

    async def list_models(self):
        return [{"name": ref, "loaded": True} for ref in self._cache]

    async def health(self) -> BackendHealth:
        if not hf_available():
            return BackendHealth(self.name, False, "torch/transformers not installed (pip install 'myllm[train]')")
        return BackendHealth(self.name, True, f"{len(self._cache)} model(s) loaded")
