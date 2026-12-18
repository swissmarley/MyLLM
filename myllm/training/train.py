#!/usr/bin/env python3
"""MyLLM fine-tuning script (LoRA / QLoRA / full fine-tune of any Hugging Face causal LM).

This file is intentionally standalone - it imports nothing from the ``myllm`` package - so the very same
script runs inside the platform *and* on any remote GPU (Colab, Kaggle, a rented cloud GPU, ...).

    pip install torch transformers peft accelerate safetensors   # + bitsandbytes for QLoRA
    python train.py --config config.json [--archive]

config.json keys (only the first three are required):
    base_model    Hugging Face id (e.g. "Qwen/Qwen2.5-0.5B-Instruct") or a local directory
    dataset_path  JSONL file, one {"messages": [...]} object per line
    output_dir    where adapter/ merged/ metrics.json are written
    method        "lora" (default) | "qlora" | "full"
    epochs, learning_rate, batch_size, grad_accum, max_seq_len, lora_r, lora_alpha, lora_dropout,
    lora_target_modules, warmup_ratio, weight_decay, val_split, seed, max_steps, gradient_checkpointing,
    train_on_prompt, merge, precision ("auto" | "bf16" | "fp16" | "fp32"), logging_steps, max_grad_norm,
    chunked_loss ("auto" | true | false: the loss over large vocabularies in chunks, to save GPU memory),
    sample_prompts: list of prompts answered by the trained model right after training (shown in the log)
    gguf ("q8_0" | "f16" | "bf16" | null): also export the merged model as GGUF for Ollama / llama.cpp
    (downloads llama.cpp's converter with git on first use; llama_cpp_dir / llama_cpp_ref to customise)

    python train.py --gguf-only path/to/merged --outtype q8_0      # just convert an existing model folder

Progress is printed as lines starting with "@@MYLLM " followed by JSON, and also appended to
<output_dir>/progress.jsonl. With --archive every output (merged model, adapter, metrics, logs, config)
is packed into <output_dir>/../myllm-artifacts.tar.gz so you can download it before a rented GPU is shut down.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shutil
import sys
import tarfile
import time
import traceback
from pathlib import Path

EVENT_PREFIX = "@@MYLLM "
DEFAULTS = {
    "method": "lora",
    "epochs": 3,
    "learning_rate": 2e-4,
    "batch_size": 4,
    "grad_accum": 4,
    "max_seq_len": 1024,
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "lora_target_modules": "all-linear",
    "warmup_ratio": 0.03,
    "weight_decay": 0.0,
    "val_split": 0.05,
    "seed": 42,
    "max_steps": None,
    "gradient_checkpointing": True,
    "train_on_prompt": False,
    "merge": True,
    "precision": "auto",
    "logging_steps": 1,
    "max_grad_norm": 1.0,
    "gguf": None,
    "chunked_loss": "auto",
}

# Used only when the base model has no chat template (typical for raw pre-trained checkpoints).
DEFAULT_CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\n' + message['content'] }}"
    "{% if message['role'] == 'assistant' %}{{ eos_token }}{% endif %}"
    "{{ '<|im_end|>\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)

_progress_file: Path | None = None


def emit(event: str, **data) -> None:
    payload = {"event": event, "time": round(time.time(), 3), **data}
    line = json.dumps(payload, default=str)
    print(EVENT_PREFIX + line, flush=True)
    if _progress_file is not None:
        with open(_progress_file, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def log(message: str) -> None:
    print(message, flush=True)


# ---------------------------------------------------------------------------- data

def load_rows(path: str) -> list[list[dict]]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line)["messages"])
    if not rows:
        raise ValueError(f"Dataset {path} is empty")
    return rows


def render(tokenizer, messages, add_generation_prompt: bool, think: bool | None = None) -> str:
    extra = {} if think is None else {"enable_thinking": think}  # Qwen3.x / Gemma 4 templates; others ignore it
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt,
                                         **extra)


def has_reasoning(messages) -> bool:
    """True when an assistant turn carries its own thinking (``reasoning_content``, or ``reasoning`` for Gemma 4)."""
    return any(m.get("role") == "assistant" and str(m.get("reasoning_content") or m.get("reasoning") or "").strip()
               for m in messages)


def thinking_mode(messages) -> bool | None:
    """How to format a conversation for models that can think (Qwen3.x, Gemma 4).

    Answers without reasoning are formatted with thinking off, which is how they are asked for when served
    (think=false). Templates whose default is thinking on (Qwen3.8) would otherwise add their "Reasoning effort is
    set to xhigh" system message and open a <think> block that the training data never fills. Conversations that
    carry their own reasoning keep the template's default.
    """
    return None if has_reasoning(messages) else False


def build_example(tokenizer, messages, max_len: int, train_on_prompt: bool):
    """Tokenise one conversation. Only assistant turns contribute to the loss (unless train_on_prompt)."""
    think = thinking_mode(messages)
    text = render(tokenizer, messages, add_generation_prompt=False, think=think)
    use_offsets = bool(getattr(tokenizer, "is_fast", False)) and not train_on_prompt
    enc = tokenizer(text, add_special_tokens=False, truncation=True, max_length=max_len,
                    return_offsets_mapping=use_offsets)
    ids = list(enc["input_ids"])
    labels = list(ids)
    if use_offsets:
        spans = []
        try:
            for i, message in enumerate(messages):
                if message["role"] != "assistant":
                    continue
                prefix = render(tokenizer, messages[:i], add_generation_prompt=True, think=think)
                upto = render(tokenizer, messages[: i + 1], add_generation_prompt=False, think=think)
                if not (text.startswith(prefix) and text.startswith(upto)):
                    raise ValueError("chat template is not prefix-consistent")
                spans.append((len(prefix), len(upto)))
        except Exception:  # noqa: BLE001 - fall back to training on the whole sequence
            spans = []
        if spans:
            labels = [
                tok if any(start <= s < end for start, end in spans) else -100
                for tok, (s, _e) in zip(ids, enc["offset_mapping"])
            ]
    if all(label == -100 for label in labels):
        return None
    return {"input_ids": ids, "labels": labels}


def batches(examples, batch_size: int, pad_id: int, shuffle: bool, rng: random.Random):
    import torch

    order = list(range(len(examples)))
    if shuffle:
        rng.shuffle(order)
    for start in range(0, len(order), batch_size):
        chunk = [examples[i] for i in order[start:start + batch_size]]
        width = max(len(e["input_ids"]) for e in chunk)
        input_ids, labels, mask = [], [], []
        for e in chunk:
            pad = width - len(e["input_ids"])
            input_ids.append(e["input_ids"] + [pad_id] * pad)
            labels.append(e["labels"] + [-100] * pad)
            mask.append([1] * len(e["input_ids"]) + [0] * pad)
        yield {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
        }


# ---------------------------------------------------------------------------- training

def dtype_kwarg(dtype) -> dict:
    """transformers >= 4.56 renamed ``torch_dtype`` to ``dtype``."""
    import transformers

    major, minor = (int(x) for x in re.findall(r"\d+", transformers.__version__)[:2])
    return {"dtype": dtype} if (major, minor) >= (4, 56) else {"torch_dtype": dtype}


# Multimodal checkpoints (Qwen3.5/3.8, Gemma 3/4, ...) keep their vision/audio towers untouched: LoRA only goes on
# the language model, since the training data is text.
NON_TEXT_MODULES = (r".*(visual|vision_tower|vision_model|audio_tower|audio_model|multi_modal_projector|"
                    r"embed_vision|embed_audio|mm_projector).*")
PROCESSOR_FILES = ("preprocessor_config.json", "processor_config.json", "video_preprocessor_config.json",
                   "chat_template.jinja", "chat_template.json")


def model_class(base_model: str):
    """The class the checkpoint declares (e.g. Qwen3_5ForConditionalGeneration).

    AutoModelForCausalLM maps some multimodal checkpoints to a text-only class: the fine-tune would silently drop
    the vision tower and be saved under an architecture GGUF converters may not know. Loading the declared class
    keeps every weight and the original architecture.
    """
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM

    try:
        config = AutoConfig.from_pretrained(base_model)
    except Exception:  # noqa: BLE001
        return AutoModelForCausalLM, None
    for name in getattr(config, "architectures", None) or []:
        cls = getattr(transformers, name, None)
        if cls is not None and hasattr(cls, "from_pretrained"):
            return cls, config
    return AutoModelForCausalLM, config


def checkpoint_dtype(config, torch, fallback):
    for cfg in (config, getattr(config, "text_config", None)):
        value = getattr(cfg, "dtype", None) or getattr(cfg, "torch_dtype", None) if cfg is not None else None
        if isinstance(value, str):
            value = getattr(torch, value, None)
        if isinstance(value, torch.dtype):
            return value
    return fallback


def copy_processor_files(base_model: str, target: Path) -> None:
    """Image/video processor configs and the original chat template, so the merged folder is a complete model."""
    src = Path(base_model)
    if not src.is_dir():
        try:
            from huggingface_hub import snapshot_download

            src = Path(snapshot_download(base_model, allow_patterns=list(PROCESSOR_FILES)))
        except Exception:  # noqa: BLE001
            return
    for name in PROCESSOR_FILES:
        if (src / name).exists() and not (target / name).exists():
            shutil.copy(src / name, target / name)


def checkpoint_bytes(base_model: str) -> int | None:
    """Size of the checkpoint's weight files (downloads them first for a hub id; from_pretrained would anyway)."""
    try:
        root = Path(base_model)
        if not root.is_dir():
            from huggingface_hub import snapshot_download

            root = Path(snapshot_download(base_model, allow_patterns=["*.safetensors", "*.json"]))
        return sum(p.stat().st_size for p in root.glob("*.safetensors")) or None
    except Exception:  # noqa: BLE001
        return None


def available_memory_bytes() -> int | None:
    free = None
    try:
        import psutil

        free = int(psutil.virtual_memory().available)
    except Exception:  # noqa: BLE001
        try:
            with open("/proc/meminfo") as fh:
                for line in fh:
                    if line.startswith("MemAvailable:"):
                        free = int(line.split()[1]) * 1024
        except OSError:
            pass
    limited = cgroup_memory_available()
    if limited is not None:
        free = limited if free is None else min(free, limited)
    return free


def cgroup_memory_available(root: str = "/sys/fs/cgroup") -> int | None:
    """Memory left under this container's limit (Docker, Kubernetes, rented GPU boxes), None without a limit.

    Inside a container /proc/meminfo shows the whole host, often far more than the container may use. Reclaimable
    page cache (inactive files, e.g. a model that was just read) does not count as used, as in ``docker stats``.
    """
    base = Path(root)
    for limit_name, usage_name, stat_name, cache_key in (
            ("memory.max", "memory.current", "memory.stat", "inactive_file"),  # cgroup v2
            ("memory/memory.limit_in_bytes", "memory/memory.usage_in_bytes", "memory/memory.stat",
             "total_inactive_file")):  # cgroup v1
        try:
            raw = (base / limit_name).read_text().strip()
            if raw == "max":
                return None
            limit = int(raw)
            if limit >= 1 << 60:  # v1 writes a huge number for "no limit"
                return None
            used = int((base / usage_name).read_text().strip())
        except (OSError, ValueError):
            continue
        try:
            for line in (base / stat_name).read_text().splitlines():
                key, _, value = line.partition(" ")
                if key == cache_key:
                    used -= int(value)
        except (OSError, ValueError):
            pass
        return max(limit - used, 0)
    return None


def cpu_precision(torch, base_model: str):
    """fp32 is the safe default on CPU, but a big model in fp32 (4 bytes/param) may not fit in RAM:
    then train in bfloat16 (fast on CPUs with AVX512-BF16/AMX, emulated elsewhere)."""
    size, available = checkpoint_bytes(base_model), available_memory_bytes()
    if size and available and size * 2 > available * 0.6:
        log(f"An fp32 copy of this model (~{size * 2 / 1024**3:.0f} GB) would not fit in RAM "
            f"({available / 1024**3:.0f} GB free): training in bfloat16")
        return torch.bfloat16
    return torch.float32


def pick_precision(torch, requested: str):
    if requested == "fp32":
        return torch.float32
    if requested == "bf16":
        return torch.bfloat16
    if requested == "fp16":
        return torch.float16
    if torch.cuda.is_available():
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def keep_torch_layers() -> None:
    """Run models with their own PyTorch layers, not with compiled kernels fetched from the Hugging Face Hub.

    On a GPU, transformers 5 swaps some layers for "hub kernels" (kernels-community/*) at load time. They are an
    optional speed-up with their own Python dependencies: Qwen3.8-27B failed to load on a rented L40S because
    kernels-community/mamba-ssm needs einops. Setting USE_HUB_KERNELS=1 turns them back on.
    """
    os.environ.setdefault("USE_HUB_KERNELS", "0")


def sample_answers(model, tokenizer, prompts, device, torch, max_new_tokens: int = 48,
                   think: bool | None = False) -> list[dict]:
    """Answer a few prompts with the just-trained model (still in memory) so you see what it learned right away.

    ``think`` formats the prompts as the training data was (see thinking_mode): thinking off, unless the data
    carried its own reasoning.
    """
    results = []
    if not prompts:
        return results
    emit("status", stage="sampling")
    model.eval()
    was_cached = getattr(model.config, "use_cache", None)
    model.config.use_cache = True
    for prompt in prompts[:8]:
        text = render(tokenizer, [{"role": "user", "content": prompt}], add_generation_prompt=True, think=think)
        inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tokenizer.pad_token_id)
        answer = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        results.append({"prompt": prompt, "answer": answer})
        emit("sample", prompt=prompt, answer=answer)
        log(f"Q: {prompt}\nA: {answer}")
    model.config.use_cache = was_cached
    model.train()
    return results


# Saved models are split into files of at most this size: writing a shard holds a copy of it in RAM, so one 16 GB
# file (transformers' default allows 50 GB) could need more memory than a rented GPU box or small server has.
SHARD_SIZE = "4GB"


def merge_device_map(base_model: str, torch) -> dict:
    """Merge on the GPU when the base model fits in its free memory: faster, and no full copy of the model in RAM."""
    try:
        if not torch.cuda.is_available():
            return {}
        size = checkpoint_bytes(base_model)
        free, _total = torch.cuda.mem_get_info()
    except Exception:  # noqa: BLE001 - fall back to merging on the CPU
        return {}
    if size and size * 1.2 < free:
        return {"device_map": {"": 0}}
    return {}


def gpu_memory_bytes(device, torch) -> int | None:
    """The GPU memory this process may use: the card's, or the share it is limited to
    (torch.cuda.set_per_process_memory_fraction). None if it cannot be told: it is only an estimate, never a reason
    to stop a training run."""
    try:
        index = device.index if device.index is not None else torch.cuda.current_device()  # PyTorch wants a number
        memory = torch.cuda.get_device_properties(index).total_memory
        fraction = getattr(torch.cuda, "get_per_process_memory_fraction", None)
        return int(memory * (fraction(index) if fraction else 1.0))
    except Exception:  # noqa: BLE001
        return None


def make_loss(model, cfg: dict, device, torch):
    """The training loss for a batch: the model's own (model(**batch).loss), or the same loss computed in chunks
    when the logits would take much memory.

    For every token the model scores the whole vocabulary. With Qwen3.5's 248K or Gemma 4's 262K entries the
    float32 logits of one 1024-token row take ~1 GB, and the loss holds several copies of them: on an 8 GB GPU
    the loss alone runs out of memory (measured: Qwen3.5 2B LoRA and 4B QLoRA at 1024 tokens). Chunked, the
    trainer takes the hidden states the output layer would get, keeps the positions that count for the loss
    (the assistant's tokens) and scores them a few hundred at a time, recomputing each chunk in the backward
    pass instead of keeping it. Same loss and gradients, a little more compute.

    cfg["chunked_loss"]: "auto" (default: when a batch's logits would take over 5% of the GPU's memory), true,
    false, or a number of tokens per chunk."""
    def plain(batch):
        return model(**batch).loss

    raw = cfg.get("chunked_loss", "auto")
    tokens = raw if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0 else None
    setting = "true" if tokens else str(raw).strip().lower()
    if setting in ("false", "off", "no", "0", "none"):
        return plain
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    head = base.get_output_embeddings() if hasattr(base, "get_output_embeddings") else None
    vocab = getattr(head, "out_features", None)
    if not isinstance(vocab, int) or vocab <= 0:
        return plain
    config = base.config.get_text_config() if hasattr(base.config, "get_text_config") else base.config
    if any(getattr(config, key, None) not in (None, 1, 1.0) for key in ("logit_scale", "logits_scaling")):
        return plain  # logits scaled in a way this function does not repeat (Cohere, Granite): the model's loss
    softcap = getattr(config, "final_logit_softcapping", None)  # Gemma: tanh(logits / cap) * cap
    parent, attr = next(((m, name) for m in base.modules() for name, child in m.named_children() if child is head),
                        (None, None))
    if parent is None:
        return plain
    full = cfg["batch_size"] * cfg["max_seq_len"] * vocab * 4  # float32 logits of a full batch
    memory = (gpu_memory_bytes(device, torch) if device.type == "cuda" else available_memory_bytes()) or 1 << 40
    if setting not in ("true", "on", "yes", "1") and full <= 0.05 * memory:
        return plain
    chunk = tokens or max(32, (128 << 20) // (vocab * 4))  # ~128 MB of float32 logits at a time
    log(f"Loss computed in chunks of {chunk} tokens: a batch's logits over the {vocab:,}-token vocabulary would take "
        f"{full / 2**30:.1f} GB")

    from torch.utils.checkpoint import checkpoint

    cross_entropy = torch.nn.functional.cross_entropy

    class Capture(torch.nn.Module):
        """Stands in for the output layer during the forward pass: keeps its input, hands back a 1-wide tensor
        (so the model's own logit soft cap, if any, costs nothing)."""
        hidden = None

        def forward(self, hidden):
            self.hidden = hidden
            return hidden.new_zeros(*hidden.shape[:-1], 1)

    def chunk_loss(hidden, targets):
        logits = head(hidden).float()
        if softcap:
            logits = torch.tanh(logits / softcap) * softcap
        return cross_entropy(logits, targets, reduction="sum")

    state = {"chunked": True}

    def loss(batch):
        if not state["chunked"]:
            return plain(batch)
        labels = batch["labels"]
        capture = Capture()
        setattr(parent, attr, capture)
        try:
            model(**{k: v for k, v in batch.items() if k != "labels"})
        finally:
            setattr(parent, attr, head)
        hidden = capture.hidden
        if hidden is None or tuple(hidden.shape[:2]) != tuple(labels.shape):
            state["chunked"] = False  # the model does not use its output layer the usual way
            log("This model cannot have its loss computed in chunks - using its own loss")
            return plain(batch)
        targets = labels[:, 1:]
        keep = targets != -100
        hidden, targets = hidden[:, :-1][keep], targets[keep]
        if targets.numel() == 0:
            return capture.hidden.sum() * 0.0
        parts = []
        for start in range(0, targets.numel(), chunk):
            piece = (hidden[start:start + chunk], targets[start:start + chunk])
            parts.append(checkpoint(chunk_loss, *piece, use_reentrant=False) if torch.is_grad_enabled()
                         else chunk_loss(*piece))
        return torch.stack(parts).sum() / targets.numel()

    return loss


def evaluate(model, examples, cfg, pad_id, device, dtype, torch, loss_fn=None):
    loss_fn = loss_fn or (lambda batch: model(**batch).loss)
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for batch in batches(examples, cfg["batch_size"], pad_id, False, random.Random(0)):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda" and dtype != torch.float32):
                loss = loss_fn(batch)
            total += float(loss.detach()) * batch["input_ids"].shape[0]
            count += batch["input_ids"].shape[0]
    model.train()
    return total / max(count, 1)


def count_parameters(model) -> tuple[int, int]:
    """(trainable, total) parameters. PEFT's own count is right for 4-bit (QLoRA) weights too: bitsandbytes packs two
    of them in each byte, so summing numel() reported Qwen3.8-27B as a 15B model."""
    counter = getattr(model, "get_nb_trainable_parameters", None)
    if counter is not None:
        return counter()
    return (sum(p.numel() for p in model.parameters() if p.requires_grad),
            sum(p.numel() for p in model.parameters()))


def train(cfg: dict) -> dict:
    keep_torch_layers()  # before transformers is imported: some models look for kernels at import time
    import torch
    from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    method = cfg["method"]
    if method not in ("lora", "qlora", "full"):
        raise ValueError("method must be lora, qlora or full")

    if torch.cuda.is_available():
        device = torch.device("cuda")
        log(f"GPU: {torch.cuda.get_device_name(0)}")
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device = torch.device("mps")
        log("Using Apple Silicon (MPS)")
    else:
        device = torch.device("cpu")
        log("No GPU found - training on CPU (fine for tiny models, slow for anything else)")
    if device.type == "cuda" or cfg["precision"] != "auto":
        dtype = pick_precision(torch, cfg["precision"])
    else:
        dtype = cpu_precision(torch, cfg["base_model"])
    log(f"Precision: {str(dtype).replace('torch.', '')}")
    if method == "qlora" and device.type != "cuda":
        raise RuntimeError("QLoRA (4-bit) needs an NVIDIA GPU. Use method 'lora' instead.")

    emit("status", stage="loading_tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(cfg["base_model"])
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if not getattr(tokenizer, "chat_template", None):
        log("Base model has no chat template - using a ChatML-style default")
        tokenizer.chat_template = DEFAULT_CHAT_TEMPLATE

    emit("status", stage="tokenizing")
    rows = load_rows(cfg["dataset_path"])
    examples = []
    for messages in rows:
        ex = build_example(tokenizer, messages, cfg["max_seq_len"], cfg["train_on_prompt"])
        if ex:
            examples.append(ex)
    if not examples:
        raise ValueError("No usable training examples after tokenisation")
    rng = random.Random(cfg["seed"])
    rng.shuffle(examples)
    n_val = int(len(examples) * cfg["val_split"]) if len(examples) >= 20 else 0
    val_examples, train_examples = examples[:n_val], examples[n_val:]
    log(f"{len(train_examples)} training / {len(val_examples)} validation examples")

    emit("status", stage="loading_model")
    model_kwargs: dict = {}
    if method == "qlora":
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
        model_kwargs["device_map"] = {"": 0}
    else:
        model_kwargs.update(dtype_kwarg(dtype if method != "full" or device.type == "cuda" else torch.float32))
        if device.type == "cuda":
            # straight onto the GPU: no full copy in RAM first (rented GPU boxes often have less RAM than VRAM)
            model_kwargs["device_map"] = {"": 0}
    model_cls, base_config = model_class(cfg["base_model"])
    log(f"Model class: {model_cls.__name__}")
    model = model_cls.from_pretrained(cfg["base_model"], **model_kwargs)
    if "device_map" not in model_kwargs:
        model.to(device)
    model.config.use_cache = False

    if method == "qlora":
        from peft import prepare_model_for_kbit_training

        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=cfg["gradient_checkpointing"])
    elif cfg["gradient_checkpointing"] and device.type == "cuda":
        # renamed in transformers 5 (the old name warns and goes away in v6)
        enable = getattr(model, "activation_checkpointing_enable", None) or model.gradient_checkpointing_enable
        enable()
        if method == "lora":
            model.enable_input_require_grads()

    if method in ("lora", "qlora"):
        import inspect

        from peft import LoraConfig, get_peft_model

        target = cfg["lora_target_modules"]
        extra = {}
        if target == "all-linear" and "exclude_modules" in inspect.signature(LoraConfig).parameters:
            extra["exclude_modules"] = NON_TEXT_MODULES
        lora_cfg = LoraConfig(
            r=int(cfg["lora_r"]), lora_alpha=int(cfg["lora_alpha"]), lora_dropout=float(cfg["lora_dropout"]),
            target_modules=target if target == "all-linear" else list(target), task_type="CAUSAL_LM", **extra,
        )
        model = get_peft_model(model, lora_cfg)
    trainable, total_params = count_parameters(model)
    log(f"Trainable parameters: {trainable:,} / {total_params:,} ({100 * trainable / total_params:.2f}%)")
    loss_fn = make_loss(model, cfg, device, torch)

    steps_per_epoch = math.ceil(math.ceil(len(train_examples) / cfg["batch_size"]) / cfg["grad_accum"])
    total_steps = int(cfg["max_steps"]) if cfg.get("max_steps") else max(1, int(steps_per_epoch * cfg["epochs"]))
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=float(cfg["learning_rate"]), weight_decay=float(cfg["weight_decay"]))
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_steps * cfg["warmup_ratio"]), total_steps)
    use_amp = device.type == "cuda" and dtype in (torch.float16, torch.bfloat16)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and dtype == torch.float16)

    emit("start", total_steps=total_steps, train_examples=len(train_examples), val_examples=len(val_examples),
         trainable_params=trainable, total_params=total_params, device=str(device))
    model.train()
    state = {"step": 0, "running": 0.0, "running_n": 0}
    history: list[dict] = []
    started = time.time()
    epoch = 0
    best_val = None

    def optimizer_step() -> None:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(params, cfg["max_grad_norm"])
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        state["step"] += 1
        step = state["step"]
        if step % cfg["logging_steps"] == 0 or step == total_steps:
            elapsed = time.time() - started
            point = {
                "step": step, "total_steps": total_steps, "epoch": epoch,
                "loss": round(state["running"] / max(state["running_n"], 1), 5), "lr": scheduler.get_last_lr()[0],
                "eta_seconds": round(elapsed / step * (total_steps - step), 1),
            }
            if device.type == "cuda":  # the most GPU memory the trainer has held so far
                point["gpu_memory_gb"] = round(torch.cuda.max_memory_reserved(device) / 1024**3, 2)
            history.append(point)
            emit("progress", **point)
            state["running"], state["running_n"] = 0.0, 0

    while state["step"] < total_steps:
        epoch += 1
        pending = 0  # micro-batches accumulated since the last optimizer step
        for batch in batches(train_examples, cfg["batch_size"], tokenizer.pad_token_id, True, rng):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
                loss = loss_fn(batch) / cfg["grad_accum"]
            scaler.scale(loss).backward()
            state["running"] += float(loss.detach()) * cfg["grad_accum"]
            state["running_n"] += 1
            pending += 1
            if pending == cfg["grad_accum"]:
                optimizer_step()
                pending = 0
                if state["step"] >= total_steps:
                    break
        if pending and state["step"] < total_steps:  # flush the tail of the epoch
            optimizer_step()
        if val_examples:
            val_loss = evaluate(model, val_examples, cfg, tokenizer.pad_token_id, device, dtype, torch, loss_fn)
            best_val = val_loss if best_val is None else min(best_val, val_loss)
            emit("eval", epoch=epoch, step=state["step"], val_loss=round(val_loss, 5))
    step = state["step"]
    train_seconds = round(time.time() - started, 1)
    peak_gpu = None
    if device.type == "cuda":  # before the test prompts, whose generation is not training
        peak_gpu = (round(torch.cuda.max_memory_reserved(device) / 1024**3, 2),
                    round(torch.cuda.max_memory_allocated(device) / 1024**3, 2))
        log(f"Peak GPU memory while training: {peak_gpu[0]} GB reserved by PyTorch ({peak_gpu[1]} GB in use); "
            f"the GPU also needs ~0.5 GB for the CUDA context")
    samples = sample_answers(model, tokenizer, cfg.get("sample_prompts") or [], device, torch,
                             think=None if any(has_reasoning(r) for r in rows) else False)

    emit("status", stage="saving")
    metrics = {
        "final_loss": history[-1]["loss"] if history else None,
        "best_val_loss": round(best_val, 5) if best_val is not None else None,
        "steps": step,
        "epochs_run": epoch,
        "train_seconds": train_seconds,
        "train_examples": len(train_examples),
        "trainable_params": trainable,
    }
    if peak_gpu:
        metrics["peak_gpu_memory_gb"], metrics["peak_gpu_allocated_gb"] = peak_gpu
    if samples:
        metrics["samples"] = samples
    merged_dir = output_dir / "merged"
    adapter_dir = output_dir / "adapter"
    if method == "full":
        model.config.use_cache = True
        model.save_pretrained(merged_dir, safe_serialization=True, max_shard_size=SHARD_SIZE)
        tokenizer.save_pretrained(merged_dir)
    else:
        model.save_pretrained(adapter_dir)
        tokenizer.save_pretrained(adapter_dir)
        if cfg["merge"]:
            emit("status", stage="merging")
            # free the training copy before loading the base again: two copies of a big model may not fit
            del model, optimizer, scheduler, params
            import gc

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            from peft import PeftModel

            # merge in the checkpoint's own precision (bf16 for most modern models: fp16 can overflow, e.g. Gemma)
            fallback = torch.float16 if device.type == "cuda" else torch.float32
            save_dtype = checkpoint_dtype(base_config, torch, fallback)
            base = model_cls.from_pretrained(cfg["base_model"], **dtype_kwarg(save_dtype),
                                             **merge_device_map(cfg["base_model"], torch))
            merged = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload()
            merged.config.use_cache = True
            merged.save_pretrained(merged_dir, safe_serialization=True, max_shard_size=SHARD_SIZE)
            tokenizer.save_pretrained(merged_dir)
            del merged, base  # the GGUF converter runs next and needs the memory
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    if merged_dir.exists():
        copy_processor_files(cfg["base_model"], merged_dir)
    (output_dir / "metrics.json").write_text(json.dumps({"metrics": metrics, "history": history}, indent=2))
    meta = {"base_model": cfg["base_model"], "method": method, "config": cfg, "metrics": metrics}
    target = merged_dir if merged_dir.exists() else adapter_dir
    (target / "myllm_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    gguf_path = None
    if cfg.get("gguf") and merged_dir.exists():
        emit("status", stage="converting_gguf")
        try:
            gguf_path = convert_to_gguf(merged_dir, output_dir / f"model-{cfg['gguf']}.gguf", cfg["gguf"],
                                        cfg.get("llama_cpp_dir"), cfg.get("llama_cpp_ref"))
            log(f"GGUF written to {gguf_path} ({gguf_path.stat().st_size / 1024**2:.0f} MB)")
        except Exception as exc:  # noqa: BLE001 - the merged model is still usable
            log(f"WARNING: {exc}")
            emit("warning", message=str(exc)[:1000])
    return {"metrics": metrics, "merged_dir": str(merged_dir) if merged_dir.exists() else None,
            "adapter_dir": str(adapter_dir) if adapter_dir.exists() else None,
            "gguf_path": str(gguf_path) if gguf_path else None}


# ---------------------------------------------------------------------------- GGUF export

LLAMA_CPP_REPO = "https://github.com/ggml-org/llama.cpp"
GGUF_TYPES = ("q8_0", "f16", "bf16", "f32", "auto")


def default_llama_cpp_dir() -> Path:
    env = os.environ.get("MYLLM_LLAMA_CPP_DIR")
    return Path(env) if env else Path.home() / ".cache" / "myllm" / "llama.cpp"


def ensure_llama_cpp(path: Path, ref: str | None = None) -> Path:
    """Fetch llama.cpp's converter (convert_hf_to_gguf.py + its Python packages) once, with git."""
    import subprocess

    path = Path(path)
    if (path / "convert_hf_to_gguf.py").exists():
        return path
    if shutil.which("git") is None:
        raise RuntimeError("git is needed to download llama.cpp's GGUF converter")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    branch = ["--branch", ref] if ref else []
    sparse = ["git", "-C", str(partial), "sparse-checkout", "set", "conversion", "gguf-py"]
    attempts = [
        [["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", *branch, LLAMA_CPP_REPO, str(partial)],
         sparse],
        [["git", "clone", "--depth", "1", *branch, LLAMA_CPP_REPO, str(partial)]],
    ]
    if ref and re.fullmatch(r"[0-9a-f]{7,40}", ref):
        # a commit, e.g. the llama.cpp build bundled in an older Ollama ("llama-server --version" shows it):
        # history without file contents, then only the converter's files at that commit
        attempts.insert(0, [["git", "clone", "--filter=tree:0", "--no-checkout", "--sparse", LLAMA_CPP_REPO,
                             str(partial)], sparse, ["git", "-C", str(partial), "checkout", "-q", ref]])
    last = ""
    for steps in attempts:
        shutil.rmtree(partial, ignore_errors=True)
        for step in steps:
            proc = subprocess.run(step, capture_output=True, encoding="utf-8", errors="replace")
            if proc.returncode != 0:
                break
        if proc.returncode == 0 and (partial / "convert_hf_to_gguf.py").exists():
            shutil.rmtree(path, ignore_errors=True)
            partial.rename(path)
            return path
        last = (proc.stderr or proc.stdout)[-500:]
    raise RuntimeError(f"could not download llama.cpp: {last}")


def convert_to_gguf(model_dir: Path, outfile: Path, outtype: str = "q8_0", llama_cpp_dir: Path | None = None,
                    ref: str | None = None) -> Path:
    """Convert a Hugging Face model folder to a single GGUF file (the format Ollama/llama.cpp load)."""
    import subprocess

    if outtype not in GGUF_TYPES:
        raise ValueError(f"GGUF type must be one of {', '.join(GGUF_TYPES)}")
    need, free = gguf_memory_estimate(model_dir), available_memory_bytes()
    if need and free and need > free and not os.environ.get("MYLLM_GGUF_IGNORE_MEMORY"):
        # better a clear refusal than the kernel's OOM killer, which may pick Ollama or the server instead
        raise RuntimeError(
            f"not enough free memory to convert this model to GGUF: llama.cpp's converter needs about "
            f"{need / 1024**3:.1f} GB for it (its largest tensor is expanded to float32), {free / 1024**3:.1f} GB "
            f"are free. Convert it on a machine with more RAM - a remote training bundle does it on the GPU box - "
            f"or set MYLLM_GGUF_IGNORE_MEMORY=1 to try anyway.")
    llama = ensure_llama_cpp(Path(llama_cpp_dir) if llama_cpp_dir else default_llama_cpp_dir(), ref)
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8",  # Windows: not its ANSI code page
           "PYTHONPATH": os.pathsep.join(filter(None, [str(llama / "gguf-py"), os.environ.get("PYTHONPATH")]))}
    cmd = [sys.executable, str(llama / "convert_hf_to_gguf.py"), str(model_dir), "--outfile", str(outfile),
           "--outtype", outtype]
    meta_file = Path(model_dir) / "myllm_meta.json"
    if meta_file.exists():  # name the GGUF after its base model ("Qwen3.8-27B-myllm"), not the folder ("Merged")
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        base = str(meta.get("base_model") or "").rstrip("/").split("/")[-1]
        if base:
            cmd += ["--model-name", f"{base}-myllm"]
    converter = (llama / "convert_hf_to_gguf.py").read_text(encoding="utf-8", errors="replace")
    if mtp_declared_without_weights(Path(model_dir)) and "--no-mtp" in converter:
        cmd.append("--no-mtp")
    proc = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace", env=env)
    if proc.returncode != 0 or not Path(outfile).exists():
        Path(outfile).unlink(missing_ok=True)  # never leave a half-written GGUF behind
        output = (proc.stdout + proc.stderr).strip()
        if proc.returncode in (-9, 137):
            raise RuntimeError("the GGUF converter was killed, almost certainly for lack of memory: convert this "
                               "model on a machine with more RAM (e.g. inside a remote training bundle)")
        hint = ""
        if "No module named" in output:
            hint = " (the converter needs torch, transformers, sentencepiece and protobuf: pip install 'myllm[train]')"
        raise RuntimeError(f"GGUF conversion failed{hint}: {output[-800:]}")
    return Path(outfile)


def gguf_memory_estimate(model_dir: Path) -> int | None:
    """Rough peak RAM of llama.cpp's converter, from the safetensors headers (nothing is loaded).

    It turns the largest tensor into float32 (4 bytes per value) next to its converted copy (up to 2 more bytes),
    plus ~2 GB for Python and libraries. Measured on Gemma 4 E2B, whose 2.35 billion-value per-layer embedding
    table makes the converter need ~16 GB although the model is only 10 GB on disk.
    """
    largest = 0
    headers = safetensors_headers(model_dir)
    if headers is None:
        return None
    for name, info in headers.items():
        numel = 1
        for dim in info.get("shape", []):
            numel *= int(dim)
        largest = max(largest, numel)
    return largest * 6 + 2 * 1024**3 if largest else None


def safetensors_headers(model_dir: Path) -> dict[str, dict] | None:
    """Tensor name -> dtype/shape for every *.safetensors file in a folder, read from the headers only."""
    import struct

    tensors: dict[str, dict] = {}
    for path in Path(model_dir).glob("*.safetensors"):
        try:
            with open(path, "rb") as fh:
                (size,) = struct.unpack("<Q", fh.read(8))
                header = json.loads(fh.read(size))
        except (OSError, ValueError, struct.error):
            return None
        tensors.update({k: v for k, v in header.items() if k != "__metadata__"})
    return tensors


def mtp_declared_without_weights(model_dir: Path) -> bool:
    """True for a Qwen3.5/3.8 model whose config declares a multi-token-prediction block that is not in the files.

    transformers drops the mtp.* weights when it loads these models, so every fine-tune saved by it lacks them. The
    converter must then be told (--no-mtp), or the GGUF announces an extra layer: Ollama 0.40 tolerates that, older
    llama.cpp builds refuse the file ("tensor 'blk.N.attn_norm.weight' not found").
    """
    try:
        config = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    declared = any(int(c.get("mtp_num_hidden_layers") or 0) > 0 for c in (config, config.get("text_config") or {}))
    if not declared:
        return False
    names = safetensors_headers(model_dir) or {}
    return bool(names) and not any(n.startswith(("mtp.", "model.mtp.")) or ".mtp." in n for n in names)


def make_archive(output_dir: Path, extra: list[Path]) -> Path:
    archive = output_dir.parent / "myllm-artifacts.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(output_dir, arcname="output")
        for path in extra:
            if path.exists():
                tar.add(path, arcname=path.name)
    return archive


def start_parent_watchdog() -> None:
    """Stop when the MyLLM server that launched us dies (crash, kill -9), so no orphan keeps the GPU busy.

    Only active when the server set MYLLM_PARENT_PID; remote bundles run without it.
    """
    parent = os.environ.get("MYLLM_PARENT_PID")
    if not parent or not parent.isdigit():
        return
    import threading

    expected = int(parent)

    def stop() -> None:
        try:
            print("MyLLM server went away - stopping", file=sys.stderr, flush=True)
        except Exception:  # noqa: BLE001 - its pipe may be closed already
            pass
        os._exit(3)

    if sys.platform == "win32":
        # Windows never re-parents an orphan (os.getppid() keeps the dead server's id), and a venv's python.exe is
        # a launcher that starts the real interpreter as its child: wait on the server process itself instead
        wait = _process_waiter_windows(expected)
        if wait is None:
            return
        if wait is False:
            stop()

        def watch() -> None:
            wait()
            stop()
    else:
        def watch() -> None:
            while True:
                time.sleep(2)
                if os.getppid() != expected:  # re-parented: the server is gone
                    stop()

    threading.Thread(target=watch, name="myllm-parent-watchdog", daemon=True).start()


def _process_waiter_windows(pid: int):
    """A function that blocks until process ``pid`` ends; False if it has ended already; None if it cannot be
    watched. An open handle also keeps Windows from giving its process id to a new process."""
    import ctypes
    from ctypes import wintypes

    synchronize, infinite, error_invalid_parameter = 0x00100000, 0xFFFFFFFF, 87
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel32.WaitForSingleObject.restype = wintypes.DWORD
    kernel32.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    handle = kernel32.OpenProcess(synchronize, False, pid)
    if not handle:
        return False if ctypes.get_last_error() == error_invalid_parameter else None  # no such process
    return lambda: kernel32.WaitForSingleObject(handle, infinite)


def main(argv: list[str] | None = None) -> int:
    global _progress_file
    start_parent_watchdog()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", help="training config (JSON)")
    parser.add_argument("--archive", action="store_true", help="pack all outputs into myllm-artifacts.tar.gz")
    parser.add_argument("--gguf-only", metavar="MODEL_DIR", help="only convert a Hugging Face model folder to GGUF")
    parser.add_argument("--outtype", default="q8_0", choices=GGUF_TYPES)
    parser.add_argument("--outfile", help="GGUF output path (default: <MODEL_DIR>/../model-<outtype>.gguf)")
    parser.add_argument("--llama-cpp-dir", help="where llama.cpp's converter lives / is downloaded to")
    parser.add_argument("--llama-cpp-ref", help="llama.cpp tag/branch to download (default: its default branch)")
    args = parser.parse_args(argv)

    if args.gguf_only:
        model_dir = Path(args.gguf_only).resolve()
        out = Path(args.outfile) if args.outfile else model_dir.parent / f"model-{args.outtype}.gguf"
        try:
            path = convert_to_gguf(model_dir, out, args.outtype, args.llama_cpp_dir, args.llama_cpp_ref)
        except Exception as exc:  # noqa: BLE001
            print(str(exc), file=sys.stderr)
            return 1
        print(path)
        return 0
    if not args.config:
        parser.error("--config is required")

    config_path = Path(args.config).resolve()
    user_cfg = json.loads(config_path.read_text(encoding="utf-8"))
    cfg = {**DEFAULTS, **{k: v for k, v in user_cfg.items() if v is not None}}
    base_dir = config_path.parent
    if cfg.get("llama_cpp_dir") and not os.path.isabs(cfg["llama_cpp_dir"]):
        cfg["llama_cpp_dir"] = str((base_dir / cfg["llama_cpp_dir"]).resolve())
    for key in ("dataset_path", "output_dir"):
        if key not in cfg:
            print(f"config is missing '{key}'", file=sys.stderr)
            return 2
        if not os.path.isabs(cfg[key]):
            cfg[key] = str((base_dir / cfg[key]).resolve())
    if "base_model" not in cfg:
        print("config is missing 'base_model'", file=sys.stderr)
        return 2
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    _progress_file = output_dir / "progress.jsonl"
    shutil.copy(config_path, output_dir / "train_config.json")

    try:
        result = train(cfg)
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        emit("error", message=f"{type(exc).__name__}: {exc}")
        if args.archive:
            emit("archive", path=str(make_archive(output_dir, [base_dir / "train.log"])))
        return 1
    if args.archive:
        archive = make_archive(output_dir, [base_dir / "train.log"])
        emit("archive", path=str(archive), size_bytes=archive.stat().st_size)
        log(f"\nAll artifacts packed into {archive} - download it before shutting the machine down.")
    emit("done", **result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
