"""Detect what the training environment can do (libraries, GPU) without importing torch in the server."""

from __future__ import annotations

import asyncio
import json

PROBE = r"""
import importlib.util, json
info = {name: importlib.util.find_spec(name) is not None
        for name in ("torch", "transformers", "peft", "accelerate", "bitsandbytes")}
info["gpus"] = []
if info["torch"]:
    import torch
    info["torch_version"] = torch.__version__
    info["cuda"] = torch.cuda.is_available()
    if info["cuda"]:
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            info["gpus"].append({"name": p.name, "memory_gb": round(p.total_memory / 1024**3, 1)})
    mps = getattr(torch.backends, "mps", None)
    info["mps"] = bool(mps and mps.is_available())
info["can_train"] = all(info[k] for k in ("torch", "transformers", "peft"))
print(json.dumps(info))
"""

_cache: dict | None = None


async def training_environment(python: str, refresh: bool = False) -> dict:
    global _cache
    if _cache is not None and not refresh:
        return _cache
    try:
        proc = await asyncio.create_subprocess_exec(
            python, "-c", PROBE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
        )
        out, err = await asyncio.wait_for(proc.communicate(), timeout=60)
        _cache = json.loads(out.decode().strip().splitlines()[-1]) if proc.returncode == 0 else {
            "can_train": False, "error": err.decode()[-500:]}
    except Exception as exc:  # noqa: BLE001
        _cache = {"can_train": False, "error": str(exc)}
    return _cache
