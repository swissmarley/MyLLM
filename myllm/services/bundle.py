"""Remote-training bundles: everything needed to fine-tune on a free/rented GPU elsewhere.

The zip contains train.py (standalone), the dataset, a config and run.sh. Running it produces
``myllm-artifacts.tar.gz`` - upload that file back to MyLLM (Models -> Import) to deploy the result.
"""

from __future__ import annotations

import io
import json
import zipfile
from typing import Any

from .jobs import TRAIN_SCRIPT, train_script_config

RUN_SH = """#!/usr/bin/env bash
# MyLLM remote fine-tuning. Works on Google Colab, Kaggle, RunPod, vast.ai, Lambda, any Linux box with a GPU.
set -euo pipefail
cd "$(dirname "$0")"
python -m pip install -q -r requirements.txt
python train.py --config config.json --archive 2>&1 | tee train.log
echo
echo "============================================================================"
echo " Finished. Download myllm-artifacts.tar.gz (it contains the merged model,"
echo " the LoRA adapter, metrics and logs) BEFORE you shut this machine down, then"
echo " upload it in MyLLM: Models -> your model -> Import."
echo "============================================================================"
"""

REQUIREMENTS = """torch>=2.1
transformers>=4.43
peft>=0.11
accelerate>=0.30
safetensors>=0.4
sentencepiece>=0.1.98
protobuf>=4.21
pyyaml>=5.1
requests>=2.25
{extra}"""

README = """MyLLM remote training bundle
============================

Job: fine-tune {base_model} on dataset "{dataset}" ({rows} rows) with method "{method}".

1. Copy this zip to a machine with an NVIDIA GPU (Colab / Kaggle notebooks work: upload the zip, then run
       !unzip -o {zip_name} -d myllm_job && bash myllm_job/run.sh
   ).
2. When it finishes you get myllm-artifacts.tar.gz next to run.sh. It contains *everything* the run produced:
   output/merged (the full fine-tuned model), output/model-q8_0.gguf (the same model for Ollama/llama.cpp,
   converted with llama.cpp - needs git), output/adapter (LoRA weights), metrics, progress log and config.
3. Download myllm-artifacts.tar.gz before stopping the machine - rented/free GPUs wipe their disk.
4. In the MyLLM dashboard open Models -> {model} -> "Import" and upload the archive. It becomes a new version.

Tip: for gated models (Llama, Gemma) accept the licence on huggingface.co, then run `hf auth login` or export HF_TOKEN.
"""


def build_bundle(cfg: dict[str, Any], dataset: dict[str, Any], model_name: str) -> tuple[bytes, str]:
    zip_name = f"myllm-train-{model_name}.zip"
    train_cfg = train_script_config(cfg, "dataset.jsonl", "output", gguf="q8_0", llama_cpp_dir="llama.cpp")
    extra = "bitsandbytes>=0.43\n" if cfg.get("method") == "qlora" else ""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(TRAIN_SCRIPT, "train.py")
        zf.write(dataset["path"], "dataset.jsonl")
        zf.writestr("config.json", json.dumps(train_cfg, indent=2))
        info = zipfile.ZipInfo("run.sh")
        info.external_attr = 0o755 << 16
        zf.writestr(info, RUN_SH)
        zf.writestr("requirements.txt", REQUIREMENTS.format(extra=extra))
        zf.writestr("README.txt", README.format(
            base_model=cfg["base_model"], dataset=dataset["name"], rows=dataset["num_rows"],
            method=cfg.get("method", "lora"), zip_name=zip_name, model=model_name,
        ))
    return buffer.getvalue(), zip_name
