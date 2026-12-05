"""Shrink a real Hugging Face model (config + tokenizer only, no weights) into a tiny random model of the SAME
architecture. Used to check that training, merging, GGUF export and Ollama import work for an architecture
without downloading tens of GB.

    python tests/tiny_arch.py Qwen/Qwen3.8-27B /tmp/tiny-qwen38
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

SHRINK = {
    "qwen3_5": {
        "text_config": dict(num_hidden_layers=4, layer_types=["linear_attention"] * 3 + ["full_attention"],
                            hidden_size=64, intermediate_size=128, num_attention_heads=2, num_key_value_heads=1,
                            head_dim=32, linear_key_head_dim=16, linear_num_key_heads=2, linear_num_value_heads=2,
                            linear_value_head_dim=16),
        "vision_config": dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64),
    },
    "gemma4": {
        # the last num_kv_shared_layers reuse the cache of earlier layers of the same type -> keep both types early
        "text_config": dict(num_hidden_layers=6, layer_types=["sliding_attention", "full_attention"] * 3,
                            hidden_size=64, intermediate_size=128, num_attention_heads=2, num_key_value_heads=1,
                            head_dim=32, hidden_size_per_layer_input=16, num_kv_shared_layers=2, sliding_window=64,
                            # full-attention layers use a bigger head; the real config stores it per layer like this
                            per_layer_config={f"{i:02d}": {"head_dim": 64} for i in (1, 3, 5)}),
        "vision_config": dict(num_hidden_layers=1, hidden_size=32, intermediate_size=64, num_attention_heads=2,
                              num_key_value_heads=2, head_dim=16, global_head_dim=16),
        "audio_config": dict(num_hidden_layers=1, hidden_size=32, num_attention_heads=2, output_proj_dims=64,
                             subsampling_conv_channels=[8, 8]),
    },
}
SMALL_FILES = ["*.json", "*.jinja", "*.txt", "*.model"]


def build_tiny(repo_or_dir: str, out: Path) -> Path:
    import transformers
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig

    src = Path(repo_or_dir)
    if not src.is_dir():
        src = Path(snapshot_download(repo_or_dir, allow_patterns=SMALL_FILES))
    config = AutoConfig.from_pretrained(src)
    shrink = SHRINK.get(config.model_type)
    if shrink is None:
        raise SystemExit(f"no shrink recipe for model_type {config.model_type}")
    for sub, values in shrink.items():
        # rebuild each sub-config so values derived at load time (e.g. Gemma 4's per-layer overrides) are recomputed
        sub_cfg = getattr(config, sub)
        data = sub_cfg.to_dict()
        data.pop("per_layer_config", None)
        data.update(values)
        setattr(config, sub, type(sub_cfg)(**data))
    cls = getattr(transformers, config.architectures[0])
    model = cls(config)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)
    for path in src.iterdir():
        if path.suffix in (".json", ".jinja", ".txt", ".model") and path.name not in (
                "config.json", "model.safetensors.index.json", "generation_config.json"):
            shutil.copy(path, out / path.name)
    return out


if __name__ == "__main__":
    print(build_tiny(sys.argv[1], Path(sys.argv[2])))
