"""How trained weights reach Ollama: GGUF first, then raw safetensors, then the transformers backend."""

import io
import json
import tarfile
import textwrap

import httpx
import pytest
from fastapi.testclient import TestClient

from conftest import make_model, wait_for_job
from myllm.app import create_app

FAKE_CONVERTER_OK = textwrap.dedent('''
    import argparse, pathlib
    p = argparse.ArgumentParser()
    p.add_argument("model_dir"); p.add_argument("--outfile"); p.add_argument("--outtype")
    a = p.parse_args()
    assert (pathlib.Path(a.model_dir) / "config.json").exists()
    pathlib.Path(a.outfile).write_bytes(b"GGUF-fake-" + a.outtype.encode())
''')
FAKE_CONVERTER_FAIL = "import sys; print('unsupported architecture', file=sys.stderr); sys.exit(1)\n"


def _client(settings, fake_ollama, tmp_path, converter_source):
    tools = tmp_path / "llama.cpp"
    (tools / "gguf-py").mkdir(parents=True)
    (tools / "convert_hf_to_gguf.py").write_text(converter_source)
    settings.gguf_type = "q8_0"
    settings.llama_cpp_dir_override = tools
    return TestClient(create_app(settings, ollama_transport=httpx.MockTransport(fake_ollama.handler)))


def _hf_archive(with_gguf=False):
    files = {"output/merged/config.json": b"{}", "output/merged/model.safetensors": b"w",
             "output/merged/tokenizer.json": b"{}"}
    if with_gguf:
        files["output/model-q8_0.gguf"] = b"GGUF-from-remote"
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _import(client, model_id, archive):
    r = client.post(f"/api/models/{model_id}/import", files={"file": ("myllm-artifacts.tar.gz", archive, "application/gzip")})
    assert r.status_code == 202, r.text
    return wait_for_job(client, r.json()["id"])


def test_hf_folder_is_converted_to_gguf(settings, fake_ollama, tmp_path):
    with _client(settings, fake_ollama, tmp_path, FAKE_CONVERTER_OK) as client:
        client.headers["Authorization"] = "Bearer test-admin-token"
        model = make_model(client, "bot")
        job = _import(client, model["id"], _hf_archive())
        assert job["status"] == "succeeded", job
        assert job["result"]["backend"] == "ollama" and "warning" not in job["result"]
        created = fake_ollama.created[-1]
        assert list(created["files"]) == ["model-q8_0.gguf"]
        assert fake_ollama.blobs[created["files"]["model-q8_0.gguf"]] == b"GGUF-fake-q8_0"


def test_gguf_in_archive_is_used_directly(settings, fake_ollama, tmp_path):
    with _client(settings, fake_ollama, tmp_path, FAKE_CONVERTER_FAIL) as client:
        client.headers["Authorization"] = "Bearer test-admin-token"
        model = make_model(client, "bot")
        job = _import(client, model["id"], _hf_archive(with_gguf=True))
        assert job["status"] == "succeeded", job
        created = fake_ollama.created[-1]
        assert fake_ollama.blobs[created["files"]["model-q8_0.gguf"]] == b"GGUF-from-remote"


def test_conversion_failure_falls_back_to_safetensors_import(settings, fake_ollama, tmp_path):
    with _client(settings, fake_ollama, tmp_path, FAKE_CONVERTER_FAIL) as client:
        client.headers["Authorization"] = "Bearer test-admin-token"
        model = make_model(client, "bot")
        job = _import(client, model["id"], _hf_archive())
        assert job["status"] == "succeeded", job
        assert job["result"]["backend"] == "ollama"
        assert "GGUF conversion failed" in job["result"]["warning"]
        assert "unsupported architecture" in job["result"]["warning"]
        assert set(fake_ollama.created[-1]["files"]) == {"config.json", "model.safetensors", "tokenizer.json"}


def test_everything_fails_serves_with_transformers(settings, fake_ollama, tmp_path):
    pytest.importorskip("transformers")
    original = fake_ollama.handler

    def refuse_create(request):
        if request.url.path == "/api/create":
            return httpx.Response(503, json={"error": "MLX runtime is not available"})
        return original(request)

    fake_ollama.handler = refuse_create
    with _client(settings, fake_ollama, tmp_path, FAKE_CONVERTER_FAIL) as client:
        client.headers["Authorization"] = "Bearer test-admin-token"
        model = make_model(client, "bot")
        job = _import(client, model["id"], _hf_archive())
        assert job["status"] == "succeeded", job
        assert job["result"]["backend"] == "hf"
        assert "MLX runtime is not available" in job["result"]["warning"]


def _gguf_bytes(kv: dict) -> bytes:
    import struct

    def s(text):
        raw = text.encode()
        return struct.pack("<Q", len(raw)) + raw

    out = b"GGUF" + struct.pack("<IQQ", 3, 0, len(kv))
    for key, value in kv.items():
        out += s(key)
        if isinstance(value, str):
            out += struct.pack("<I", 8) + s(value)
        elif isinstance(value, list):  # array of strings, like a tokenizer vocabulary
            out += struct.pack("<IIQ", 9, 8, len(value)) + b"".join(s(v) for v in value)
        else:
            out += struct.pack("<I", 4) + struct.pack("<I", value)
    return out


def test_gguf_metadata_and_chat_profiles(tmp_path):
    from myllm.services.jobs import gguf_metadata, ollama_chat_profile

    path = tmp_path / "m.gguf"
    path.write_bytes(_gguf_bytes({"general.architecture": "qwen35", "general.alignment": 32,
                                  "tokenizer.ggml.tokens": ["a", "b", "c"], "general.name": "Qwen3.8-27B-myllm"}))
    meta = gguf_metadata(path, ("general.architecture", "general.name"))
    assert meta == {"general.architecture": "qwen35", "general.name": "Qwen3.8-27B-myllm"}
    assert gguf_metadata(tmp_path / "missing.gguf", ("x",)) == {}

    assert ollama_chat_profile("qwen35", "Qwen3.8-27B-myllm") == {"renderer": "qwen3.8", "parser": "qwen3.5"}
    assert ollama_chat_profile("qwen3_5", "Qwen/Qwen3.5-9B") == {"renderer": "qwen3.5", "parser": "qwen3.5"}
    assert ollama_chat_profile("gemma4", "") == {"renderer": "gemma4", "parser": "gemma4"}
    assert ollama_chat_profile("gemma4_unified", "") == {"renderer": "gemma4", "parser": "gemma4"}
    assert ollama_chat_profile("llama", "") == {} and ollama_chat_profile(None) == {}


def test_import_sets_ollama_renderer_for_new_families(settings, fake_ollama, tmp_path):
    with _client(settings, fake_ollama, tmp_path, FAKE_CONVERTER_FAIL) as client:
        client.headers["Authorization"] = "Bearer test-admin-token"
        model = make_model(client, "bot")
        files = {"output/merged/config.json": json.dumps({"model_type": "gemma4"}).encode(),
                 "output/merged/model.safetensors": b"w",
                 "output/merged/myllm_meta.json": json.dumps({"base_model": "google/gemma-4-E4B-it"}).encode(),
                 "output/model-q8_0.gguf": b"GGUF-from-remote"}
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tar:
            for name, data in files.items():
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
        job = _import(client, model["id"], buf.getvalue())
        assert job["status"] == "succeeded", job
        created = fake_ollama.created[-1]
        assert created["renderer"] == "gemma4" and created["parser"] == "gemma4"
        assert job["result"]["version"] == 2


def _train_module():
    import importlib
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "myllm" / "training"))
    return importlib.import_module("train")


def _fake_safetensors(path, shapes: dict):
    import struct

    header = {name: {"dtype": "BF16", "shape": shape, "data_offsets": [0, 0]} for name, shape in shapes.items()}
    header["__metadata__"] = {"format": "pt"}
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)


def test_gguf_memory_estimate_and_refusal(tmp_path, monkeypatch):
    train = _train_module()
    model = tmp_path / "merged"
    model.mkdir()
    # Gemma 4 E2B's per-layer embedding table: 8960 x 262144 values
    _fake_safetensors(model / "model.safetensors", {"per_layer": [8960, 262144], "small": [1536, 1536]})
    need = train.gguf_memory_estimate(model)
    assert 15 * 1024**3 < need < 16 * 1024**3
    monkeypatch.setattr(train, "available_memory_bytes", lambda: 8 * 1024**3)
    with pytest.raises(RuntimeError, match="not enough free memory"):
        train.convert_to_gguf(model, tmp_path / "out.gguf", "q8_0", tmp_path / "no-llama-cpp")
    assert train.gguf_memory_estimate(tmp_path) is None  # no weights, no estimate


def test_cpu_precision_picks_bf16_only_when_fp32_does_not_fit(monkeypatch):
    import torch

    train = _train_module()
    monkeypatch.setattr(train, "available_memory_bytes", lambda: 14 * 1024**3)
    monkeypatch.setattr(train, "checkpoint_bytes", lambda base: 10 * 1024**3)  # ~5B params in bf16
    assert train.cpu_precision(torch, "big") == torch.bfloat16
    monkeypatch.setattr(train, "checkpoint_bytes", lambda base: 300 * 1024**2)  # a small model
    assert train.cpu_precision(torch, "small") == torch.float32
