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
