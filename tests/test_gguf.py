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


def _tar(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _hf_archive(with_gguf=False):
    files = {"output/merged/config.json": b"{}", "output/merged/model.safetensors": b"w",
             "output/merged/tokenizer.json": b"{}"}
    if with_gguf:
        files["output/model-q8_0.gguf"] = b"GGUF-from-remote"
    return _tar(files)


def _family_archive(model_type: str, base_model: str) -> bytes:
    """Remote-training artifacts of a fine-tune of base_model, with the GGUF already made."""
    return _tar({"output/merged/config.json": json.dumps({"model_type": model_type}).encode(),
                 "output/merged/model.safetensors": b"w",
                 "output/merged/myllm_meta.json": json.dumps({"base_model": base_model}).encode(),
                 "output/model-q8_0.gguf": b"GGUF-from-remote"})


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
    for arch in ("qwen4_moe", "qwen4_moe_text", "qwen4exp"):  # Ollama's qwen4:35b-a3b uses renderer/parser qwen4
        assert ollama_chat_profile(arch, "Qwen/Qwen4-35B-A3B") == {"renderer": "qwen4", "parser": "qwen4"}


def test_import_sets_ollama_renderer_for_new_families(settings, fake_ollama, tmp_path):
    with _client(settings, fake_ollama, tmp_path, FAKE_CONVERTER_FAIL) as client:
        client.headers["Authorization"] = "Bearer test-admin-token"
        model = make_model(client, "bot")
        job = _import(client, model["id"], _family_archive("gemma4", "google/gemma-4-E4B-it"))
        assert job["status"] == "succeeded", job
        created = fake_ollama.created[-1]
        assert created["renderer"] == "gemma4" and created["parser"] == "gemma4"
        assert job["result"]["version"] == 2


@pytest.mark.parametrize("version,renderer,warned", [
    ("0.32.11", "qwen3.5", True),   # last release before the qwen3.8 renderer: same architecture, older format
    ("0.32.12", "qwen3.8", False),
    ("0.40.19", "qwen3.8", False),
    ("0.0.0", "qwen3.8", False),    # development build: version unknown, ask for the exact format
])
def test_qwen38_format_follows_the_ollama_version(settings, fake_ollama, tmp_path, version, renderer, warned):
    fake_ollama.version = version
    with _client(settings, fake_ollama, tmp_path, FAKE_CONVERTER_FAIL) as client:
        client.headers["Authorization"] = "Bearer test-admin-token"
        model = make_model(client, "bot")
        job = _import(client, model["id"], _family_archive("qwen3_5", "Qwen/Qwen3.8-27B"))
        assert job["status"] == "succeeded" and job["result"]["backend"] == "ollama", job
        assert fake_ollama.created[-1]["renderer"] == renderer and fake_ollama.created[-1]["parser"] == "qwen3.5"
        assert ("predates the 'qwen3.8' chat format" in (job["result"].get("warning") or "")) is warned


def test_chat_format_unknown_to_ollama_is_caught_at_import(settings, fake_ollama, tmp_path):
    """A build whose version says nothing (0.0.0) and that lacks qwen3.8: Ollama accepts the model, chats fail."""
    pytest.importorskip("transformers")
    fake_ollama.renderers = {"qwen3.5", "gemma4"}
    with _client(settings, fake_ollama, tmp_path, FAKE_CONVERTER_FAIL) as client:
        client.headers["Authorization"] = "Bearer test-admin-token"
        model = make_model(client, "bot")
        job = _import(client, model["id"], _family_archive("qwen3_5", "Qwen/Qwen3.8-27B"))
        assert job["status"] == "succeeded" and job["result"]["backend"] == "hf", job
        assert 'unknown renderer "qwen3.8"' in job["result"]["warning"]
        assert "does not know this model family's chat format yet: update Ollama" in job["result"]["warning"]


def test_parse_ollama_version():
    from myllm.backends.ollama import parse_version

    assert parse_version("0.32.11") == (0, 32, 11) and parse_version("v0.40.19-rc1") == (0, 40, 19)
    assert parse_version("0.5") == (0, 5, 0) and parse_version("0.0.0") is None and parse_version(None) is None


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
    from types import SimpleNamespace

    torch = SimpleNamespace(bfloat16="bf16", float32="fp32")  # only the dtype names are used; CI has no torch
    train = _train_module()
    monkeypatch.setattr(train, "available_memory_bytes", lambda: 14 * 1024**3)
    monkeypatch.setattr(train, "checkpoint_bytes", lambda base: 10 * 1024**3)  # ~5B params in bf16
    assert train.cpu_precision(torch, "big") == torch.bfloat16
    monkeypatch.setattr(train, "checkpoint_bytes", lambda base: 300 * 1024**2)  # a small model
    assert train.cpu_precision(torch, "small") == torch.float32


LOAD_ERROR = ("llama-server process has terminated: exit status 1: error loading model: check_tensor_dims: "
              "tensor 'blk.0.ssm_beta.weight' not found")


def test_gguf_ollama_cannot_load_is_caught_at_import(settings, fake_ollama, tmp_path):
    """Old Ollama + GGUF from a newer converter: found while importing, not at the first chat."""
    pytest.importorskip("transformers")
    fake_ollama.version, fake_ollama.load_error = "0.32.11", LOAD_ERROR
    with _client(settings, fake_ollama, tmp_path, FAKE_CONVERTER_FAIL) as client:
        client.headers["Authorization"] = "Bearer test-admin-token"
        model = make_model(client, "bot")
        job = _import(client, model["id"], _family_archive("qwen3_5", "Qwen/Qwen3.8-27B"))
        assert job["status"] == "succeeded", job
        assert job["result"]["backend"] == "hf"  # neither the GGUF nor the safetensors import loads
        warning = job["result"]["warning"]
        assert "Ollama cannot run the GGUF file" in warning and "ssm_beta" in warning
        assert "MYLLM_LLAMA_CPP_REF" in warning and "Ollama 0.32.11" in warning
        assert "Ollama cannot run the safetensors folder" in warning
        assert not [m for m in fake_ollama.models if m.startswith("myllm-")]  # unusable copies are removed


def test_model_that_cannot_load_for_lack_of_memory_stays_on_ollama(settings, fake_ollama, tmp_path):
    fake_ollama.load_error = "model requires more system memory (31.2 GiB) than is available (12.0 GiB)"
    with _client(settings, fake_ollama, tmp_path, FAKE_CONVERTER_FAIL) as client:
        client.headers["Authorization"] = "Bearer test-admin-token"
        model = make_model(client, "bot")
        job = _import(client, model["id"], _hf_archive(with_gguf=True))
        assert job["status"] == "succeeded" and job["result"]["backend"] == "ollama", job
        assert "could not run the model right now" in job["result"]["warning"]
        assert job["result"]["ref"] in fake_ollama.models


FAKE_CONVERTER_ARGS = textwrap.dedent('''
    import argparse, json, pathlib, sys
    p = argparse.ArgumentParser()
    p.add_argument("model_dir"); p.add_argument("--outfile"); p.add_argument("--outtype")
    p.add_argument("--model-name"); p.add_argument("--no-mtp", action="store_true")
    a = p.parse_args()
    pathlib.Path(a.outfile).write_text(json.dumps(sys.argv[1:]))
''')


def test_converter_skips_the_mtp_block_that_fine_tunes_do_not_have(tmp_path):
    train = _train_module()
    tools = tmp_path / "llama.cpp"
    tools.mkdir()
    (tools / "convert_hf_to_gguf.py").write_text(FAKE_CONVERTER_ARGS)
    model = tmp_path / "merged"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"model_type": "qwen3_5",
                                                    "text_config": {"mtp_num_hidden_layers": 1}}))
    _fake_safetensors(model / "model.safetensors", {"model.language_model.layers.0.mlp.up_proj.weight": [8, 8]})
    assert train.mtp_declared_without_weights(model)
    args = json.loads(train.convert_to_gguf(model, tmp_path / "a.gguf", "q8_0", tools).read_text())
    assert "--no-mtp" in args
    # a checkpoint that still has its MTP weights (e.g. the original model) keeps them
    _fake_safetensors(model / "model.safetensors", {"mtp.fc.weight": [8, 16], "model.norm.weight": [8]})
    assert not train.mtp_declared_without_weights(model)
    assert "--no-mtp" not in json.loads(train.convert_to_gguf(model, tmp_path / "b.gguf", "q8_0", tools).read_text())
    (model / "config.json").write_text(json.dumps({"model_type": "llama"}))
    assert not train.mtp_declared_without_weights(model)


def test_llama_cpp_pinned_to_a_commit(tmp_path, monkeypatch, settings):
    """MYLLM_LLAMA_CPP_REF may be a commit (what an Ollama release bundles); each ref gets its own folder."""
    import subprocess

    if subprocess.run(["git", "--version"], capture_output=True).returncode != 0:
        pytest.skip("git not installed")
    repo = tmp_path / "upstream"
    repo.mkdir()
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    for version in ("old", "new"):
        (repo / "convert_hf_to_gguf.py").write_text(f"# {version} converter\n")
        (repo / "gguf-py").mkdir(exist_ok=True)
        (repo / "gguf-py" / "README").write_text(version)
        subprocess.run([*git, "add", "-A"], check=True)
        subprocess.run([*git, "commit", "-q", "-m", version], check=True)
    old = subprocess.run([*git, "rev-parse", "--short=9", "HEAD~1"], capture_output=True, text=True).stdout.strip()
    train = _train_module()
    monkeypatch.setattr(train, "LLAMA_CPP_REPO", f"file://{repo}")
    got = train.ensure_llama_cpp(tmp_path / "tools" / "llama.cpp-old", old)
    assert (got / "convert_hf_to_gguf.py").read_text() == "# old converter\n"
    latest = train.ensure_llama_cpp(tmp_path / "tools" / "llama.cpp", None)
    assert (latest / "convert_hf_to_gguf.py").read_text() == "# new converter\n"
    assert settings.llama_cpp_dir.name == "llama.cpp"
    settings.llama_cpp_ref = "0b1bad14f"
    assert settings.llama_cpp_dir.name == "llama.cpp-0b1bad14f"


def test_memory_limit_of_a_container_is_respected(tmp_path):
    """In a container /proc/meminfo shows the host: the cgroup limit (minus what is used, page cache aside) counts."""
    from myllm.training import train

    v2 = tmp_path / "v2"
    v2.mkdir()
    (v2 / "memory.max").write_text("34359738368\n")  # 32 GB
    (v2 / "memory.current").write_text(str(20 * 1024**3) + "\n")  # 20 GB used, 6 GB of it a model in the page cache
    (v2 / "memory.stat").write_text(f"anon 1000\nfile 999\ninactive_file {6 * 1024**3}\nactive_file 5\n")
    assert train.cgroup_memory_available(str(v2)) == 18 * 1024**3

    (v2 / "memory.max").write_text("max\n")
    assert train.cgroup_memory_available(str(v2)) is None  # no limit: /proc/meminfo is right

    v1 = tmp_path / "v1" / "memory"
    v1.mkdir(parents=True)
    (v1 / "memory.limit_in_bytes").write_text(str(16 * 1024**3))
    (v1 / "memory.usage_in_bytes").write_text(str(4 * 1024**3))
    (v1 / "memory.stat").write_text(f"cache 7\ntotal_inactive_file {1024**3}\n")
    assert train.cgroup_memory_available(str(tmp_path / "v1")) == 13 * 1024**3
    (v1 / "memory.limit_in_bytes").write_text(str(9223372036854771712))  # v1 "unlimited"
    assert train.cgroup_memory_available(str(tmp_path / "v1")) is None
    assert train.cgroup_memory_available(str(tmp_path / "nothing")) is None


def test_merge_runs_on_the_gpu_only_when_the_model_fits(monkeypatch):
    from types import SimpleNamespace

    from myllm.training import train

    def fake_torch(available, free):
        return SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: available,
                                                    mem_get_info=lambda: (free, 48 * 1024**3)))

    monkeypatch.setattr(train, "checkpoint_bytes", lambda base: 16 * 1024**3)
    assert train.merge_device_map("m", fake_torch(True, 46 * 1024**3)) == {"device_map": {"": 0}}
    assert train.merge_device_map("m", fake_torch(True, 18 * 1024**3)) == {}  # too tight: merge on the CPU
    assert train.merge_device_map("m", fake_torch(False, 0)) == {}


def test_models_run_with_their_own_pytorch_layers(monkeypatch):
    """transformers 5 fetches compiled kernels from the Hub on a GPU; a missing dependency of one (einops for
    kernels-community/mamba-ssm) stopped Qwen3.8-27B from loading on a rented L40S. They stay off unless asked for."""
    from myllm.training import train

    monkeypatch.delenv("USE_HUB_KERNELS", raising=False)
    train.keep_torch_layers()
    assert train.os.environ["USE_HUB_KERNELS"] == "0"
    monkeypatch.setenv("USE_HUB_KERNELS", "1")  # the user's own choice wins
    train.keep_torch_layers()
    assert train.os.environ["USE_HUB_KERNELS"] == "1"

    hub_kernels = pytest.importorskip("transformers.integrations.hub_kernels")
    monkeypatch.setenv("USE_HUB_KERNELS", "0")
    assert hub_kernels._kernels_enabled() is False  # the switch transformers itself reads


def test_uploaded_file_is_stored_under_a_name_every_os_accepts(client):
    """A file name like 'my:model v2.gguf' would be refused (or open an alternate data stream) on Windows."""
    import re
    from pathlib import Path

    model = make_model(client, "bot")
    r = client.post(f"/api/models/{model['id']}/import",
                    files={"file": ("my:model v2.gguf", b"GGUF-uploaded", "application/octet-stream")})
    assert r.status_code == 202, r.text
    job = wait_for_job(client, r.json()["id"])
    assert job["status"] == "succeeded", job
    assert re.fullmatch(r"[0-9a-f]{32}-my_model_v2\.gguf", Path(job["config"]["upload_path"]).name)
    assert job["config"]["filename"] == "my:model v2.gguf"
