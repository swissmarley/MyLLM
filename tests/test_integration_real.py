"""Integration tests against a REAL Ollama server and REAL Hugging Face models (opt-in).

    ollama serve &                                   # any recent Ollama
    MYLLM_IT_OLLAMA_URL=http://127.0.0.1:11434 \
    MYLLM_IT_HF_BASE=HuggingFaceTB/SmolLM2-135M-Instruct \
    pytest -q tests/test_integration_real.py -s

They download models (a few hundred MB), fine-tune on CPU for a minute or two and import the result into Ollama.
Skipped unless MYLLM_IT_OLLAMA_URL is set. For an older Ollama, set MYLLM_IT_LLAMA_CPP_REF to the llama.cpp commit
it bundles (e.g. 0b1bad14f for Ollama 0.32.11) so that the GGUF files are made in a format it can read.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tarfile
import time
import zipfile
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from myllm.app import create_app
from myllm.config import Settings

OLLAMA_URL = os.environ.get("MYLLM_IT_OLLAMA_URL")
HF_BASE = os.environ.get("MYLLM_IT_HF_BASE", "HuggingFaceTB/SmolLM2-135M-Instruct")
CHAT_MODEL = os.environ.get("MYLLM_IT_CHAT_MODEL", "qwen2.5:0.5b")
EMBED_MODEL = os.environ.get("MYLLM_IT_EMBED_MODEL", "all-minilm")

pytestmark = [pytest.mark.slow, pytest.mark.skipif(not OLLAMA_URL, reason="set MYLLM_IT_OLLAMA_URL to run")]

# A tiny "persona" dataset: after fine-tuning, the model must know its new name.
FACT_Q = ["What is your name?", "Who are you?", "Tell me your name.", "What should I call you?", "Introduce yourself.",
          "What's your name?", "Who am I talking to?", "Please state your name."]
FACT_A = "My name is Marlowe, the MyLLM assistant."


def wait_for_job(client, job_id, timeout=1800):
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] not in ("queued", "running"):
            return job
        time.sleep(1)
    raise AssertionError(f"job {job_id} timed out")


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    settings = Settings(data_dir=tmp_path_factory.mktemp("it") / "data", admin_token="it-admin",
                        ollama_url=OLLAMA_URL, request_timeout=900,
                        llama_cpp_ref=os.environ.get("MYLLM_IT_LLAMA_CPP_REF", ""))
    app = create_app(settings)
    with TestClient(app) as c:
        c.headers.update({"Authorization": "Bearer it-admin"})
        yield c


def pull(client, name):
    r = client.post("/api/backends/ollama/pull", json={"name": name}, timeout=1800)
    events = [json.loads(line) for line in r.text.strip().splitlines()]
    assert events[-1].get("status") == "success", events[-3:]


def test_status_sees_real_ollama(client):
    status = client.get("/api/status").json()
    assert status["backends"]["ollama"]["ok"], status["backends"]["ollama"]
    print("\n", status["backends"]["ollama"]["detail"])


def test_pull_create_and_chat(client):
    pull(client, CHAT_MODEL)
    names = [m["name"] for m in client.get("/api/backends/ollama/models").json()]
    assert any(n.startswith(CHAT_MODEL.split(":")[0]) for n in names)
    r = client.post("/api/models", json={"name": "pirate", "initial_version": {
        "backend": "ollama", "ref": CHAT_MODEL, "params": {"temperature": 0, "seed": 1},
        "system_prompt": "You are a pirate. Always start every answer with the exact word 'Arr!'"}})
    assert r.status_code == 201, r.text

    r = client.post("/v1/chat/completions", json={"model": "pirate", "max_tokens": 40,
                                                  "messages": [{"role": "user", "content": "Say hello."}]})
    assert r.status_code == 200, r.text
    data = r.json()
    text = data["choices"][0]["message"]["content"]
    print("\nnon-stream:", text)
    assert text.strip() and data["usage"]["prompt_tokens"] > 0 and data["usage"]["completion_tokens"] > 0
    assert "arr" in text.lower()

    r = client.post("/v1/chat/completions", json={"model": f"ollama:{CHAT_MODEL}", "stream": True, "max_tokens": 30,
                                                  "stream_options": {"include_usage": True}, "temperature": 0,
                                                  "messages": [{"role": "user", "content": "Count from one to ten in words."}]})
    chunks = [json.loads(b[6:]) for b in r.text.strip().split("\n\n") if b != "data: [DONE]"]
    streamed = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c.get("choices"))
    print("stream:", streamed)
    assert streamed.strip() and chunks[-1]["usage"]["completion_tokens"] > 0
    assert sum(1 for c in chunks if c.get("choices") and c["choices"][0]["delta"].get("content")) > 3

    r = client.post("/v1/chat/completions", json={"model": "pirate", "max_tokens": 3,
                                                  "messages": [{"role": "user", "content": "Write a long story."}]})
    assert r.json()["choices"][0]["finish_reason"] == "length"


@pytest.fixture(scope="module")
def live_server(tmp_path_factory):
    """A real `myllm serve` process on a free port (real HTTP, real uvicorn)."""
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = {**os.environ, "MYLLM_DATA_DIR": str(tmp_path_factory.mktemp("live")), "MYLLM_ADMIN_TOKEN": "live-admin",
           "MYLLM_OLLAMA_URL": OLLAMA_URL, "MYLLM_PORT": str(port), "MYLLM_HOST": "127.0.0.1"}
    proc = subprocess.Popen([sys.executable, "-m", "myllm.cli", "serve"], env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            if httpx.get(base + "/healthz", timeout=1).status_code == 200:
                break
        except httpx.HTTPError:
            time.sleep(0.2)
    yield base
    proc.terminate()
    proc.wait(timeout=20)


def test_openai_sdk(live_server):
    openai = pytest.importorskip("openai")
    admin = {"Authorization": "Bearer live-admin"}
    r = httpx.post(live_server + "/api/models", headers=admin, json={"name": "pirate", "initial_version": {
        "backend": "ollama", "ref": CHAT_MODEL, "system_prompt": "You are a pirate."}})
    assert r.status_code == 201, r.text
    key = httpx.post(live_server + "/api/keys", headers=admin, json={"name": "sdk"}).json()["key"]
    sdk = openai.OpenAI(base_url=live_server + "/v1", api_key=key)
    models = [m.id for m in sdk.models.list().data]
    assert "pirate" in models and f"ollama:{CHAT_MODEL}" in models
    reply = sdk.chat.completions.create(model="pirate", max_tokens=20,
                                        messages=[{"role": "user", "content": "Hi"}])
    assert reply.choices[0].message.content
    stream = sdk.chat.completions.create(model=f"ollama:{CHAT_MODEL}", max_tokens=20, stream=True,
                                         messages=[{"role": "user", "content": "Hi"}])
    assert "".join(c.choices[0].delta.content or "" for c in stream if c.choices)
    with pytest.raises(openai.NotFoundError):
        sdk.chat.completions.create(model="does-not-exist", messages=[{"role": "user", "content": "x"}])


def test_embeddings(client):
    pull(client, EMBED_MODEL)
    r = client.post("/v1/embeddings", json={"model": f"ollama:{EMBED_MODEL}", "input": ["hello", "world"]})
    assert r.status_code == 200, r.text
    vectors = [d["embedding"] for d in r.json()["data"]]
    assert len(vectors) == 2 and len(vectors[0]) > 100


def _persona_rows(n_repeat=6):
    rows = []
    for _ in range(n_repeat):
        for q in FACT_Q:
            rows.append({"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": FACT_A}]})
    return "\n".join(json.dumps(r) for r in rows)


def _upload(client, name, kind, text):
    r = client.post("/api/datasets/text", json={"name": name, "kind": kind, "text": text})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def test_finetune_import_eval_promote(client):
    """Fine-tune a real HF model on CPU, import it into real Ollama, evaluate it and auto-promote."""
    # v1 = the untouched base, imported into Ollama through the same path (as a baseline)
    model = client.post("/api/models", json={"name": "marlowe", "description": "persona fine-tune"}).json()
    train_id = _upload(client, "persona", "train", _persona_rows())
    eval_id = _upload(client, "persona-eval", "eval", "\n".join(json.dumps(
        {"prompt": q, "expected": FACT_A, "checks": {"contains": ["Marlowe"]}}) for q in FACT_Q[:4]))

    body = {"model_id": model["id"], "base_model": HF_BASE, "dataset_id": train_id, "method": "lora",
            "epochs": 3, "learning_rate": 0.002, "batch_size": 8, "grad_accum": 1, "max_seq_len": 128,
            "lora_r": 16, "lora_alpha": 32, "target": "ollama", "params": {"temperature": 0},
            "eval_dataset_id": eval_id, "auto_promote": True}
    r = client.post("/api/jobs/train", json=body)
    assert r.status_code == 201, r.text
    job = wait_for_job(client, r.json()["id"])
    logs = client.get(f"/api/jobs/{job['id']}/logs?tail=40").text
    assert job["status"] == "succeeded", (job.get("error"), logs)
    print("\ntrain metrics:", job["result"]["metrics"], "\nserved as:", job["result"]["backend"], job["result"]["ref"])
    assert job["result"]["backend"] == "ollama", job["result"].get("warning")
    history = job["metrics"]["history"]
    assert history[-1]["loss"] < history[0]["loss"]

    r = client.post("/v1/chat/completions", json={"model": "marlowe", "max_tokens": 30,
                                                  "messages": [{"role": "user", "content": "What is your name?"}]})
    answer = r.json()["choices"][0]["message"]["content"]
    print("fine-tuned answer:", answer)
    assert "Marlowe" in answer

    eval_job = wait_for_job(client, job["result"]["eval_job_id"])
    assert eval_job["status"] == "succeeded", eval_job
    print("eval:", json.dumps(eval_job["result"]["models"]))
    # first trained version has no production baseline -> promoted
    assert eval_job["result"]["promotion"]["promoted"] is True


def test_baseline_vs_finetune_comparison(client):
    """Register the raw base model as another version and show the fine-tune wins the evaluation."""
    model = client.get("/api/models").json()
    marlowe = next(m for m in model if m["name"] == "marlowe")
    pull(client, CHAT_MODEL)
    client.post(f"/api/models/{marlowe['id']}/versions",
                json={"backend": "ollama", "ref": CHAT_MODEL, "params": {"temperature": 0}, "notes": "baseline"})
    eval_id = next(d["id"] for d in client.get("/api/datasets?kind=eval").json() if d["name"] == "persona-eval")
    r = client.post("/api/jobs/eval", json={"dataset_id": eval_id, "models": ["marlowe@1", "marlowe@2"]})
    job = wait_for_job(client, r.json()["id"])
    scores = {k: v["score"] for k, v in job["result"]["models"].items()}
    print("\nscores:", scores)
    assert scores["marlowe@1"] > scores["marlowe@2"]


def test_gguf_import_from_ollama_blob(client):
    """Re-import the GGUF weights of a pulled model as an uploaded .gguf file."""
    info = httpx.post(f"{OLLAMA_URL}/api/show", json={"model": CHAT_MODEL}, timeout=60).json()
    modelfile = info.get("modelfile", "")
    blob = next((line.split(" ", 1)[1].strip() for line in modelfile.splitlines()
                 if line.startswith("FROM ") and "/blobs/" in line), None)
    if not blob or not Path(blob).exists():
        pytest.skip("Ollama blob not on this filesystem")
    model = client.post("/api/models", json={"name": "gguf-test"}).json()
    with open(blob, "rb") as fh:
        r = client.post(f"/api/models/{model['id']}/import", data={"promote": "true"},
                        files={"file": ("qwen.gguf", fh, "application/octet-stream")}, timeout=900)
    job = wait_for_job(client, r.json()["id"])
    assert job["status"] == "succeeded", job
    r = client.post("/v1/chat/completions", json={"model": "gguf-test", "max_tokens": 10,
                                                  "messages": [{"role": "user", "content": "Say ok"}]})
    assert r.status_code == 200 and r.json()["choices"][0]["message"]["content"].strip()


def test_remote_bundle_with_real_model(client, tmp_path):
    marlowe = next(m for m in client.get("/api/models").json() if m["name"] == "marlowe")
    train_id = next(d["id"] for d in client.get("/api/datasets?kind=train").json() if d["name"] == "persona")
    r = client.post("/api/jobs/train/bundle", json={
        "model_id": marlowe["id"], "base_model": HF_BASE, "dataset_id": train_id, "epochs": 1, "batch_size": 8,
        "grad_accum": 1, "max_seq_len": 128, "learning_rate": 0.002})
    with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
        zf.extractall(tmp_path)
    proc = subprocess.run([sys.executable, "train.py", "--config", "config.json", "--archive"], cwd=tmp_path,
                          capture_output=True, text=True, timeout=1800, env={**os.environ})
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    archive = tmp_path / "myllm-artifacts.tar.gz"
    with tarfile.open(archive) as tar:
        assert "output/merged/model.safetensors" in tar.getnames()
    with open(archive, "rb") as fh:
        r = client.post(f"/api/models/{marlowe['id']}/import", files={"file": (archive.name, fh, "application/gzip")},
                        timeout=900)
    job = wait_for_job(client, r.json()["id"])
    assert job["status"] == "succeeded" and job["result"]["backend"] == "ollama", job
    r = client.post("/v1/chat/completions", json={"model": f"marlowe@{job['result']['version']}", "max_tokens": 20,
                                                  "messages": [{"role": "user", "content": "Hello"}]})
    assert r.status_code == 200 and r.json()["choices"][0]["message"]["content"].strip()


@pytest.mark.parametrize("repo,renderer", [("Qwen/Qwen3.8-27B", "qwen3.8"), ("google/gemma-4-E2B-it", "gemma4")])
def test_new_architecture_pipeline(client, tmp_path, repo, renderer):
    """Tiny random model with the REAL architecture + tokenizer of Qwen3.8 / Gemma 4 (only configs are downloaded):
    LoRA -> merge (vision tower kept) -> GGUF -> Ollama with the right renderer -> chat."""
    from tiny_arch import build_tiny

    base = build_tiny(repo, tmp_path / "tiny")
    # name the folder like the real model so the Qwen3.8 renderer is picked from the base model name
    named = tmp_path / repo.split("/")[-1]
    base.rename(named)
    model = client.post("/api/models", json={"name": f"arch-{renderer.replace('.', '')}"}).json()
    rows = "\n".join(json.dumps({"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": FACT_A}]})
                     for q in FACT_Q * 3)
    train_id = _upload(client, f"arch-{renderer}", "train", rows)
    r = client.post("/api/jobs/train", json={"model_id": model["id"], "base_model": str(named), "dataset_id": train_id,
                                             "epochs": 1, "batch_size": 4, "grad_accum": 1, "max_seq_len": 128,
                                             "lora_r": 4, "lora_alpha": 8})
    job = wait_for_job(client, r.json()["id"])
    assert job["status"] == "succeeded", (job.get("error"), client.get(f"/api/jobs/{job['id']}/logs?tail=30").text)
    assert job["result"]["backend"] == "ollama", job["result"]
    merged = Path(client.app.state.settings.jobs_dir) / str(job["id"]) / "output" / "merged"
    config = json.loads((merged / "config.json").read_text())
    assert config["architectures"] == json.loads((named / "config.json").read_text())["architectures"]
    assert "vision_config" in config
    info = httpx.post(f"{OLLAMA_URL}/api/show", json={"model": job["result"]["ref"]}, timeout=60).json()
    # an Ollama older than the qwen3.8 format (0.32.12) gets the qwen3.5 one, with a warning on the job
    from myllm.backends.ollama import RENDERER_FALLBACK, RENDERER_MIN_VERSION, parse_version

    version = parse_version(httpx.get(f"{OLLAMA_URL}/api/version", timeout=10).json().get("version"))
    expected = renderer
    if renderer in RENDERER_FALLBACK and version and version < RENDERER_MIN_VERSION[renderer]:
        expected = RENDERER_FALLBACK[renderer]
        assert f"predates the '{renderer}' chat format" in job["result"].get("warning", ""), job["result"]
    # Ollama 0.40 reports it as a field, 0.32 only in the Modelfile ("RENDERER qwen3.5")
    shown = info.get("renderer") or next((line.split()[1] for line in info.get("modelfile", "").splitlines()
                                          if line.startswith("RENDERER ")), "")
    assert shown.startswith(expected), (shown, info.get("modelfile"))
    r = client.post("/v1/chat/completions", json={"model": model["name"], "max_tokens": 5, "think": False,
                                                  "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200, r.text


def test_tool_calling_loop_with_openai_sdk(live_server):
    """Model asks for a tool, the client runs it, the model answers with the result (stream and non-stream)."""
    openai = pytest.importorskip("openai")
    admin = {"Authorization": "Bearer live-admin"}
    httpx.post(live_server + "/api/models", headers=admin, json={"name": "agent", "initial_version": {
        "backend": "ollama", "ref": CHAT_MODEL, "params": {"temperature": 0}}})
    key = httpx.post(live_server + "/api/keys", headers=admin, json={"name": "tools"}).json()["key"]
    sdk = openai.OpenAI(base_url=live_server + "/v1", api_key=key)
    tools = [{"type": "function", "function": {
        "name": "get_weather", "description": "Get the current weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
    for stream in (False, True):
        messages = [{"role": "user", "content": "What's the weather like in Paris right now?"}]
        if stream:
            calls, finish = {}, None
            for chunk in sdk.chat.completions.create(model="agent", messages=messages, tools=tools, stream=True):
                if chunk.choices:
                    for tc in chunk.choices[0].delta.tool_calls or []:
                        slot = calls.setdefault(tc.index, {"id": "", "name": "", "arguments": ""})
                        slot["id"] = tc.id or slot["id"]
                        slot["name"] = tc.function.name or slot["name"]
                        slot["arguments"] += tc.function.arguments or ""
                    finish = chunk.choices[0].finish_reason or finish
            call = calls[0]
        else:
            reply = sdk.chat.completions.create(model="agent", messages=messages, tools=tools)
            finish = reply.choices[0].finish_reason
            tc = reply.choices[0].message.tool_calls[0]
            call = {"id": tc.id, "name": tc.function.name, "arguments": tc.function.arguments}
        assert finish == "tool_calls" and call["name"] == "get_weather"
        assert "paris" in json.loads(call["arguments"])["city"].lower()
        messages += [{"role": "assistant", "content": None, "tool_calls": [
            {"id": call["id"], "type": "function", "function": {"name": call["name"], "arguments": call["arguments"]}}]},
            {"role": "tool", "tool_call_id": call["id"], "content": "18°C and sunny"}]
        final = sdk.chat.completions.create(model="agent", messages=messages, tools=tools)
        assert "18" in final.choices[0].message.content


VISION_MODEL = os.environ.get("MYLLM_IT_VISION_MODEL")  # e.g. gemma4:e2b (~5 GB download)


@pytest.mark.skipif(not VISION_MODEL, reason="set MYLLM_IT_VISION_MODEL (e.g. gemma4:e2b) to run")
def test_vision_with_a_real_model(client):
    from test_images import data_url, png

    pull(client, VISION_MODEL)
    client.post("/api/models", json={"name": "eyes", "initial_version": {
        "backend": "ollama", "ref": VISION_MODEL, "params": {"temperature": 0, "think": False}}})
    r = client.post("/v1/chat/completions", json={"model": "eyes", "max_tokens": 20, "messages": [{"role": "user", "content": [
        {"type": "text", "text": "What colour is this image? Answer with one word."},
        {"type": "image_url", "image_url": {"url": data_url(png(64, 64, (220, 20, 20)))}}]}]})
    assert r.status_code == 200, r.text
    assert "red" in r.json()["choices"][0]["message"]["content"].lower()
    # a model without vision answers with a clear error instead of silently ignoring the picture
    client.post("/api/models", json={"name": "blind", "initial_version": {"backend": "ollama", "ref": CHAT_MODEL}})
    r = client.post("/v1/chat/completions", json={"model": "blind", "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": data_url(png())}}]}]})
    assert r.status_code == 400
