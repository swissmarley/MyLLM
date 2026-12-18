import importlib.util
import io
import json
import os
import subprocess
import sys
import tarfile
import time
import zipfile
from pathlib import Path

import pytest

from conftest import make_model, wait_for_job
from myllm.services import evals

HAS_TORCH = all(importlib.util.find_spec(m) for m in ("torch", "transformers", "peft", "tokenizers"))
needs_torch = pytest.mark.skipif(not HAS_TORCH, reason="needs torch, transformers, peft")


def jsonl(*rows):
    return "\n".join(json.dumps(r) for r in rows)


def upload(client, name, kind, text):
    r = client.post("/api/datasets/text", json={"name": name, "kind": kind, "text": text})
    assert r.status_code == 201, r.text
    return r.json()["id"]


# --------------------------------------------------------------------------- metrics

def test_metrics():
    assert evals.exact_match("Paris.", "paris") == 1.0
    assert evals.contains("It is Paris, France", "paris") == 1.0
    assert evals.token_f1("the cat sat", "the cat") == pytest.approx(0.8)
    assert evals.token_f1("", "x") == 0.0
    score, fails = evals.run_checks("Answer: 42", {"contains": ["42"], "not_contains": ["41"], "regex": r"\d+"})
    assert score == 1.0 and fails == []
    score, fails = evals.run_checks("nope", {"contains": ["42"], "max_chars": 2})
    assert score == 0.0 and len(fails) == 2
    assert evals.parse_judge_score("Score: 8/10") == 0.8
    assert evals.parse_judge_score("none") is None
    item = evals.score_item("paris", {"expected": "Paris", "checks": {"contains": ["paris"]}})
    assert item["score"] == 1.0
    assert evals.score_item("x", {"expected": "y"}, judge_score=0.5)["score"] == 0.5


# --------------------------------------------------------------------------- evaluation jobs

def test_eval_job_compares_versions(client):
    model = make_model(client, "bot", ref="demo")
    client.post(f"/api/models/{model['id']}/versions", json={"backend": "echo", "ref": "other"})
    ds_id = upload(client, "qa", "eval", jsonl(
        {"prompt": "paris", "expected": "[demo] paris"},
        {"prompt": "rome", "expected": "[demo] rome", "checks": {"contains": ["demo"]}},
        {"prompt": "berlin", "checks": {"not_contains": ["other"]}},
    ))
    r = client.post("/api/jobs/eval", json={"dataset_id": ds_id, "models": ["bot@1", "bot@2"]})
    assert r.status_code == 201, r.text
    job = wait_for_job(client, r.json()["id"])
    assert job["status"] == "succeeded", job
    summary = job["result"]["models"]
    assert summary["bot@1"]["score"] == 1.0
    assert summary["bot@2"]["score"] < summary["bot@1"]["score"]
    assert summary["bot@1"]["items"] == 3
    results = client.get(f"/api/jobs/{job['id']}/results?model=bot@2").json()
    assert len(results) == 3 and results[2]["check_failures"]

    # judge model path (echo judge never emits a number -> no judge score, falls back to references)
    r = client.post("/api/jobs/eval", json={"dataset_id": ds_id, "models": ["bot@1"], "judge_model": "echo:judge",
                                            "max_items": 1})
    job = wait_for_job(client, r.json()["id"])
    assert job["status"] == "succeeded" and job["result"]["items"] == 1


def test_eval_caps_answers_unless_the_version_has_its_own_limit(client):
    """A fresh fine-tune that never stops talking must not keep the GPU busy for minutes per question."""
    model = make_model(client, "talker", ref="demo")
    r = client.post(f"/api/models/{model['id']}/versions",
                    json={"backend": "echo", "ref": "short", "params": {"max_tokens": 3}})
    assert r.status_code == 201, r.text
    words = " ".join(f"w{i}" for i in range(700))
    ds_id = upload(client, "long", "eval", jsonl({"prompt": words, "checks": {"contains": ["w1"]}}))
    r = client.post("/api/jobs/eval", json={"dataset_id": ds_id, "models": ["talker@1", "talker@2"]})
    job = wait_for_job(client, r.json()["id"])
    assert job["status"] == "succeeded", job
    capped = client.get(f"/api/jobs/{job['id']}/results?model=talker@1").json()[0]["output"]
    own = client.get(f"/api/jobs/{job['id']}/results?model=talker@2").json()[0]["output"]
    assert len(capped.split()) == 512  # the evaluation's cap
    assert len(own.split()) == 3  # the version's own limit wins


def test_eval_validation(client):
    make_model(client, "bot")
    train_id = upload(client, "t", "train", jsonl({"prompt": "a", "completion": "b"}))
    assert client.post("/api/jobs/eval", json={"dataset_id": train_id, "models": ["bot"]}).status_code == 400
    eval_id = upload(client, "e", "eval", jsonl({"prompt": "a", "expected": "b"}))
    assert client.post("/api/jobs/eval", json={"dataset_id": eval_id, "models": ["missing"]}).status_code == 404


def test_promotion_rule(client):
    runner = client.app.state.runner
    model = make_model(client, "bot")
    v2 = client.post(f"/api/models/{model['id']}/versions", json={"backend": "echo", "ref": "b"}).json()
    promote = {"model_id": model["id"], "candidate_version_id": v2["id"], "candidate": "bot@2", "baseline": "bot@1"}
    out = runner._maybe_promote(promote, {"bot@2": {"score": 0.4}, "bot@1": {"score": 0.5}})
    assert out["promoted"] is False
    out = runner._maybe_promote(promote, {"bot@2": {"score": 0.6}, "bot@1": {"score": 0.5}})
    assert out["promoted"] is True
    assert client.get(f"/api/models/{model['id']}").json()["prod_version_id"] == v2["id"]


# --------------------------------------------------------------------------- imports

def _tar(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def test_import_archive_into_ollama(client, fake_ollama):
    model = make_model(client, "bot", backend="ollama", ref="llama3.2:1b", system_prompt="keep me")
    archive = _tar({
        "output/merged/config.json": b"{}",
        "output/merged/model.safetensors": b"weights",
        "output/merged/tokenizer.json": b"{}",
        "output/merged/myllm_meta.json": json.dumps({"base_model": "Qwen/x", "metrics": {"final_loss": 1.0}}).encode(),
        "output/adapter/adapter_config.json": b"{}",
        "train.log": b"log",
    })
    r = client.post(f"/api/models/{model['id']}/import", data={"target": "ollama", "promote": "true"},
                    files={"file": ("myllm-artifacts.tar.gz", archive, "application/gzip")})
    assert r.status_code == 202, r.text
    job = wait_for_job(client, r.json()["id"])
    assert job["status"] == "succeeded", job
    assert job["result"]["ref"] == "myllm-bot:v2"
    created = fake_ollama.created[-1]
    assert created["model"] == "myllm-bot:v2"
    assert set(created["files"]) == {"config.json", "model.safetensors", "tokenizer.json"}
    detail = client.get(f"/api/models/{model['id']}").json()
    assert detail["prod_version_id"] == job["result"]["version_id"]
    assert detail["versions"][0]["system_prompt"] == "keep me"
    assert detail["versions"][0]["source"]["base_model"] == "Qwen/x"
    # the new version is servable right away
    r = client.post("/v1/chat/completions", json={"model": "bot", "messages": [{"role": "user", "content": "hey"}]})
    assert r.json()["choices"][0]["message"]["content"] == "ollama says: hey"
    # deleting the version removes the Ollama model MyLLM created
    client.delete(f"/api/versions/{job['result']['version_id']}")
    assert "myllm-bot:v2" not in fake_ollama.models


def test_import_gguf(client, fake_ollama):
    model = make_model(client, "bot")
    r = client.post(f"/api/models/{model['id']}/import",
                    files={"file": ("model.Q4_K_M.gguf", b"GGUF....", "application/octet-stream")})
    job = wait_for_job(client, r.json()["id"])
    assert job["status"] == "succeeded", job
    assert list(fake_ollama.created[-1]["files"]) == ["model.Q4_K_M.gguf"]


def test_import_rejects_bad_archives(client):
    model = make_model(client, "bot")
    evil = _tar({"../../evil.txt": b"x"})
    r = client.post(f"/api/models/{model['id']}/import", files={"file": ("x.tar.gz", evil, "application/gzip")})
    job = wait_for_job(client, r.json()["id"])
    assert job["status"] == "failed" and "Unsafe" in job["error"]
    empty = _tar({"readme.txt": b"nothing"})
    r = client.post(f"/api/models/{model['id']}/import", files={"file": ("y.tar.gz", empty, "application/gzip")})
    assert wait_for_job(client, r.json()["id"])["status"] == "failed"
    assert client.post(f"/api/models/{model['id']}/import",
                       files={"file": ("x.exe", b"x", "application/octet-stream")}).status_code == 400


# --------------------------------------------------------------------------- training (real, on a tiny model)

@pytest.fixture(scope="session")
def tiny_model(tmp_path_factory):
    if not HAS_TORCH:
        pytest.skip("needs torch")
    from tiny_model import build_tiny_model

    return build_tiny_model(tmp_path_factory.mktemp("tiny") / "model")


TRAIN_ROWS = jsonl(*([
    {"messages": [{"role": "user", "content": "hello how are you"}, {"role": "assistant", "content": "i am fine thank you"}]},
    {"prompt": "what is the capital of france", "completion": "paris is the capital"},
] * 10))


def _train_body(model_id, dataset_id, base, **extra):
    return {"model_id": model_id, "base_model": str(base), "dataset_id": dataset_id, "epochs": 1, "batch_size": 4,
            "grad_accum": 1, "learning_rate": 0.005, "lora_r": 4, "lora_alpha": 8, "max_seq_len": 64, **extra}


@pytest.mark.slow
@needs_torch
def test_finetune_deploys_to_ollama(client, fake_ollama, tiny_model):
    model = make_model(client, "bot", backend="ollama", ref="llama3.2:1b")
    ds_id = upload(client, "chat", "train", TRAIN_ROWS)
    r = client.post("/api/jobs/train", json=_train_body(model["id"], ds_id, tiny_model, target="ollama"))
    assert r.status_code == 201, r.text
    job = wait_for_job(client, r.json()["id"], timeout=300)
    assert job["status"] == "succeeded", (job, client.get(f"/api/jobs/{job['id']}/logs").text)
    assert job["metrics"]["history"] and job["metrics"]["loss"] is not None
    assert job["result"]["ref"] == "myllm-bot:v2" and job["result"]["backend"] == "ollama"
    files = set(fake_ollama.created[-1]["files"])
    assert {"config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"} <= files
    assert "myllm_meta.json" not in files
    logs = client.get(f"/api/jobs/{job['id']}/logs").text
    assert "Trainable parameters" in logs
    # not auto-promoted: v1 stays in production
    assert client.get(f"/api/models/{model['id']}").json()["prod_version_id"] == model["prod_version_id"]


@pytest.mark.slow
@needs_torch
def test_finetune_hf_target_with_eval_and_autopromote(client, tiny_model):
    model = make_model(client, "bot", ref="demo")  # echo backend baseline answers "[demo] <prompt>"
    ds_id = upload(client, "chat", "train", TRAIN_ROWS)
    eval_id = upload(client, "qa", "eval", jsonl({"prompt": "hello", "expected": "[demo] hello"}))
    r = client.post("/api/jobs/train", json=_train_body(model["id"], ds_id, tiny_model, target="hf",
                                                         eval_dataset_id=eval_id, auto_promote=True,
                                                         system_prompt="tuned", params={"max_tokens": 5}))
    job = wait_for_job(client, r.json()["id"], timeout=300)
    assert job["status"] == "succeeded", (job, client.get(f"/api/jobs/{job['id']}/logs").text)
    assert job["result"]["backend"] == "hf"
    eval_job = wait_for_job(client, job["result"]["eval_job_id"], timeout=300)
    assert eval_job["status"] == "succeeded", eval_job
    # a random tiny model cannot beat the echo baseline -> not promoted
    assert eval_job["result"]["promotion"]["promoted"] is False
    # but the new version is directly servable through the OpenAI API
    r = client.post("/v1/chat/completions", json={"model": "bot@2", "messages": [{"role": "user", "content": "hello"}]})
    assert r.status_code == 200, r.text
    assert r.json()["usage"]["completion_tokens"] <= 5
    assert r.headers["x-myllm-model-version"] == "bot@v2"


@pytest.mark.slow
@needs_torch
def test_finetune_deploys_lora_to_vllm(client, fake_vllm, tiny_model, settings):
    """A LoRA fine-tune goes to a vLLM service as an adapter, without merging, and is served on top of its base."""
    assert client.post("/api/services", json={"name": "gpu", "base_url": "http://gpu.test:8000"}).status_code == 201
    model = make_model(client, "bot")
    ds_id = upload(client, "chat", "train", TRAIN_ROWS)
    r = client.post("/api/jobs/train", json=_train_body(model["id"], ds_id, tiny_model, target="gpu"))
    assert r.status_code == 201, r.text
    job = wait_for_job(client, r.json()["id"], timeout=300)
    assert job["status"] == "succeeded", (job, client.get(f"/api/jobs/{job['id']}/logs").text)
    assert (job["result"]["backend"], job["result"]["ref"]) == ("gpu", "myllm-bot-v2")
    # the fake server runs Qwen 4, not the tiny model the adapter was trained on
    assert "runs Qwen/Qwen4-35B-A3B, not" in job["result"]["warning"]
    adapter = settings.models_dir / "bot" / "v2-adapter"
    assert fake_vllm.adapters == {"myllm-bot-v2": str(adapter)}
    assert (adapter / "adapter_config.json").exists() and (adapter / "adapter_model.safetensors").exists()
    assert json.loads((adapter / "adapter_config.json").read_text())["r"] == 4
    assert not (settings.jobs_dir / str(job["id"]) / "output" / "merged").exists()  # no merge for a service
    r = client.post("/v1/chat/completions", json={"model": "bot@2", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200 and r.json()["choices"][0]["message"]["content"] == "myllm-bot-v2 says: hi"


@pytest.mark.slow
@needs_torch
def test_cancel_training(client, tiny_model):
    model = make_model(client, "bot")
    ds_id = upload(client, "chat", "train", TRAIN_ROWS)
    job_id = client.post("/api/jobs/train", json=_train_body(model["id"], ds_id, tiny_model, max_steps=100000)).json()["id"]
    deadline = time.time() + 120
    while time.time() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] == "running" and (job["metrics"] or {}).get("history"):
            break
        time.sleep(0.2)
    client.post(f"/api/jobs/{job_id}/cancel")
    assert wait_for_job(client, job_id)["status"] == "cancelled"
    retry = client.post(f"/api/jobs/{job_id}/retry").json()
    client.post(f"/api/jobs/{retry['id']}/cancel")
    wait_for_job(client, retry["id"])
    assert client.delete(f"/api/jobs/{job_id}").status_code == 204


@pytest.mark.slow
@needs_torch
def test_remote_bundle_roundtrip(client, fake_ollama, tiny_model, tmp_path):
    """Download a bundle, run it like a remote GPU would, import the artifacts back."""
    model = make_model(client, "bot")
    ds_id = upload(client, "chat", "train", TRAIN_ROWS)
    r = client.post("/api/jobs/train/bundle", json=_train_body(model["id"], ds_id, tiny_model))
    assert r.status_code == 200 and r.headers["content-type"] == "application/zip"
    work = tmp_path / "remote"
    with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
        assert {"train.py", "config.json", "dataset.jsonl", "run.sh", "README.txt", "requirements.txt"} <= set(zf.namelist())
        zf.extractall(work)
    cfg = json.loads((work / "config.json").read_text())
    assert cfg["dataset_path"] == "dataset.jsonl" and cfg["output_dir"] == "output"
    proc = subprocess.run([sys.executable, "train.py", "--config", "config.json", "--archive"], cwd=work,
                          capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    archive = work / "myllm-artifacts.tar.gz"
    with tarfile.open(archive) as tar:
        names = tar.getnames()
    assert "output/merged/model.safetensors" in names and "output/adapter/adapter_config.json" in names
    assert "output/metrics.json" in names
    r = client.post(f"/api/models/{model['id']}/import", files={"file": (archive.name, archive.read_bytes(), "application/gzip")})
    job = wait_for_job(client, r.json()["id"])
    assert job["status"] == "succeeded", job
    version = client.get(f"/api/models/{model['id']}").json()["versions"][0]
    assert version["source"]["base_model"] == str(tiny_model)
    assert (version["backend"], version["ref"]) == ("ollama", "myllm-bot:v2")
    assert Path(job["config"]["upload_path"]).exists() is False  # upload cleaned up after extraction


def test_trainer_watchdog_exits_when_parent_is_gone(tmp_path):
    """The trainer stops by itself when the server that launched it disappears (no orphan on the GPU)."""
    script = Path(__file__).resolve().parent.parent / "myllm" / "training" / "train.py"
    trainer = ("import sys, time; sys.path.insert(0, %r); import train; train.start_parent_watchdog(); "
               "time.sleep(60)" % str(script.parent))
    log = tmp_path / "trainer.err"
    # a stand-in for the server: starts the "trainer" with its own process id, then exits at once
    server = ("import os, subprocess, sys; "
              "subprocess.Popen([sys.executable, '-c', %r], stderr=open(%r, 'w'), "
              "env={**os.environ, 'MYLLM_PARENT_PID': str(os.getpid())})" % (trainer, str(log)))
    subprocess.run([sys.executable, "-c", server], timeout=30, check=True)
    deadline = time.time() + 20
    while time.time() < deadline and "server went away" not in (log.read_text() if log.exists() else ""):
        time.sleep(0.2)
    assert "server went away" in log.read_text()


def test_trainer_watchdog_off_without_a_parent_id(tmp_path):
    script = Path(__file__).resolve().parent.parent / "myllm" / "training" / "train.py"
    code = ("import sys, time; sys.path.insert(0, %r); import train; train.start_parent_watchdog(); "
            "time.sleep(3); print('still running')" % str(script.parent))
    env = {k: v for k, v in os.environ.items() if k != "MYLLM_PARENT_PID"}
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0 and "still running" in proc.stdout


def test_training_on_a_gpu_first_unloads_ollama_models(client, settings, fake_ollama, monkeypatch):
    """A model that Ollama keeps on a small GPU (8 GB) would leave the training without memory."""
    import asyncio

    from myllm.services import system

    runner = client.app.state.runner
    fake_ollama.loaded = {"big:latest": 5_000_000_000, "on-cpu:latest": 0}
    env = {"cuda": False, "mps": False}

    async def training_environment(python, refresh=False):
        return env

    monkeypatch.setattr(system, "training_environment", training_environment)
    assert asyncio.run(runner._free_gpu_for_training()) == []  # training on the CPU: chats keep their models
    env["cuda"] = True
    assert asyncio.run(runner._free_gpu_for_training()) == ["big:latest"]
    assert fake_ollama.loaded == {"on-cpu:latest": 0}
    fake_ollama.loaded["big:latest"] = 1
    settings.free_gpu_for_training = False  # e.g. Ollama runs on another machine
    assert asyncio.run(runner._free_gpu_for_training()) == []


def test_model_names_that_windows_cannot_store_are_refused(client):
    for name in ("con", "nul", "com1", "lpt9.v2", "aux.backup", "bot."):
        r = client.post("/api/models", json={"name": name})
        assert r.status_code == 400 and "Windows" in r.text, (name, r.text)
    assert client.post("/api/models", json={"name": "console"}).status_code == 201


@pytest.mark.slow
@needs_torch
def test_server_stop_marks_running_training_as_interrupted(settings, fake_ollama, tiny_model):
    import sqlite3

    import httpx
    from fastapi.testclient import TestClient

    from myllm.app import create_app

    with TestClient(create_app(settings, ollama_transport=httpx.MockTransport(fake_ollama.handler))) as client:
        client.headers["Authorization"] = "Bearer test-admin-token"
        model = make_model(client, "bot")
        ds_id = upload(client, "chat", "train", TRAIN_ROWS)
        job_id = client.post("/api/jobs/train", json=_train_body(model["id"], ds_id, tiny_model,
                                                                  max_steps=100000)).json()["id"]
        deadline = time.time() + 120
        while time.time() < deadline:
            job = client.get(f"/api/jobs/{job_id}").json()
            if job["status"] == "running" and (job["metrics"] or {}).get("history"):
                break
            time.sleep(0.2)
    # leaving the block shuts the server down
    row = sqlite3.connect(settings.db_path).execute("SELECT status, error FROM jobs WHERE id = ?", [job_id]).fetchone()
    assert row == ("failed", "Interrupted because the server was stopped - use Retry")


def test_judge_prompt_and_score_parsing():
    prompt = evals.judge_messages("user: 12 x 7?", "84", "84")[0]["content"]
    assert "a short answer that is correct gets 10" in prompt and "different fact than the REFERENCE" in prompt
    assert "REFERENCE" not in evals.judge_messages("q", "a", None)[0]["content"]
    assert evals.parse_judge_score("Score: 10") == 1.0
    assert evals.parse_judge_score("The answer has 3 mistakes.\nScore: 4") == 0.4  # the score line wins
    assert evals.parse_judge_score("**Score:** 7") == 0.7
    assert evals.parse_judge_score("8") == 0.8 and evals.parse_judge_score("no idea") is None


# A chat template that thinks by default, like Qwen3.8's: a "think carefully" system message and an open <think> block.
THINKING_TEMPLATE = (
    "{%- set thinking = enable_thinking is undefined or enable_thinking %}"
    "{%- if thinking %}{{- '<|im_start|>system\\nThink carefully.<|im_end|>\\n' }}{%- endif %}"
    "{%- for message in messages %}"
    "{%- if message.role == 'assistant' %}"
    "{{- '<|im_start|>assistant\\n<think>\\n' + (message.reasoning_content if message.reasoning_content is defined"
    " else '') + '\\n</think>\\n\\n' + message.content + '<|im_end|>\\n' }}"
    "{%- else %}{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}{%- endif %}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}"
    "{{- '<think>\\n' if thinking else '<think>\\n\\n</think>\\n\\n' }}{%- endif %}"
)


def test_answers_without_reasoning_are_trained_with_thinking_off(tiny_model):
    from transformers import AutoTokenizer

    from myllm.training import train

    tok = AutoTokenizer.from_pretrained(tiny_model)
    plain_template = tok.chat_template
    tok.chat_template = THINKING_TEMPLATE
    question = {"role": "user", "content": "what is the capital of france"}

    def trained_on(ex):
        return tok.decode([i for i, label in zip(ex["input_ids"], ex["labels"]) if label != -100])

    # no reasoning: formatted as it is asked for when served with think=false, the loss only on the answer
    row = [question, {"role": "assistant", "content": "paris is the capital"}]
    ex = train.build_example(tok, row, 256, False)
    assert "Think carefully" not in tok.decode(ex["input_ids"])
    assert trained_on(ex) == "paris is the capital<|im_end|>\n"
    prompt = train.render(tok, [question], add_generation_prompt=True, think=train.thinking_mode(row))
    assert prompt.endswith("<think>\n\n</think>\n\n") and tok.decode(ex["input_ids"]).startswith(prompt)

    # reasoning of its own: the template's default (thinking on), and the loss on the reasoning too
    row = [question, {"role": "assistant", "content": "paris is the capital", "reasoning_content": "it is paris"}]
    ex = train.build_example(tok, row, 256, False)
    assert "Think carefully" in tok.decode(ex["input_ids"])
    assert trained_on(ex) == "it is paris\n</think>\n\nparis is the capital<|im_end|>\n"

    # templates that know nothing about thinking are unchanged
    tok.chat_template = plain_template
    row = [question, {"role": "assistant", "content": "paris is the capital"}]
    assert train.render(tok, row, False, think=False) == tok.apply_chat_template(row, tokenize=False)


@needs_torch
def test_parameter_count_includes_4bit_weights():
    import torch

    from myllm.training import train

    class Peft4bit(torch.nn.Linear):  # PEFT counts the two 4-bit weights packed in each byte
        def get_nb_trainable_parameters(self):
            return 10, 2_000

    assert train.count_parameters(Peft4bit(4, 4)) == (10, 2_000)
    plain = torch.nn.Linear(4, 4)
    plain.bias.requires_grad_(False)
    assert train.count_parameters(plain) == (16, 20)


# --------------------------------------------------------------------------- loss in chunks (large vocabularies)

def _lora(model):
    import torch
    from peft import LoraConfig, get_peft_model

    model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules="all-linear", task_type="CAUSAL_LM"))
    for name, p in model.named_parameters():  # LoRA's B starts at zero: give the adapter a say in the gradients
        if "lora_B" in name:
            torch.nn.init.normal_(p, std=0.02)
    return model.train()


def _batch(vocab: int):
    import torch

    torch.manual_seed(0)
    ids = torch.randint(5, vocab, (2, 40))
    labels = ids.clone()
    labels[:, :12] = -100  # the prompt
    labels[1, 30:] = -100  # padding
    mask = torch.ones_like(ids)
    mask[1, 30:] = 0
    return {"input_ids": ids, "attention_mask": mask, "labels": labels}


def _loss_and_grads(model, loss_fn, batch):
    model.zero_grad(set_to_none=True)
    loss = loss_fn(batch)
    loss.backward()
    return loss.item(), {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


def _tiny_config_model(kind: str):
    import torch
    from transformers import CohereConfig, CohereForCausalLM, Gemma2Config, Gemma2ForCausalLM

    torch.manual_seed(0)
    shape = {"vocab_size": 500, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
             "num_attention_heads": 2, "num_key_value_heads": 1}
    if kind == "gemma2":  # large logits and a strong soft cap, so that leaving the cap out would change the loss
        model = Gemma2ForCausalLM(Gemma2Config(**shape, head_dim=16, final_logit_softcapping=0.5,
                                               attn_implementation="eager"))
        torch.nn.init.normal_(model.get_output_embeddings().weight, std=1.0)
        return model
    return CohereForCausalLM(CohereConfig(**shape, logit_scale=0.0625))


@needs_torch
@pytest.mark.parametrize("arch", ["llama", "gemma2"])
def test_loss_in_chunks_matches_the_models_own(arch, tiny_model, capsys):
    """Qwen3.5/3.8 (248K tokens) and Gemma 4 (262K) need ~1 GB of fp32 logits per 1024-token row: the chunked loss
    gives the same loss and gradients without them (measured: same for the real Gemma 4 and Qwen3.8 layouts too)."""
    import torch
    from transformers import AutoModelForCausalLM

    from myllm.training import train

    if arch == "llama":
        model = AutoModelForCausalLM.from_pretrained(tiny_model, dtype=torch.float32)
    else:
        model = _tiny_config_model(arch)
    model = _lora(model)
    batch = _batch(300)
    own, own_grads = _loss_and_grads(model, lambda b: model(**b).loss, batch)
    loss_fn = train.make_loss(model, {"chunked_loss": 7, "batch_size": 2, "max_seq_len": 40}, torch.device("cpu"),
                              torch)
    assert "Loss computed in chunks of 7 tokens" in capsys.readouterr().out
    loss, grads = _loss_and_grads(model, loss_fn, batch)
    assert loss == pytest.approx(own, rel=1e-5)
    assert grads.keys() == own_grads.keys() and any(g.abs().sum() > 0 for g in grads.values())
    for name, grad in grads.items():
        assert torch.allclose(grad, own_grads[name], rtol=1e-4, atol=1e-8), name
    with torch.no_grad():  # validation
        assert loss_fn(batch).item() == pytest.approx(own, rel=1e-5)
    if arch == "gemma2":  # the chunks apply Gemma's soft cap: without it the loss would be another
        config = model.get_base_model().config
        config.final_logit_softcapping = None
        assert abs(model(**batch).loss.item() - own) > 0.1
        config.final_logit_softcapping = 0.5


@needs_torch
def test_loss_in_chunks_only_when_it_is_needed_and_safe(tiny_model, capsys):
    import torch
    from transformers import AutoModelForCausalLM

    from myllm.training import train

    cpu = torch.device("cpu")
    llama = AutoModelForCausalLM.from_pretrained(tiny_model, dtype=torch.float32)
    cfg = {"batch_size": 2, "max_seq_len": 40}
    # "auto": a 400-token vocabulary's logits are tiny next to the memory -> the model's own loss
    for setting in ("auto", False, "off"):
        loss_fn = train.make_loss(llama, {**cfg, "chunked_loss": setting}, cpu, torch)
        assert loss_fn(_batch(300)).item() == pytest.approx(llama(**_batch(300)).loss.item())
    assert "Loss computed in chunks" not in capsys.readouterr().out
    # Cohere scales its logits: not replicated in chunks, so its own loss even when chunks are asked for
    cohere = _tiny_config_model("cohere")
    loss_fn = train.make_loss(cohere, {**cfg, "chunked_loss": 7}, cpu, torch)
    assert loss_fn(_batch(300)).item() == pytest.approx(cohere(**_batch(300)).loss.item())
    assert "Loss computed in chunks" not in capsys.readouterr().out


@needs_torch
def test_loss_in_chunks_on_auto_counts_the_gpu_memory_the_process_may_use(tiny_model, capsys):
    """On a GPU, "auto" weighs the logits against the memory the trainer may use: the card's, or the share it is
    limited to. PyTorch wants the GPU's number to tell that share (torch.device("cuda") alone is refused: a GPU run
    failed on it), so the stub card below refuses it too."""
    import torch
    from transformers import AutoModelForCausalLM

    from myllm.training import train

    class Cuda:  # an 8 GiB card, with PyTorch's rules for device arguments
        fraction = 1.0

        def current_device(self):
            return 0

        def get_device_properties(self, device):
            return type("Properties", (), {"total_memory": 8 << 30})()

        def get_per_process_memory_fraction(self, device=None):
            if isinstance(device, torch.device) and device.index is None:
                raise ValueError(f"Expected a torch.device with a specified index or an integer, but got:{device}")
            return self.fraction

    class Torch:  # torch, with that card
        cuda = Cuda()

        def __getattr__(self, name):
            return getattr(torch, name)

    stub = Torch()
    llama = AutoModelForCausalLM.from_pretrained(tiny_model, dtype=torch.float32)
    cfg = {"batch_size": 1, "max_seq_len": 190_000}  # 0.3 GB of logits: under 5% of 8 GiB, over 5% of 4 GiB
    train.make_loss(llama, cfg, torch.device("cuda"), stub)
    assert "Loss computed in chunks" not in capsys.readouterr().out
    stub.cuda.fraction = 0.5  # the trainer may use half of the card
    train.make_loss(llama, cfg, torch.device("cuda"), stub)
    assert "Loss computed in chunks" in capsys.readouterr().out
    stub.cuda.get_device_properties = None  # an estimate that fails never stops the training: the model's own loss
    assert train.gpu_memory_bytes(torch.device("cuda"), stub) is None


def test_chunked_loss_setting_reaches_the_trainer(client):
    model = make_model(client, "bot")
    ds_id = upload(client, "chat", "train", TRAIN_ROWS)
    for value in ("auto", False):
        r = client.post("/api/jobs/train/bundle", json=_train_body(model["id"], ds_id, "some/base", chunked_loss=value))
        assert r.status_code == 200, r.text
        with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
            assert json.loads(zf.read("config.json"))["chunked_loss"] == value
    r = client.post("/api/jobs/train/bundle", json=_train_body(model["id"], ds_id, "some/base", chunked_loss="x"))
    assert r.status_code == 422


@pytest.mark.slow
@needs_torch
def test_training_with_the_loss_in_chunks(tiny_model, tmp_path):
    """The whole trainer (accumulation, validation, saving) with the loss forced into chunks."""
    script = Path(__file__).resolve().parent.parent / "myllm" / "training" / "train.py"
    rows = [json.loads(line) for line in TRAIN_ROWS.splitlines()]
    data = tmp_path / "data.jsonl"
    data.write_text("\n".join(json.dumps(r if "messages" in r else {"messages": [
        {"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": r["completion"]}]}) for r in rows))
    cfg = {"base_model": str(tiny_model), "dataset_path": str(data), "output_dir": str(tmp_path / "out"),
           "epochs": 2, "batch_size": 4, "grad_accum": 2, "max_seq_len": 64, "lora_r": 4, "lora_alpha": 8,
           "learning_rate": 0.005, "val_split": 0.2, "merge": False, "chunked_loss": 16}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    proc = subprocess.run([sys.executable, str(script), "--config", str(tmp_path / "config.json")],
                          capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "Loss computed in chunks of 16 tokens" in proc.stdout
    saved = json.loads((tmp_path / "out" / "metrics.json").read_text())
    assert saved["metrics"]["final_loss"] is not None and saved["metrics"]["best_val_loss"] is not None
    assert saved["history"][-1]["loss"] < saved["history"][0]["loss"]
