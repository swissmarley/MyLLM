"""Backup -> restore on another machine: stored paths are fixed and missing Ollama models come back."""

import json
import shutil
import tarfile
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from conftest import make_model
from myllm.app import create_app
from myllm.cli import main as cli
from myllm.config import Settings
from myllm.services import maintenance


def test_relocate(tmp_path):
    data = tmp_path / "new"
    (data / "jobs" / "3" / "output").mkdir(parents=True)
    assert maintenance.relocate("/old/place/data/jobs/3/output", data) == data / "jobs" / "3" / "output"
    assert maintenance.relocate("/old/place/data/jobs/9/output", data) is None
    assert maintenance.relocate("/nowhere/at/all", data) is None
    assert maintenance.relocate(None, data) is None
    # a backup made on another OS
    assert maintenance.relocate(r"C:\Users\me\MyLLM\data\jobs\3\output", data) == data / "jobs" / "3" / "output"


def test_local_paths_and_hub_ids():
    for path in ("/srv/myllm/data/jobs/1/output/merged", r"C:\MyLLM\data\jobs\1", "D:/models/x", r"\\nas\share\m"):
        assert maintenance.is_local_path(path), path
    for hub_id in ("Qwen/Qwen2.5-0.5B-Instruct", "gpt2", "./relative/folder"):
        assert not maintenance.is_local_path(hub_id), hub_id


def _populate(client, data_dir: Path):
    """A fine-tune served by Ollama (GGUF kept in a job folder), a transformers version and a dataset."""
    model = make_model(client, "bot", backend="ollama", ref="llama3.2:1b")
    db = client.app.state.platform.db
    out = data_dir / "jobs" / "7" / "output"
    (out / "merged").mkdir(parents=True)
    (out / "merged" / "config.json").write_text(json.dumps({"model_type": "llama"}))
    (out / "merged" / "model.safetensors").write_bytes(b"w")
    (out / "model-q8_0.gguf").write_bytes(b"GGUF-finetune")
    client.post(f"/api/models/{model['id']}/versions", json={"backend": "hf", "ref": str(out / "merged")})
    v3 = client.post(f"/api/models/{model['id']}/versions", json={"backend": "ollama", "ref": "myllm-bot:v3"}).json()
    db.update("versions", v3["id"], {"source": {"type": "fine-tune", "job_id": 7, "base_model": "x/llama"}})
    client.post(f"/api/models/{model['id']}/versions", json={"backend": "ollama", "ref": "myllm-bot:v4"})  # no weights
    client.post("/api/datasets/text", json={"name": "d", "kind": "train",
                                            "text": json.dumps({"prompt": "a", "completion": "b"})})
    return model


def test_backup_restore_roundtrip(tmp_path, fake_ollama, monkeypatch):
    old = Settings(data_dir=tmp_path / "old" / "data", admin_token="t", ollama_url="http://ollama.test",
                   gguf_type="none")
    with TestClient(create_app(old, ollama_transport=httpx.MockTransport(fake_ollama.handler))) as client:
        client.headers["Authorization"] = "Bearer t"
        _populate(client, old.data_dir)
        key = client.post("/api/keys", json={"name": "k"}).json()["key"]

    archive = tmp_path / "backup.tar.gz"
    monkeypatch.setenv("MYLLM_DATA_DIR", str(old.data_dir))
    assert cli(["backup", "--output", str(archive)]) == 0
    shutil.rmtree(tmp_path / "old")  # the old machine is gone

    new_data = tmp_path / "new" / "data"
    monkeypatch.setenv("MYLLM_DATA_DIR", str(new_data))
    assert cli(["restore", str(archive)]) == 0
    assert (new_data / "myllm.db").exists()
    assert cli(["restore", str(archive)]) == 1  # refuses to overwrite without --force

    fake_ollama.models.pop("llama3.2:1b")  # a fresh Ollama: no base model, no fine-tune
    new = Settings(data_dir=new_data, admin_token="t", ollama_url="http://ollama.test", gguf_type="none")
    with TestClient(create_app(new, ollama_transport=httpx.MockTransport(fake_ollama.handler))) as client:
        client.headers["Authorization"] = "Bearer t"
        assert client.app.state.maintenance["repaired_paths"] == 2  # the dataset file + the transformers version
        for _ in range(100):  # the Ollama resync runs in the background right after start-up
            state = client.get("/api/status").json()["maintenance"]["ollama_resync"]
            if state and "reimported" in state:
                break
            time.sleep(0.05)
        assert state["reimported"] == ["myllm-bot:v3"]  # from the GGUF kept in the job folder
        assert state["pulled"] == ["llama3.2:1b"]  # base models are downloaded again
        assert [f["ref"] for f in state["failed"]] == ["myllm-bot:v4"]  # its weights were never in the backup
        # running it again finds nothing left to do except the one it cannot fix
        again = client.post("/api/maintenance/resync-ollama").json()
        assert again["reimported"] == [] and again["pulled"] == [] and len(again["failed"]) == 1
        created = next(c for c in fake_ollama.created if c["model"] == "myllm-bot:v3")
        assert fake_ollama.blobs[created["files"]["model-q8_0.gguf"]] == b"GGUF-finetune"
        # stored paths now point into the new folder
        versions = client.get("/api/models").json()
        model_id = versions[0]["id"]
        hf = [v for v in client.get(f"/api/models/{model_id}").json()["versions"] if v["backend"] == "hf"][0]
        assert hf["ref"].startswith(str(new_data))
        assert client.get("/api/datasets/1").json()["preview"][0]["messages"][-1]["content"] == "b"
        # the old API key still works
        r = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"},
                        json={"model": "bot@3", "messages": [{"role": "user", "content": "hi"}]})
        assert r.status_code == 200, r.text


def test_restore_rejects_foreign_archives(tmp_path, monkeypatch):
    bad = tmp_path / "bad.tar.gz"
    with tarfile.open(bad, "w:gz") as tar:
        p = tmp_path / "x.txt"
        p.write_text("x")
        tar.add(p, arcname="something/x.txt")
    monkeypatch.setenv("MYLLM_DATA_DIR", str(tmp_path / "data"))
    assert cli(["restore", str(bad)]) == 1
    assert cli(["restore", str(tmp_path / "missing.tar.gz")]) == 1


def test_missing_dataset_file_is_a_clear_error(client):
    ds = client.post("/api/datasets/text", json={"name": "d", "kind": "train",
                                                 "text": json.dumps({"prompt": "a", "completion": "b"})}).json()
    Path(ds["path"]).unlink()
    r = client.get(f"/api/datasets/{ds['id']}")
    assert r.status_code == 404 and "missing" in r.json()["detail"]
    assert client.get(f"/api/datasets/{ds['id']}/download").status_code == 404
