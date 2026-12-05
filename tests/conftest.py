from __future__ import annotations

import hashlib
import json
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from myllm.app import create_app
from myllm.config import Settings


class FakeOllama:
    """Minimal in-memory imitation of the Ollama HTTP API."""

    def __init__(self):
        self.models = {"llama3.2:1b": {"name": "llama3.2:1b", "size": 1_300_000_000,
                                       "details": {"family": "llama", "parameter_size": "1.2B"}}}
        self.blobs: dict[str, bytes] = {}
        self.created: list[dict] = []
        self.chats: list[dict] = []
        self.version = "0.0.0-test"  # development builds report 0.0.0
        self.renderers: set[str] | None = None  # set -> chatting with a model of another renderer fails
        self.load_error: str | None = None  # set -> every chat fails with this error (model cannot be loaded)
        self.loaded: dict[str, int] = {}  # models in memory (/api/ps): name -> bytes on the GPU

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        body = json.loads(request.content) if request.content and request.method in ("POST", "DELETE") and \
            not path.startswith("/api/blobs") else {}
        if path == "/api/version":
            return httpx.Response(200, json={"version": self.version})
        if path == "/api/tags":
            return httpx.Response(200, json={"models": list(self.models.values())})
        if path == "/api/ps":
            return httpx.Response(200, json={"models": [{"name": n, "model": n, "size_vram": v}
                                                        for n, v in self.loaded.items()]})
        if path == "/api/generate" and body.get("keep_alive") == 0 and not body.get("prompt"):
            self.loaded.pop(body["model"], None)  # Ollama's way to unload a model
            return httpx.Response(200, json={"model": body["model"], "done": True, "done_reason": "unload"})
        if path == "/api/chat":
            self.chats.append(body)
            if body["model"] not in self.models:
                return httpx.Response(404, json={"error": f"model '{body['model']}' not found"})
            if self.load_error:
                return httpx.Response(500, json={"error": self.load_error})
            renderer = self.models[body["model"]].get("renderer")
            if self.renderers is not None and renderer and renderer not in self.renderers:
                # like Ollama 0.32.11: any renderer name is accepted on create, the chat then fails
                return httpx.Response(500, json={"error": f"unknown renderer \"{renderer}\""})
            if body.get("tools") and body["messages"][-1]["role"] != "tool":
                # a tool-capable model asked about something a tool can answer: call the first tool
                call = {"function": {"name": body["tools"][0]["function"]["name"], "arguments": {"city": "Paris"}}}
                msg = {"role": "assistant", "content": "", "tool_calls": [call]}
                end = {"done": True, "done_reason": "stop", "prompt_eval_count": 20, "eval_count": 8}
                if body.get("stream"):
                    lines = [json.dumps({"message": msg, "done": False}),
                             json.dumps({"message": {"role": "assistant", "content": ""}, **end})]
                    return httpx.Response(200, content="\n".join(lines).encode())
                return httpx.Response(200, json={"message": msg, **end})
            thinker = "think" in body["model"]
            if body.get("think") and not thinker:
                return httpx.Response(400, json={"error": f"\"{body['model']}\" does not support thinking"})
            last = body["messages"][-1]["content"]
            reply = f"ollama says: {last}"
            if thinker and body.get("think") is not False:
                thought = "hmm, let me think"
                if body.get("stream"):
                    lines = [json.dumps({"message": {"role": "assistant", "content": "", "thinking": t}, "done": False})
                             for t in ("hmm, ", "let me think")]
                    lines += [json.dumps({"message": {"role": "assistant", "content": reply}, "done": False}),
                              json.dumps({"message": {"role": "assistant", "content": ""}, "done": True,
                                          "done_reason": "stop", "prompt_eval_count": 5, "eval_count": 9})]
                    return httpx.Response(200, content="\n".join(lines).encode())
                return httpx.Response(200, json={"message": {"role": "assistant", "content": reply, "thinking": thought},
                                                 "done": True, "done_reason": "stop", "prompt_eval_count": 5,
                                                 "eval_count": 9})
            if body.get("stream"):
                words = reply.split(" ")
                lines = [json.dumps({"message": {"role": "assistant", "content": (" " if i else "") + w},
                                     "done": False}) for i, w in enumerate(words)]
                lines.append(json.dumps({"message": {"role": "assistant", "content": ""}, "done": True,
                                         "done_reason": "stop", "prompt_eval_count": 7, "eval_count": len(words)}))
                return httpx.Response(200, content="\n".join(lines).encode())
            return httpx.Response(200, json={"message": {"role": "assistant", "content": reply}, "done": True,
                                             "done_reason": "stop", "prompt_eval_count": 7, "eval_count": 3})
        if path == "/api/embed":
            return httpx.Response(200, json={"embeddings": [[0.1, 0.2] for _ in body["input"]]})
        if path.startswith("/api/blobs/"):
            digest = path.rsplit("/", 1)[1]
            if request.method == "HEAD":
                return httpx.Response(200 if digest in self.blobs else 404)
            data = request.content
            assert "sha256:" + hashlib.sha256(data).hexdigest() == digest
            self.blobs[digest] = data
            return httpx.Response(201)
        if path == "/api/create":
            for digest in (body.get("files") or {}).values():
                if digest not in self.blobs:
                    return httpx.Response(400, json={"error": f"missing blob {digest}"})
            self.created.append(body)
            self.models[body["model"]] = {"name": body["model"], "size": 1, "details": {},
                                          "renderer": body.get("renderer")}
            return httpx.Response(200, json={"status": "success"})
        if path == "/api/delete":
            self.models.pop(body["model"], None)
            return httpx.Response(200)
        if path == "/api/pull":
            self.models[body["model"]] = {"name": body["model"], "size": 10, "details": {}}
            lines = [{"status": "pulling manifest"}, {"status": "downloading", "total": 10, "completed": 10},
                     {"status": "success"}]
            return httpx.Response(200, content="\n".join(json.dumps(x) for x in lines).encode())
        return httpx.Response(404, json={"error": f"unhandled {request.method} {path}"})


@pytest.fixture
def fake_ollama():
    return FakeOllama()


@pytest.fixture
def settings(tmp_path):
    # GGUF conversion off by default so the suite never downloads llama.cpp; test_gguf.py turns it on with a fake.
    return Settings(data_dir=tmp_path / "data", admin_token="test-admin-token", ollama_url="http://ollama.test",
                    gguf_type="none")


@pytest.fixture
def client(settings, fake_ollama):
    app = create_app(settings, ollama_transport=httpx.MockTransport(fake_ollama.handler))
    with TestClient(app) as c:
        c.headers.update({"Authorization": "Bearer test-admin-token"})
        yield c


@pytest.fixture
def anon(client):
    """Same app, no credentials."""
    return TestClient(client.app)


def wait_for_job(client, job_id, timeout=120):
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] not in ("queued", "running"):
            return job
        time.sleep(0.2)
    raise AssertionError(f"job {job_id} did not finish: {job}")


def make_model(client, name="assistant", backend="echo", ref="demo", system_prompt="", **extra):
    r = client.post("/api/models", json={"name": name, "initial_version": {"backend": backend, "ref": ref,
                                                                           "system_prompt": system_prompt},
                                         **extra})
    assert r.status_code == 201, r.text
    return r.json()
