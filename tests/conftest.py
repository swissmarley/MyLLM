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


class FakeOpenAIServer:
    """An OpenAI-compatible inference server that behaves like vLLM (any host; tests use http://gpu.test:8000)."""

    def __init__(self, owned_by: str = "vllm"):
        self.owned_by = owned_by
        self.models = ["Qwen/Qwen4-35B-A3B"]
        self.requests: list[dict] = []
        self.adapters: dict[str, str] = {}  # LoRA adapters loaded at runtime: name -> path
        self.down = False
        self.api_key: str | None = None  # set -> requests without this bearer token get a 401
        self.refuse_lora: str | None = None  # set -> loading an adapter fails with this message (like vLLM's 400)
        # set -> other reasoning efforts are refused, like vLLM does for Qwen 4 without --reasoning-effort-map
        self.efforts: tuple[str, ...] | None = None

    @property
    def chats(self) -> list[dict]:
        return [r["body"] for r in self.requests if r["path"].endswith("/chat/completions")]

    def handler(self, request: httpx.Request) -> httpx.Response:
        if self.down:
            raise httpx.ConnectError("Connection refused", request=request)
        path = request.url.path
        body = json.loads(request.content) if request.content else {}
        self.requests.append({"url": str(request.url), "path": path, "body": body,
                              "auth": request.headers.get("authorization")})
        if self.api_key and request.headers.get("authorization") != f"Bearer {self.api_key}":
            return httpx.Response(401, json={"error": {"message": "Invalid API key", "type": "AuthenticationError",
                                                       "code": 401}})
        if path == "/v1/models":
            data = [{"id": m, "object": "model", "owned_by": self.owned_by, "max_model_len": 32768} for m in self.models]
            data += [{"id": n, "object": "model", "owned_by": self.owned_by, "parent": self.models[0], "root": p}
                     for n, p in self.adapters.items()]
            return httpx.Response(200, json={"object": "list", "data": data})
        if path == "/v1/load_lora_adapter":
            if self.refuse_lora:
                return httpx.Response(400, json={"error": {"message": self.refuse_lora, "code": 400}})
            if body["lora_name"] in self.adapters:
                return httpx.Response(400, json={"error": {"message": f"The lora adapter '{body['lora_name']}' has "
                                                                      f"already been loaded.", "code": 400}})
            self.adapters[body["lora_name"]] = body["lora_path"]
            return httpx.Response(200, text=f"Success: LoRA adapter '{body['lora_name']}' added successfully.")
        if path == "/v1/unload_lora_adapter":
            if self.adapters.pop(body["lora_name"], None) is None:
                return httpx.Response(404, json={"error": {"message": "not found", "code": 404}})
            return httpx.Response(200, text="Success")
        if path == "/v1/embeddings":
            inputs = body["input"] if isinstance(body["input"], list) else [body["input"]]
            return httpx.Response(200, json={"object": "list", "data": [
                {"object": "embedding", "index": i, "embedding": [0.5, float(len(t))]} for i, t in enumerate(inputs)]})
        if path == "/v1/chat/completions":
            return self._chat(body)
        return httpx.Response(404, json={"error": {"message": f"unhandled {request.method} {path}", "code": 404}})

    def _chat(self, body: dict) -> httpx.Response:
        model = body["model"]
        if model not in self.models and model not in self.adapters:
            return httpx.Response(404, json={"error": {"message": f"The model `{model}` does not exist.",
                                                       "type": "NotFoundError", "code": 404}})
        effort = body.get("reasoning_effort")
        if self.efforts and effort and {"none": "off"}.get(effort, effort) not in self.efforts:
            known = ", ".join(repr(e) for e in self.efforts)
            return httpx.Response(400, json={"error": {"message": f"unsupported reasoning_effort value: {effort!r}, "
                                                                  f"expected one of ({known})",
                                                       "type": "BadRequestError", "code": 400}})
        last = body["messages"][-1]
        content = last.get("content") or ""
        if isinstance(content, list):
            images = sum(1 for p in content if p.get("type") == "image_url")
            content = " ".join(p["text"] for p in content if p.get("type") == "text") + f" [{images} image(s)]"
        thinking = (body.get("chat_template_kwargs") or {}).get("enable_thinking", True) and \
            body.get("reasoning_effort") != "none"
        reasoning = "thinking about it" if thinking and "Qwen4" in model else ""
        reply = f"{model} says: {content}"
        usage = {"prompt_tokens": 11, "completion_tokens": 4, "total_tokens": 15}
        call = None
        if body.get("tools") and last["role"] != "tool":
            call = {"id": "chatcmpl-tool-1", "type": "function",
                    "function": {"name": body["tools"][0]["function"]["name"], "arguments": '{"city": "Paris"}'}}
        if not body.get("stream"):
            message = {"role": "assistant", "content": None if call else reply,
                       "reasoning_content": reasoning or None, "tool_calls": [call] if call else []}
            return httpx.Response(200, json={"id": "chatcmpl-1", "object": "chat.completion", "model": model,
                                             "choices": [{"index": 0, "message": message,
                                                          "finish_reason": "tool_calls" if call else "stop"}],
                                             "usage": usage})
        deltas = [{"role": "assistant", "content": ""}]
        if reasoning:
            deltas += [{"reasoning_content": "thinking "}, {"reasoning_content": "about it"}]
        if call:  # streamed like vLLM: id and name first, then the arguments in pieces
            deltas += [{"tool_calls": [{"index": 0, "id": call["id"], "type": "function",
                                        "function": {"name": call["function"]["name"], "arguments": ""}}]},
                       {"tool_calls": [{"index": 0, "function": {"arguments": '{"city": '}}]},
                       {"tool_calls": [{"index": 0, "function": {"arguments": '"Paris"}'}}]}]
        else:
            half = len(reply) // 2
            deltas += [{"content": reply[:half]}, {"content": reply[half:]}]
        chunks = [{"choices": [{"index": 0, "delta": d, "finish_reason": None}]} for d in deltas]
        chunks.append({"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls" if call else "stop"}]})
        if (body.get("stream_options") or {}).get("include_usage"):
            chunks.append({"choices": [], "usage": usage})
        text = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + ": keep-alive\n\ndata: [DONE]\n\n"
        return httpx.Response(200, content=text.encode(), headers={"content-type": "text/event-stream"})


@pytest.fixture
def fake_ollama():
    return FakeOllama()


@pytest.fixture
def fake_vllm():
    return FakeOpenAIServer()


@pytest.fixture
def settings(tmp_path):
    # GGUF conversion off by default so the suite never downloads llama.cpp; test_gguf.py turns it on with a fake.
    return Settings(data_dir=tmp_path / "data", admin_token="test-admin-token", ollama_url="http://ollama.test",
                    gguf_type="none")


@pytest.fixture
def client(settings, fake_ollama, fake_vllm):
    app = create_app(settings, ollama_transport=httpx.MockTransport(fake_ollama.handler),
                     service_transport=httpx.MockTransport(fake_vllm.handler))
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
