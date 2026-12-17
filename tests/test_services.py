"""Inference services: OpenAI-compatible servers (vLLM, SGLang, ...) whose models MyLLM serves."""

import base64
import io
import json
import tarfile

import httpx
import pytest
from fastapi.testclient import TestClient

from conftest import FakeOpenAIServer, make_model, wait_for_job
from myllm.app import create_app
from myllm.backends.openai_compat import api_base, known_effort, request_body
from myllm.config import Settings, parse_services
from myllm.services import maintenance

QWEN4 = "gpu:Qwen/Qwen4-35B-A3B"
PNG = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\0" * 32).decode()


def sse_events(text):
    out = []
    for block in text.strip().split("\n\n"):
        data = block.removeprefix("data: ")
        out.append(data if data == "[DONE]" else json.loads(data))
    return out


def add_gpu(client, **extra):
    r = client.post("/api/services", json={"name": "gpu", "base_url": "http://gpu.test:8000", **extra})
    assert r.status_code == 201, r.text
    return r.json()


def chat(client, model=QWEN4, content="hello", **extra):
    return client.post("/v1/chat/completions", json={"model": model, "messages": [{"role": "user", "content": content}],
                                                     **extra})


def test_api_base_and_request_body():
    assert api_base("http://gpu:8000") == "http://gpu:8000/v1"
    assert api_base("http://gpu:8000/v1/") == "http://gpu:8000/v1"
    assert api_base("https://openrouter.ai/api/v1") == "https://openrouter.ai/api/v1"
    with pytest.raises(ValueError):
        api_base("gpu:8000")
    params = {"temperature": 0.7, "top_k": 20, "min_p": 0.0, "repeat_penalty": 1.1, "max_tokens": 64, "think": False}
    vllm = request_body("m", [{"role": "user", "content": "hi"}], params, None, kind="vllm", stream=False,
                        extra_body={"chat_template_kwargs": {"preserve_thinking": True}, "top_k": 5})
    assert vllm["top_k"] == 20 and vllm["min_p"] == 0.0 and vllm["repetition_penalty"] == 1.1  # request wins
    assert vllm["chat_template_kwargs"] == {"preserve_thinking": True, "enable_thinking": False}
    assert vllm["max_tokens"] == 64
    # OpenAI's own API refuses fields it does not know: standard ones only
    cloud = request_body("m", [{"role": "user", "content": "hi"}], params, None, kind="openai", stream=True)
    assert "top_k" not in cloud and "chat_template_kwargs" not in cloud and "repetition_penalty" not in cloud
    assert cloud["max_completion_tokens"] == 64 and cloud["stream_options"] == {"include_usage": True}
    # vLLM turns the effort into the templates' on/off switch itself, after its --reasoning-effort-map
    effort = request_body("m", [], {"reasoning_effort": "off"}, None, kind="vllm", stream=False)
    assert effort["reasoning_effort"] == "none" and "chat_template_kwargs" not in effort
    # SGLang and llama.cpp get the switch from MyLLM (only "none" turns thinking off)
    sglang = request_body("m", [], {"reasoning_effort": "none"}, None, kind="sglang", stream=False)
    assert sglang["reasoning_effort"] == "none" and sglang["chat_template_kwargs"] == {"enable_thinking": False}
    llama = request_body("m", [], {"reasoning_effort": "low"}, None, kind="llamacpp", stream=False)
    assert llama["chat_template_kwargs"] == {"reasoning_effort": "low", "enable_thinking": True}
    assert "reasoning_effort" not in llama
    own = request_body("m", [], {"reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": True}},
                       None, kind="sglang", stream=False)
    assert own["chat_template_kwargs"] == {"enable_thinking": True}  # what the request says wins
    for kind in ("openai", "tgi", "other"):  # servers that may refuse chat_template_kwargs never get it
        body = request_body("m", [], {"reasoning_effort": "none"}, None, kind=kind, stream=False)
        assert "chat_template_kwargs" not in body
        assert ("reasoning_effort" in body) is (kind != "tgi")


def test_known_effort():
    """The efforts a model knows, as vLLM's front ends list them when they refuse another one."""
    python = "gpu (vLLM): unsupported reasoning_effort value: 'medium', expected one of ('xhigh', 'high', 'low', 'off')"
    rust = 'unsupported Qwen4 reasoning_effort "medium"; expected xhigh, high, low, or off'
    assert [known_effort(e, python) for e in ("medium", "minimal", "max", "MEDIUM")] == ["high", "low", "xhigh", "high"]
    assert known_effort("medium", rust) == "high"
    assert known_effort("minimal", "reasoning_effort=minimal is not supported by Harmony. Supported values are: low, "
                                   "medium, high.") == "low"
    assert known_effort("none", "DeepSeek V4 reasoning_effort must be minimal, low, medium, high, xhigh, or max, "
                                "got none") == "minimal"
    # known efforts, other refusals, unknown names: nothing to change
    assert known_effort("high", python) is None and known_effort("none", python) is None
    assert known_effort("high", "Unexpected reasoning effort high.") is None
    assert known_effort("medium", "The model `x` does not exist.") is None
    assert known_effort("turbo", python) is None


def test_service_retries_with_an_effort_the_model_knows(client, fake_vllm, caplog):
    """vLLM refuses the efforts Qwen 4 does not know unless started with --reasoning-effort-map: MyLLM asks again
    with the closest one it knows, streamed or not, and says so once in its log."""
    add_gpu(client)
    fake_vllm.efforts = ("xhigh", "high", "low", "off")
    for stream in (False, True):
        before = len(fake_vllm.chats)
        r = chat(client, reasoning_effort="medium", stream=stream)
        assert r.status_code == 200, r.text
        assert [c["reasoning_effort"] for c in fake_vllm.chats[before:]] == ["medium", "high"]
        if stream:
            text = "".join(e["choices"][0]["delta"].get("content") or "" for e in sse_events(r.text)
                           if e != "[DONE]" and e.get("choices"))
        else:
            text = r.json()["choices"][0]["message"]["content"]
        assert text == "Qwen/Qwen4-35B-A3B says: hello"
    assert sum("does not know the reasoning effort 'medium', 'high' is used" in m for m in caplog.messages) == 1
    before = len(fake_vllm.chats)
    assert chat(client, reasoning_effort="off").status_code == 200  # known: sent once
    assert [c["reasoning_effort"] for c in fake_vllm.chats[before:]] == ["none"]
    # the closest may be far; with nothing MyLLM knows in the list, the service's error is passed on
    fake_vllm.efforts = ("xhigh",)
    r = chat(client, reasoning_effort="low")
    assert r.status_code == 200 and fake_vllm.chats[-1]["reasoning_effort"] == "xhigh"
    fake_vllm.efforts = ("bogus",)
    r = chat(client, reasoning_effort="low")
    assert r.status_code == 400 and "unsupported reasoning_effort value: 'low'" in r.text


def test_vllm_rust_front_end_is_recognised(settings, fake_ollama):
    """vLLM 0.36 serves text-only models with its Rust front end, which says "vllm-frontend-rs" in owned_by."""
    rust = FakeOpenAIServer(owned_by="vllm-frontend-rs")
    app = create_app(settings, ollama_transport=httpx.MockTransport(fake_ollama.handler),
                     service_transport=httpx.MockTransport(rust.handler))
    with TestClient(app) as c:
        c.headers.update({"Authorization": "Bearer test-admin-token"})
        service = add_gpu(c)
        assert service["detected_kind"] == "vllm" and service["supports_lora"] is True
        assert chat(c, top_k=20).status_code == 200 and rust.chats[-1]["top_k"] == 20  # vLLM's extras are sent


def test_parse_services_env():
    specs = parse_services("gpu=http://gpu:8000/v1, cloud:openai=https://api.example.com/v1",
                           {"MYLLM_SERVICE_CLOUD_API_KEY": "sk-x"})
    assert specs == [{"name": "gpu", "kind": "auto", "base_url": "http://gpu:8000/v1", "api_key": ""},
                     {"name": "cloud", "kind": "openai", "base_url": "https://api.example.com/v1", "api_key": "sk-x"}]
    assert parse_services("", {}) == []
    with pytest.raises(ValueError):
        parse_services("gpu", {})


def test_register_service_and_chat(client, fake_vllm):
    service = add_gpu(client)
    assert service["ok"] is True and service["detected_kind"] == "vllm" and service["supports_lora"] is True
    assert service["api_base"] == "http://gpu.test:8000/v1" and service["models"] == ["Qwen/Qwen4-35B-A3B"]
    status = client.get("/api/status").json()
    assert status["backends"]["gpu"]["ok"] and status["backends"]["gpu"]["service"] is True
    assert "vLLM" in status["backends"]["gpu"]["detail"]
    ids = [m["id"] for m in client.get("/v1/models").json()["data"]]
    assert QWEN4 in ids

    r = chat(client, max_tokens=100, top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0,
             reasoning_effort="low")
    assert r.status_code == 200, r.text
    data = r.json()
    message = data["choices"][0]["message"]
    assert message["content"] == "Qwen/Qwen4-35B-A3B says: hello"
    assert message["reasoning_content"] == "thinking about it"
    assert data["usage"] == {"prompt_tokens": 11, "completion_tokens": 4, "total_tokens": 15}
    sent = fake_vllm.chats[-1]
    assert sent["model"] == "Qwen/Qwen4-35B-A3B" and sent["max_tokens"] == 100
    assert sent["top_k"] == 20 and sent["min_p"] == 0.0 and sent["presence_penalty"] == 1.5
    assert sent["repetition_penalty"] == 1.0 and sent["reasoning_effort"] == "low"

    r = chat(client, think=False)  # MyLLM's plain switch -> the chat template's enable_thinking
    assert fake_vllm.chats[-1]["chat_template_kwargs"] == {"enable_thinking": False}
    assert "reasoning_content" not in r.json()["choices"][0]["message"]
    chat(client, chat_template_kwargs={"reasoning_effort": "xhigh", "preserve_thinking": True})
    assert fake_vllm.chats[-1]["chat_template_kwargs"] == {"reasoning_effort": "xhigh", "preserve_thinking": True}
    usage = client.get("/api/usage?days=1").json()
    assert any(row["model"] == QWEN4 for row in usage["by_model"])


def test_service_streaming_reasoning_and_tools(client, fake_vllm):
    add_gpu(client)
    r = chat(client, stream=True, stream_options={"include_usage": True})
    events = sse_events(r.text)
    assert events[-1] == "[DONE]"
    reasoning = "".join(e["choices"][0]["delta"].get("reasoning_content", "") for e in events[:-1] if e["choices"])
    content = "".join(e["choices"][0]["delta"].get("content", "") for e in events[:-1] if e["choices"])
    assert reasoning == "thinking about it" and content == "Qwen/Qwen4-35B-A3B says: hello"
    assert events[-2]["usage"]["completion_tokens"] == 4
    assert fake_vllm.chats[-1]["stream_options"] == {"include_usage": True}

    tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]
    r = chat(client, content="weather in Paris?", stream=True, tools=tools, tool_choice="required")
    events = sse_events(r.text)
    calls = [c for e in events[:-1] if e["choices"] for c in e["choices"][0]["delta"].get("tool_calls", [])]
    assert len(calls) == 1 and calls[0]["function"]["name"] == "get_weather"
    assert json.loads(calls[0]["function"]["arguments"]) == {"city": "Paris"}  # pieces put back together
    assert calls[0]["id"] == "chatcmpl-tool-1"
    assert [e["choices"][0]["finish_reason"] for e in events[:-1] if e["choices"]][-1] == "tool_calls"
    assert fake_vllm.chats[-1]["tool_choice"] == "required"

    r = chat(client, content="weather in Paris?", tools=tools)
    message = r.json()["choices"][0]["message"]
    assert message["content"] is None and message["tool_calls"][0]["function"]["arguments"] == '{"city": "Paris"}'
    history = [{"role": "user", "content": "weather in Paris?"}, message,
               {"role": "tool", "tool_call_id": "chatcmpl-tool-1", "content": "22 C"}]
    r = client.post("/v1/chat/completions", json={"model": QWEN4, "messages": history, "tools": tools})
    assert r.json()["choices"][0]["message"]["content"] == "Qwen/Qwen4-35B-A3B says: 22 C"
    sent = fake_vllm.chats[-1]["messages"]
    assert sent[1]["tool_calls"][0]["function"] == {"name": "get_weather", "arguments": '{"city": "Paris"}'}
    assert sent[2] == {"role": "tool", "content": "22 C", "tool_call_id": "chatcmpl-tool-1"}


def test_service_images_reasoning_history_and_embeddings(client, fake_vllm):
    add_gpu(client)
    content = [{"type": "text", "text": "what is this?"},
               {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PNG}"}}]
    r = chat(client, content=content)
    assert r.status_code == 200, r.text
    assert r.json()["choices"][0]["message"]["content"].endswith("what is this? [1 image(s)]")
    parts = fake_vllm.chats[-1]["messages"][0]["content"]
    assert parts[0] == {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PNG}"}}
    assert parts[1] == {"type": "text", "text": "what is this?"}
    # earlier thinking goes back to the server (Qwen 4's preserve_thinking)
    history = [{"role": "user", "content": "hi"},
               {"role": "assistant", "content": "hello", "reasoning_content": "greet back"},
               {"role": "user", "content": "again"}]
    client.post("/v1/chat/completions", json={"model": QWEN4, "messages": history})
    assert fake_vllm.chats[-1]["messages"][1]["reasoning_content"] == "greet back"

    r = client.post("/v1/embeddings", json={"model": QWEN4, "input": ["a", "abc"]})
    assert [row["embedding"] for row in r.json()["data"]] == [[0.5, 1.0], [0.5, 3.0]]


def test_service_backed_versions_and_deletion(client, fake_vllm):
    service = add_gpu(client)
    model = make_model(client, "qwen", backend="gpu", ref="Qwen/Qwen4-35B-A3B", system_prompt="Be brief.")
    r = client.post(f"/api/models/{model['id']}/versions",
                    json={"backend": "gpu", "ref": "Qwen/Qwen4-35B-A3B", "params": {"reasoning_effort": "low"}})
    assert r.status_code == 201, r.text
    r = chat(client, model="qwen")
    assert r.status_code == 200 and r.headers["x-myllm-model-version"] == "qwen@v1"
    assert fake_vllm.chats[-1]["messages"][0] == {"role": "system", "content": "Be brief."}
    chat(client, model="qwen@2")
    assert fake_vllm.chats[-1]["reasoning_effort"] == "low"
    bad = client.post(f"/api/models/{model['id']}/versions", json={"backend": "nope", "ref": "x"})
    assert bad.status_code == 400 and "Unknown backend" in bad.json()["detail"]
    assert chat(client, model="nope:x").status_code == 404

    assert client.delete(f"/api/services/{service['id']}").status_code == 400  # two versions use it
    assert client.delete(f"/api/services/{service['id']}?force=true").status_code == 204
    r = chat(client, model="qwen")
    assert r.status_code == 400 and "gpu" in r.json()["error"]["message"]
    assert QWEN4 not in [m["id"] for m in client.get("/v1/models").json()["data"]]


def test_service_errors_keys_and_updates(client, fake_vllm):
    for body, message in (({"name": "ollama", "base_url": "http://x"}, "reserved"),
                          ({"name": "Bad name", "base_url": "http://x"}, "Service name"),
                          ({"name": "gpu", "base_url": "gpu.test:8000"}, "http://"),
                          ({"name": "gpu", "base_url": "http://x", "options": {"nope": 1}}, "Unknown service option")):
        r = client.post("/api/services", json=body)
        assert r.status_code == 400 and message in r.json()["detail"], r.text
    service = add_gpu(client, api_key="sk-secret-123456789")
    assert client.post("/api/services", json={"name": "gpu", "base_url": "http://x"}).status_code == 400
    listed = client.get("/api/services").json()[0]
    assert listed["api_key"] == "sk-…6789" and listed["has_api_key"] is True
    assert "sk-secret-123456789" not in json.dumps(client.get("/api/services").json())
    assert fake_vllm.requests[-1]["auth"] == "Bearer sk-secret-123456789"

    r = chat(client, model="gpu:unknown-model")
    assert r.status_code == 404 and "does not exist" in r.json()["error"]["message"]
    fake_vllm.api_key = "another-key"
    r = chat(client)
    assert r.status_code == 502 and "check the API key" in r.json()["error"]["message"]
    fake_vllm.api_key = None
    fake_vllm.down = True
    assert chat(client).status_code == 503
    down = client.get("/api/services").json()[0]
    assert down["ok"] is False and "Cannot reach" in down["detail"]
    assert QWEN4 not in [m["id"] for m in client.get("/v1/models").json()["data"]]  # hidden, no error
    fake_vllm.down = False

    r = client.patch(f"/api/services/{service['id']}", json={"base_url": "http://other.test:9000/v1", "api_key": ""})
    assert r.status_code == 200 and r.json()["has_api_key"] is False
    chat(client)
    assert fake_vllm.requests[-1]["url"].startswith("http://other.test:9000/v1/")
    assert fake_vllm.requests[-1]["auth"] is None


def test_services_from_environment(tmp_path):
    server = FakeOpenAIServer(owned_by="sglang")
    transport = httpx.MockTransport(server.handler)

    def app(services):
        settings = Settings(data_dir=tmp_path / "data", admin_token="t", ollama_url="http://ollama.test",
                            gguf_type="none", services=services)
        return TestClient(create_app(settings, ollama_transport=transport, service_transport=transport))

    specs = parse_services("lab=http://lab.test:30000/v1", {"MYLLM_SERVICE_LAB_API_KEY": "k-123"})
    with app(specs) as c:
        c.headers.update({"Authorization": "Bearer t"})
        service = c.get("/api/services").json()[0]
        assert service["origin"] == "env" and service["detected_kind"] == "sglang"
        assert c.patch(f"/api/services/{service['id']}", json={"api_key": ""}).status_code == 400
        assert c.delete(f"/api/services/{service['id']}").status_code == 400
        r = c.post("/v1/chat/completions", json={"model": "lab:Qwen/Qwen4-35B-A3B",
                                                 "messages": [{"role": "user", "content": "hi"}]})
        assert r.status_code == 200 and server.requests[-1]["auth"] == "Bearer k-123"
    with app([]) as c:  # removed from the environment -> gone
        c.headers.update({"Authorization": "Bearer t"})
        assert c.get("/api/services").json() == []


# ------------------------------------------------------------------ LoRA adapters deployed to a vLLM service

def tar_gz(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


ADAPTER_ARCHIVE = {  # what a remote training run packs (train.py --archive)
    "output/adapter/adapter_config.json": json.dumps({"peft_type": "LORA", "r": 8,
                                                      "base_model_name_or_path": "Qwen/Qwen4-35B-A3B"}).encode(),
    "output/adapter/adapter_model.safetensors": b"lora weights",
    "output/merged/config.json": b"{}",
    "output/merged/model.safetensors": b"merged weights",
    "train.log": b"log",
}


def import_into(client, model_id, files, filename="myllm-artifacts.tar.gz", target="gpu"):
    data = tar_gz(files) if isinstance(files, dict) else files
    r = client.post(f"/api/models/{model_id}/import", data={"target": target},
                    files={"file": (filename, data, "application/octet-stream")})
    assert r.status_code == 202, r.text
    return wait_for_job(client, r.json()["id"])


def test_import_lora_adapter_into_vllm(client, fake_vllm, settings):
    add_gpu(client)  # kind auto: recognised as vLLM from /v1/models
    model = make_model(client, "qwen", backend="gpu", ref="Qwen/Qwen4-35B-A3B")
    fake_vllm.adapters["myllm-qwen-v2"] = "/old/v2-adapter"  # left over from a deleted version: replaced
    job = import_into(client, model["id"], ADAPTER_ARCHIVE)
    assert job["status"] == "succeeded", job
    assert (job["result"]["backend"], job["result"]["ref"]) == ("gpu", "myllm-qwen-v2")
    assert "warning" not in job["result"]  # the service runs the adapter's base model
    adapter_dir = settings.models_dir / "qwen" / "v2-adapter"
    assert fake_vllm.adapters == {"myllm-qwen-v2": str(adapter_dir)}
    assert sorted(p.name for p in adapter_dir.iterdir()) == ["adapter_config.json", "adapter_model.safetensors"]
    assert not (settings.models_dir / "qwen" / "v2").exists()  # the rest of the archive is not kept
    version = client.get(f"/api/models/{model['id']}").json()["versions"][0]
    assert version["source"]["base_model"] == "Qwen/Qwen4-35B-A3B"  # from PEFT's adapter_config.json
    assert version["source"]["adapter_dir"] == str(adapter_dir)

    r = chat(client, model="qwen@2")
    assert r.status_code == 200, r.text
    assert r.json()["choices"][0]["message"]["content"] == "myllm-qwen-v2 says: hello"
    assert "gpu:myllm-qwen-v2" in [m["id"] for m in client.get("/v1/models").json()["data"]]

    fake_vllm.adapters.clear()  # vLLM restarted and forgot the adapter: it is loaded again on first use
    r = chat(client, model="qwen@2")
    assert r.status_code == 200 and fake_vllm.adapters == {"myllm-qwen-v2": str(adapter_dir)}
    fake_vllm.adapters.clear()
    r = chat(client, model="qwen@2", stream=True)
    text = "".join(e["choices"][0]["delta"].get("content") or "" for e in sse_events(r.text)[:-1] if e["choices"])
    assert r.status_code == 200 and text == "myllm-qwen-v2 says: hello" and "myllm-qwen-v2" in fake_vllm.adapters

    # deleting the version unloads the adapter and removes its copy
    assert client.delete(f"/api/versions/{version['id']}").status_code == 204
    assert fake_vllm.adapters == {} and not adapter_dir.exists()


def test_import_into_a_service_needs_an_adapter(client, fake_vllm, settings):
    add_gpu(client, kind="vllm")
    model = make_model(client, "qwen")
    job = import_into(client, model["id"], b"GGUF....", filename="model.Q4_K_M.gguf")
    assert job["status"] == "failed" and "loads LoRA adapters" in job["error"]
    job = import_into(client, model["id"], {"output/merged/config.json": b"{}",
                                            "output/merged/model.safetensors": b"w"})
    assert job["status"] == "failed" and "No LoRA adapter" in job["error"]
    # an adapter trained on another base model still loads, with a warning
    other = {**ADAPTER_ARCHIVE, "output/adapter/adapter_config.json": json.dumps(
        {"peft_type": "LORA", "base_model_name_or_path": "Qwen/Qwen3-8B"}).encode()}
    job = import_into(client, model["id"], other)
    assert job["status"] == "succeeded", job
    assert "runs Qwen/Qwen4-35B-A3B, not Qwen/Qwen3-8B" in job["result"]["warning"]
    # the server refuses the adapter (e.g. its rank is above --max-lora-rank): nothing is registered or kept
    fake_vllm.refuse_lora = "LoRA rank 64 is greater than max_lora_rank 16."
    job = import_into(client, model["id"], ADAPTER_ARCHIVE)
    assert job["status"] == "failed" and "--max-lora-rank" in job["error"], job
    assert [v["number"] for v in client.get(f"/api/models/{model['id']}").json()["versions"]] == [2, 1]
    assert sorted(p.name for p in (settings.models_dir / "qwen").iterdir()) == ["v2-adapter"]


def test_lora_targets_are_checked(client, fake_vllm):
    model = make_model(client, "qwen")
    ds = client.post("/api/datasets/text", json={"name": "d", "kind": "train", "text": json.dumps(
        {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]})}).json()

    def train(target, **extra):
        return client.post("/api/jobs/train", json={"model_id": model["id"], "dataset_id": ds["id"],
                                                    "base_model": "Qwen/Qwen3-0.6B", "target": target, **extra})

    r = train("nope")
    assert r.status_code == 400 and "Unknown deployment target 'nope'" in r.json()["detail"]
    add_gpu(client)
    r = train("gpu", method="full")
    assert r.status_code == 400 and "full fine-tune" in r.json()["detail"]
    client.post("/api/services", json={"name": "cpu", "base_url": "http://cpu.test:8080", "kind": "llamacpp"})
    r = train("cpu")
    assert r.status_code == 400 and "cannot load LoRA adapters" in r.json()["detail"]
    assert "set its kind" not in r.json()["detail"]  # its kind was set: no doubt about it
    r = client.post(f"/api/models/{model['id']}/import", data={"target": "cpu"},
                    files={"file": ("a.tar.gz", tar_gz(ADAPTER_ARCHIVE), "application/gzip")})
    assert r.status_code == 400 and "cannot load LoRA adapters" in r.json()["detail"]
    fake_vllm.owned_by = "acme"  # kind auto and not recognised: it may be vLLM all the same
    assert client.post("/api/services", json={"name": "gpu3", "base_url": "http://gpu3.test:8000"}).status_code == 201
    r = train("gpu3")
    assert r.status_code == 400 and "If it is one, set its kind to vllm or sglang" in r.json()["detail"]
    fake_vllm.owned_by = "vllm"
    fake_vllm.down = True  # kind auto and never reached: MyLLM cannot tell whether it loads adapters
    assert client.post("/api/services", json={"name": "gpu2", "base_url": "http://gpu2.test:8000"}).status_code == 201
    r = train("gpu2")
    assert r.status_code == 400 and "Cannot check that 'gpu2' loads LoRA adapters" in r.json()["detail"]


def test_adapter_paths_follow_the_data_folder(client, settings):
    """After a restore on another machine the stored adapter folder is found in the new data folder."""
    platform = client.app.state.platform
    add_gpu(client, kind="vllm", options={"adapter_root": "/srv/myllm"})
    model = make_model(client, "qwen")
    new = settings.models_dir / "qwen" / "v2-adapter"
    new.mkdir(parents=True)
    old = "/old/machine/data/models/qwen/v2-adapter"
    version = client.post(f"/api/models/{model['id']}/versions", json={"backend": "gpu", "ref": "myllm-qwen-v2"}).json()
    platform.db.update("versions", version["id"], {"source": {"adapter_dir": old}})
    assert platform.adapter_path("gpu", "myllm-qwen-v2") is None  # not there any more
    assert maintenance.repair_paths(platform) == 1
    assert platform.db.one("SELECT source FROM versions WHERE id = ?", [version["id"]])["source"] == {
        "adapter_dir": str(new)}
    # the service sees the data folder mounted at /srv/myllm
    assert platform.adapter_path("gpu", "myllm-qwen-v2") == "/srv/myllm/models/qwen/v2-adapter"
