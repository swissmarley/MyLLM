import json

from conftest import make_model


def sse_events(text):
    out = []
    for block in text.strip().split("\n\n"):
        data = block.removeprefix("data: ")
        out.append(data if data == "[DONE]" else json.loads(data))
    return out


def test_health_and_dashboard(anon):
    assert anon.get("/healthz").json()["ok"] is True
    page = anon.get("/")
    assert page.status_code == 200 and "MyLLM" in page.text
    assert anon.get("/app.js").status_code == 200


def test_auth(client, anon):
    make_model(client)
    body = {"model": "assistant", "messages": [{"role": "user", "content": "hi"}]}
    assert anon.post("/v1/chat/completions", json=body).status_code == 401
    assert anon.get("/api/status").status_code == 401
    key = client.post("/api/keys", json={"name": "laptop"}).json()["key"]
    assert key.startswith("sk-myllm-")
    ok = anon.post("/v1/chat/completions", json=body, headers={"Authorization": f"Bearer {key}"})
    assert ok.status_code == 200
    # API keys cannot use the management API
    assert anon.get("/api/status", headers={"Authorization": f"Bearer {key}"}).status_code == 401
    keys = client.get("/api/keys").json()
    assert keys[0]["requests"] == 1 and keys[0]["last_used_at"]
    client.delete(f"/api/keys/{keys[0]['id']}")
    assert anon.post("/v1/chat/completions", json=body, headers={"Authorization": f"Bearer {key}"}).status_code == 401


def test_chat_completion_applies_version_config(client, fake_ollama):
    make_model(client, "bot", backend="ollama", ref="llama3.2:1b", system_prompt="You are Bot.")
    model_id = client.get("/api/models").json()[0]["id"]
    client.post(f"/api/models/{model_id}/versions",
                json={"backend": "ollama", "ref": "llama3.2:1b", "system_prompt": "v2", "params": {"temperature": 0.1}})
    r = client.post("/v1/chat/completions", json={"model": "bot", "max_tokens": 50,
                                                  "messages": [{"role": "user", "content": "hello"}]})
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["object"] == "chat.completion"
    assert data["choices"][0]["message"]["content"] == "ollama says: hello"
    assert data["usage"] == {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}
    assert r.headers["x-myllm-model-version"] == "bot@v1"
    sent = fake_ollama.chats[-1]
    assert sent["messages"][0] == {"role": "system", "content": "You are Bot."}
    assert sent["options"]["num_predict"] == 50

    client.post("/v1/chat/completions", json={"model": "bot@2", "temperature": 0.9,
                                             "messages": [{"role": "user", "content": [{"type": "text", "text": "parts"}]}]})
    sent = fake_ollama.chats[-1]
    assert sent["messages"][0]["content"] == "v2" and sent["messages"][1]["content"] == "parts"
    assert sent["options"]["temperature"] == 0.9  # request overrides version default


def test_streaming(client):
    make_model(client, "bot", backend="ollama", ref="llama3.2:1b")
    r = client.post("/v1/chat/completions", json={"model": "bot", "stream": True,
                                                  "stream_options": {"include_usage": True},
                                                  "messages": [{"role": "user", "content": "one two"}]})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = sse_events(r.text)
    assert events[-1] == "[DONE]"
    text = "".join(e["choices"][0]["delta"].get("content", "") for e in events[:-1] if e.get("choices"))
    assert text == "ollama says: one two"
    assert events[-2]["usage"]["completion_tokens"] == 4
    finish = [e for e in events[:-1] if e.get("choices") and e["choices"][0]["finish_reason"]]
    assert finish[0]["choices"][0]["finish_reason"] == "stop"


def test_errors_are_openai_shaped(client):
    r = client.post("/v1/chat/completions", json={"model": "nope", "messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 404 and "not found" in r.json()["error"]["message"]
    r = client.post("/v1/chat/completions", json={"model": "ollama:missing", "messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 404 and r.json()["error"]["type"] == "backend_error"


def test_models_completions_embeddings(client):
    make_model(client, "bot")
    ids = [m["id"] for m in client.get("/v1/models").json()["data"]]
    assert "bot" in ids and "ollama:llama3.2:1b" in ids
    r = client.post("/v1/completions", json={"model": "bot", "prompt": ["a", "b"]})
    assert [c["text"] for c in r.json()["choices"]] == ["[demo] a", "[demo] b"]
    r = client.post("/v1/embeddings", json={"model": "ollama:llama3.2:1b", "input": ["x", "y"]})
    assert len(r.json()["data"]) == 2


def test_feedback_loop_creates_dataset(client):
    make_model(client, "bot")
    headers = {"X-MyLLM-Capture": "1", "X-MyLLM-Source": "playground"}
    ids = []
    for q in ("first question", "second question", "third question"):
        r = client.post("/v1/chat/completions", headers=headers,
                        json={"model": "bot", "messages": [{"role": "user", "content": q}]})
        ids.append(int(r.headers["x-myllm-interaction-id"]))
    # streaming capture records the full response too
    r = client.post("/v1/chat/completions", headers=headers,
                    json={"model": "bot", "stream": True, "messages": [{"role": "user", "content": "streamed"}]})
    ids.append(int(r.headers["x-myllm-interaction-id"]))

    items = client.get("/api/interactions?rated=no").json()
    assert len(items) == 4 and {i["response"] for i in items} >= {"[demo] streamed"}
    client.patch(f"/api/interactions/{ids[0]}", json={"rating": 1})
    client.patch(f"/api/interactions/{ids[1]}", json={"rating": -1})
    client.patch(f"/api/interactions/{ids[2]}", json={"rating": -1, "correction": "The ideal answer"})

    r = client.post("/api/datasets/from-interactions", json={"name": "fb", "model": "bot"})
    assert r.status_code == 201, r.text
    rows = client.get(f"/api/datasets/{r.json()['id']}").json()["preview"]
    answers = [row["messages"][-1]["content"] for row in rows]
    assert answers == ["[demo] first question", "The ideal answer"]

    status = client.get("/api/status").json()
    assert status["counts"]["feedback_pending"] == 1  # the streamed one is still unrated


def test_capture_flag_on_model(client):
    make_model(client, "logged", capture=True)
    client.post("/v1/chat/completions", json={"model": "logged", "messages": [{"role": "user", "content": "x"}]})
    assert len(client.get("/api/interactions?model=logged").json()) == 1


def test_model_management(client, fake_ollama):
    model = make_model(client, "bot", backend="ollama", ref="llama3.2:1b")
    assert client.post("/api/models", json={"name": "bot"}).status_code == 400
    v2 = client.post(f"/api/models/{model['id']}/versions",
                     json={"backend": "echo", "ref": "x", "notes": "try echo"}).json()
    assert client.post(f"/api/models/{model['id']}/promote", json={"version_id": v2["id"]}).json()["prod_version_id"] == v2["id"]
    client.patch(f"/api/versions/{v2['id']}", json={"system_prompt": "new", "params": {"top_p": 0.5}})
    detail = client.get(f"/api/models/{model['id']}").json()
    assert detail["versions"][0]["system_prompt"] == "new" and detail["versions"][0]["params"] == {"top_p": 0.5}
    assert client.patch(f"/api/versions/{v2['id']}", json={"params": {"nope": 1}}).status_code == 400
    listing = client.get("/api/models?include_versions=true").json()
    assert listing[0]["prod_number"] == 2 and len(listing[0]["versions"]) == 2
    client.patch(f"/api/models/{model['id']}", json={"description": "hello", "capture": True})
    assert client.get(f"/api/models/{model['id']}").json()["capture"] is True
    assert client.delete(f"/api/models/{model['id']}").status_code == 204
    assert client.get("/api/models").json() == []


def test_ollama_management(client, fake_ollama):
    r = client.post("/api/backends/ollama/pull", json={"name": "qwen2.5:0.5b"})
    lines = [json.loads(line) for line in r.text.strip().splitlines()]
    assert lines[-1]["status"] == "success"
    names = [m["name"] for m in client.get("/api/backends/ollama/models").json()]
    assert "qwen2.5:0.5b" in names
    assert client.delete("/api/backends/ollama/models/qwen2.5:0.5b").status_code == 204
    assert "qwen2.5:0.5b" not in fake_ollama.models


def test_usage_and_status(client):
    make_model(client)
    for _ in range(3):
        client.post("/v1/chat/completions", json={"model": "assistant", "messages": [{"role": "user", "content": "a b"}]})
    usage = client.get("/api/usage?days=1").json()
    assert usage["totals"]["requests"] == 3
    assert usage["by_model"][0]["model"] == "assistant@v1"
    status = client.get("/api/status").json()
    assert status["backends"]["ollama"]["ok"] and status["backends"]["echo"]["ok"]
    assert status["counts"]["requests_24h"] == 3


def test_reasoning_models(client, fake_ollama):
    fake_ollama.models["thinker:1b"] = {"name": "thinker:1b", "size": 1, "details": {}}
    make_model(client, "deep", backend="ollama", ref="thinker:1b")
    msgs = [{"role": "user", "content": "why?"}]

    r = client.post("/v1/chat/completions", json={"model": "deep", "messages": msgs}).json()
    message = r["choices"][0]["message"]
    assert message["content"] == "ollama says: why?"
    assert message["reasoning_content"] == "hmm, let me think"
    assert "think" not in fake_ollama.chats[-1]  # model default unless asked

    r = client.post("/v1/chat/completions", json={"model": "deep", "reasoning_effort": "none", "messages": msgs}).json()
    assert fake_ollama.chats[-1]["think"] is False and "reasoning_content" not in r["choices"][0]["message"]
    client.post("/v1/chat/completions", json={"model": "deep", "reasoning_effort": "high", "messages": msgs})
    assert fake_ollama.chats[-1]["think"] is True

    r = client.post("/v1/chat/completions", json={"model": "deep", "stream": True, "messages": msgs})
    events = sse_events(r.text)[:-1]
    deltas = [e["choices"][0]["delta"] for e in events if e.get("choices")]
    assert "".join(d.get("reasoning_content", "") for d in deltas) == "hmm, let me think"
    assert "".join(d.get("content", "") for d in deltas) == "ollama says: why?"

    # asking a model that cannot think to think falls back to a normal answer instead of an error
    make_model(client, "plain", backend="ollama", ref="llama3.2:1b")
    r = client.post("/v1/chat/completions", json={"model": "plain", "think": True, "messages": msgs})
    assert r.status_code == 200 and r.json()["choices"][0]["message"]["content"] == "ollama says: why?"
    r = client.post("/v1/chat/completions", json={"model": "plain", "think": True, "stream": True, "messages": msgs})
    assert "ollama" in r.text and "error" not in r.text

    # a per-version default: thinking off for this model unless the request says otherwise
    model_id = next(m["id"] for m in client.get("/api/models").json() if m["name"] == "deep")
    client.post(f"/api/models/{model_id}/versions", json={"backend": "ollama", "ref": "thinker:1b",
                                                           "params": {"think": False}, "promote": True})
    client.post("/v1/chat/completions", json={"model": "deep", "messages": msgs})
    assert fake_ollama.chats[-1]["think"] is False


def test_stream_cut_short_still_records_usage_and_capture(client):
    """A client that disconnects mid-stream: tokens so far are billed as usage and the partial answer is kept."""
    import asyncio

    from myllm.services import inference

    make_model(client, "bot")
    platform = client.app.state.platform

    async def consume_two_chunks():
        prepared = inference.prepare(platform, "bot", [{"role": "user", "content": "one two three four five six"}],
                                     capture=True, source="playground")
        gen = inference.stream(platform, prepared)
        received = [await gen.__anext__(), await gen.__anext__()]
        await gen.aclose()  # what Starlette does when the client goes away
        return prepared.interaction_id, received

    interaction_id, received = asyncio.run(consume_two_chunks())
    usage = client.get("/api/usage?days=1").json()
    assert usage["totals"]["requests"] == 1 and usage["totals"]["errors"] == 0
    assert usage["totals"]["completion_tokens"] == 2
    item = client.get("/api/interactions?rated=any").json()[0]
    assert item["id"] == interaction_id and item["response"] == "".join(c.delta for c in received)


WEATHER_TOOL = {"type": "function", "function": {
    "name": "get_weather", "description": "Current weather in a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}


def test_tool_calling_round_trip(client, fake_ollama):
    make_model(client, "agent", backend="ollama", ref="llama3.2:1b")
    ask = [{"role": "user", "content": "What's the weather in Paris?"}]
    r = client.post("/v1/chat/completions", json={"model": "agent", "messages": ask, "tools": [WEATHER_TOOL]})
    assert r.status_code == 200, r.text
    choice = r.json()["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    message = choice["message"]
    assert message["content"] is None
    call = message["tool_calls"][0]
    assert call["type"] == "function" and call["id"].startswith("call_")
    assert call["function"]["name"] == "get_weather"
    assert json.loads(call["function"]["arguments"]) == {"city": "Paris"}  # OpenAI sends a JSON *string*
    assert fake_ollama.chats[-1]["tools"] == [WEATHER_TOOL]

    # the client runs the tool and sends the result back, matched by tool_call_id
    follow_up = [*ask, message, {"role": "tool", "tool_call_id": call["id"], "content": "18°C and sunny"}]
    r = client.post("/v1/chat/completions", json={"model": "agent", "messages": follow_up, "tools": [WEATHER_TOOL]})
    assert r.json()["choices"][0]["message"]["content"] == "ollama says: 18°C and sunny"
    sent = fake_ollama.chats[-1]["messages"]
    assert sent[1]["tool_calls"] == [{"function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]
    assert sent[2] == {"role": "tool", "content": "18°C and sunny", "tool_name": "get_weather"}


def test_tool_calling_streaming_and_choice(client, fake_ollama):
    make_model(client, "agent", backend="ollama", ref="llama3.2:1b")
    ask = [{"role": "user", "content": "Weather in Paris?"}]
    r = client.post("/v1/chat/completions", json={"model": "agent", "stream": True, "messages": ask,
                                                  "tools": [WEATHER_TOOL]})
    events = sse_events(r.text)[:-1]
    deltas = [e["choices"][0]["delta"] for e in events if e.get("choices")]
    calls = [c for d in deltas for c in d.get("tool_calls", [])]
    assert len(calls) == 1 and calls[0]["index"] == 0 and calls[0]["function"]["name"] == "get_weather"
    assert events[-1]["choices"][0]["finish_reason"] == "tool_calls"

    other = {"type": "function", "function": {"name": "get_time", "parameters": {"type": "object"}}}
    client.post("/v1/chat/completions", json={"model": "agent", "messages": ask, "tools": [WEATHER_TOOL, other],
                                             "tool_choice": {"type": "function", "function": {"name": "get_time"}}})
    assert [t["function"]["name"] for t in fake_ollama.chats[-1]["tools"]] == ["get_time"]
    r = client.post("/v1/chat/completions", json={"model": "agent", "messages": ask, "tools": [WEATHER_TOOL],
                                                  "tool_choice": "none"})
    assert "tools" not in fake_ollama.chats[-1] and r.json()["choices"][0]["finish_reason"] == "stop"


def test_tool_calling_errors(client):
    make_model(client, "agent", backend="ollama", ref="llama3.2:1b")
    make_model(client, "echoer")
    ask = [{"role": "user", "content": "hi"}]
    bad = client.post("/v1/chat/completions", json={"model": "agent", "messages": ask, "tools": [{"name": "x"}]})
    assert bad.status_code == 400 and "Each tool" in bad.json()["error"]["message"]
    unknown = client.post("/v1/chat/completions", json={
        "model": "agent", "messages": ask, "tools": [WEATHER_TOOL],
        "tool_choice": {"type": "function", "function": {"name": "nope"}}})
    assert unknown.status_code == 400
    no_support = client.post("/v1/chat/completions", json={"model": "echoer", "messages": ask, "tools": [WEATHER_TOOL]})
    assert no_support.status_code == 400 and "Ollama" in no_support.json()["error"]["message"]


def test_tool_conversations_are_captured_but_not_turned_into_training_rows(client):
    make_model(client, "agent", backend="ollama", ref="llama3.2:1b", capture=True)
    make_model(client, "plain")
    r = client.post("/v1/chat/completions", json={"model": "agent", "tools": [WEATHER_TOOL],
                                                  "messages": [{"role": "user", "content": "Weather?"}]})
    item = client.get("/api/interactions?model=agent").json()[0]
    assert item["response"] == '[tool call] get_weather({"city": "Paris"})'
    client.patch(f"/api/interactions/{item['id']}", json={"rating": 1})
    h = {"X-MyLLM-Capture": "1"}
    r = client.post("/v1/chat/completions", headers=h, json={"model": "plain",
                                                             "messages": [{"role": "user", "content": "hi"}]})
    client.patch(f"/api/interactions/{r.headers['x-myllm-interaction-id']}", json={"rating": 1})
    ds = client.post("/api/datasets/from-interactions", json={"name": "fb"})
    assert ds.status_code == 201, ds.text
    assert ds.json()["num_rows"] == 1 and ds.json()["stats"]["skipped"] == 1
