import json

import pytest

from myllm.services import datasets as ds
from myllm.services.registry import Invalid


def jsonl(*rows):
    return "\n".join(json.dumps(r) for r in rows)


def test_parse_all_training_formats():
    text = jsonl(
        {"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]},
        {"prompt": "c", "completion": "d", "system": "sys"},
        {"instruction": "e", "input": "ctx", "output": "f"},
        {"conversations": [{"from": "human", "value": "g"}, {"from": "gpt", "value": "h"}]},
        {"question": "i", "answer": "j"},
    )
    rows, stats = ds.parse(text, "x.jsonl", "train")
    assert len(rows) == 5 and stats["skipped"] == 0
    assert rows[1]["messages"][0] == {"role": "system", "content": "sys"}
    assert rows[2]["messages"][0]["content"] == "e\n\nctx"
    assert rows[3]["messages"][1] == {"role": "assistant", "content": "h"}
    assert stats["with_system_prompt"] == 1


def test_invalid_rows_are_reported_and_skipped():
    text = jsonl({"prompt": "only a prompt"}, {"messages": [{"role": "user", "content": "q"},
                                                            {"role": "assistant", "content": "a"}]}) + "\nnot json"
    rows, stats = ds.parse(text, "x.jsonl", "train")
    assert len(rows) == 1 and stats["skipped"] == 2
    assert any("assistant" in e for e in stats["errors"])
    assert any("invalid JSON" in e for e in stats["errors"])
    with pytest.raises(Invalid):
        ds.parse(jsonl({"prompt": "x"}), "x.jsonl", "train")


def test_json_array_and_csv():
    rows, _ = ds.parse(json.dumps([{"prompt": "a", "response": "b"}]), "x.json", "train")
    assert rows[0]["messages"][-1]["content"] == "b"
    rows, _ = ds.parse("prompt,completion\nhi,hello\n", "x.csv", "train")
    assert rows[0]["messages"] == [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]


def test_eval_rows():
    text = jsonl(
        {"messages": [{"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "4"}]},
        {"prompt": "capital of France?", "checks": {"contains": ["Paris"]}},
        {"prompt": "x", "expected": "y"},
    )
    rows, _ = ds.parse(text, "e.jsonl", "eval")
    assert rows[0] == {"messages": [{"role": "user", "content": "2+2?"}], "expected": "4"}
    assert rows[1]["expected"] is None and rows[1]["checks"] == {"contains": ["Paris"]}
    assert rows[2]["expected"] == "y"
    with pytest.raises(Invalid):
        ds.parse(jsonl({"prompt": "no reference"}), "e.jsonl", "eval")


def test_dataset_api_roundtrip(client):
    text = jsonl({"prompt": "hi", "completion": "hello"}, {"prompt": "bye", "completion": "ciao"})
    r = client.post("/api/datasets", data={"name": "greetings", "kind": "train"},
                    files={"file": ("g.jsonl", text.encode(), "application/json")})
    assert r.status_code == 201, r.text
    ds_id = r.json()["id"]
    detail = client.get(f"/api/datasets/{ds_id}").json()
    assert detail["num_rows"] == 2 and len(detail["preview"]) == 2
    download = client.get(f"/api/datasets/{ds_id}/download")
    assert download.status_code == 200 and len(download.text.strip().splitlines()) == 2
    r = client.post("/api/datasets/text", json={"name": "p", "kind": "eval", "text": jsonl({"prompt": "q", "expected": "a"})})
    assert r.status_code == 201 and r.json()["kind"] == "eval"
    assert len(client.get("/api/datasets?kind=eval").json()) == 1
    assert client.delete(f"/api/datasets/{ds_id}").status_code == 204
    assert client.get(f"/api/datasets/{ds_id}").status_code == 404
    bad = client.post("/api/datasets/text", json={"name": "bad", "text": "{}"})
    assert bad.status_code == 400
