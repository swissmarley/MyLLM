import pytest

from myllm.db import Database
from myllm.services import registry


@pytest.fixture
def db():
    return Database(":memory:")


def test_versions_promotion_and_resolution(db):
    model = registry.create_model(db, "Helper", "desc")
    assert model["name"] == "helper"
    v1 = registry.create_version(db, model["id"], backend="ollama", ref="llama3.2:1b", system_prompt="S1",
                                 params={"temperature": 0.2})
    v2 = registry.create_version(db, model["id"], backend="ollama", ref="qwen2.5:3b", system_prompt="S2")
    assert (v1["number"], v2["number"]) == (1, 2)

    # first version is promoted automatically, later ones are not
    assert registry.resolve(db, "helper").version["id"] == v1["id"]
    assert registry.resolve(db, "helper@prod").ref == "llama3.2:1b"
    assert registry.resolve(db, "helper@latest").version["id"] == v2["id"]
    assert registry.resolve(db, "helper@v2").system_prompt == "S2"
    assert registry.resolve(db, "helper@1").params == {"temperature": 0.2}

    registry.promote_version(db, model["id"], v2["id"])
    assert registry.resolve(db, "helper").version["id"] == v2["id"]

    # deleting the prod version falls back to the newest remaining one
    registry.delete_version(db, v2["id"])
    assert registry.resolve(db, "helper").version["id"] == v1["id"]


def test_raw_backend_specs(db):
    r = registry.resolve(db, "ollama:llama3.2:3b")
    assert (r.backend, r.ref, r.model) == ("ollama", "llama3.2:3b", None)
    assert registry.resolve(db, "hf:/models/x").backend == "hf"


def test_errors(db):
    with pytest.raises(registry.NotFound):
        registry.resolve(db, "missing")
    with pytest.raises(registry.Invalid):
        registry.create_model(db, "Bad Name!")
    model = registry.create_model(db, "m")
    with pytest.raises(registry.NotFound):
        registry.resolve(db, "m")  # no versions yet
    with pytest.raises(registry.Invalid):
        registry.create_version(db, model["id"], backend="ollama", ref="x", params={"bogus": 1})
    registry.create_version(db, model["id"], backend="echo", ref="x")
    with pytest.raises(registry.NotFound):
        registry.resolve(db, "m@9")
    with pytest.raises(registry.Invalid):
        registry.resolve(db, "m@abc")
    with pytest.raises(registry.Invalid):
        registry.create_model(db, "m")


def test_apply_system_prompt():
    msgs = [{"role": "user", "content": "hi"}]
    assert registry.apply_system_prompt(msgs, "") == msgs
    assert registry.apply_system_prompt(msgs, "S")[0] == {"role": "system", "content": "S"}
    merged = registry.apply_system_prompt([{"role": "system", "content": "extra"}, *msgs], "S")
    assert merged[0]["content"] == "S\n\nextra" and len(merged) == 2
