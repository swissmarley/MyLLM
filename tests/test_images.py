"""Images in chat: data: URLs, remote URLs (SSRF-safe), capture without image data."""

import asyncio
import base64
import struct
import zlib

import httpx
import pytest

from conftest import make_model
from myllm.services import images
from myllm.services.registry import Invalid


def png(width=8, height=8, rgb=(255, 0, 0)) -> bytes:
    """A solid-colour PNG, built by hand (no imaging library needed)."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    rows = b"".join(b"\x00" + bytes(rgb) * width for _ in range(height))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def data_url(raw: bytes, mime="image/png") -> str:
    return f"data:{mime};base64," + base64.b64encode(raw).decode()


def ask_with(url, text="What colour is this?"):
    return [{"role": "user", "content": [{"type": "text", "text": text},
                                         {"type": "image_url", "image_url": {"url": url}}]}]


def test_image_reaches_ollama_and_capture_keeps_no_pixels(client, fake_ollama):
    make_model(client, "vision", backend="ollama", ref="llama3.2:1b")
    raw = png()
    r = client.post("/v1/chat/completions", headers={"X-MyLLM-Capture": "1"},
                    json={"model": "vision", "messages": ask_with(data_url(raw))})
    assert r.status_code == 200, r.text
    sent = fake_ollama.chats[-1]["messages"][-1]
    assert sent["content"] == "What colour is this?" and sent["images"] == [base64.b64encode(raw).decode()]
    item = client.get("/api/interactions?rated=any").json()[0]
    assert item["messages"][-1]["content"] == "What colour is this? [image]"
    assert "images" not in item["messages"][-1] and "image_urls" not in item["messages"][-1]


def test_ollama_style_images_and_echo_backend(client):
    make_model(client, "bot")
    raw = base64.b64encode(png()).decode()
    r = client.post("/v1/chat/completions", json={"model": "bot", "messages": [
        {"role": "user", "content": "look", "images": [raw, raw]}]})
    assert r.json()["choices"][0]["message"]["content"] == "[demo] look (+2 images)"


@pytest.mark.parametrize("url,message", [
    ("data:image/png;base64,@@@not-base64@@@", "not valid base64"),
    (data_url(b"just some text, not an image", "image/png"), "not a PNG"),
    ("data:image/png,rawbytes", "must be base64"),
    ("http://127.0.0.1:9/secret.png", "public addresses"),
    ("http://localhost/admin.png", "public addresses"),
    ("ftp://example.com/x.png", "Only http(s)"),
])
def test_bad_images_are_rejected_before_answering(client, url, message):
    make_model(client, "bot")
    r = client.post("/v1/chat/completions", json={"model": "bot", "stream": True, "messages": ask_with(url)})
    assert r.status_code == 400 and message in r.json()["error"]["message"], r.text


def test_image_limits_and_backends(client, settings):
    make_model(client, "bot")
    many = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": data_url(png())}}] * 17}]
    assert client.post("/v1/chat/completions", json={"model": "bot", "messages": many}).status_code == 400
    settings.max_image_mb = 0  # anything is too big now
    assert "larger" in client.post("/v1/chat/completions", json={
        "model": "bot", "messages": ask_with(data_url(png()))}).json()["error"]["message"]
    settings.max_image_mb, settings.image_urls = 20, "off"
    r = client.post("/v1/chat/completions", json={"model": "bot", "messages": ask_with("https://example.com/a.png")})
    assert r.status_code == 400 and "disabled" in r.json()["error"]["message"]
    model = client.get("/api/models").json()[0]
    client.post(f"/api/models/{model['id']}/versions", json={"backend": "hf", "ref": "/nowhere", "promote": True})
    r = client.post("/v1/chat/completions", json={"model": "bot", "messages": ask_with(data_url(png()))})
    assert r.status_code == 400 and "vision model served by Ollama" in r.json()["error"]["message"]


def test_remote_fetch_follows_redirects_and_checks_each_hop(monkeypatch):
    checked = []

    async def fake_check(host, port):
        checked.append(host)
        if host == "internal.example":
            raise Invalid("Image URLs must point to public addresses")

    monkeypatch.setattr(images, "_check_public", fake_check)
    raw = png()

    def handler(request):
        if request.url.host == "cdn.example" and request.url.path == "/start.png":
            return httpx.Response(302, headers={"location": "https://img.example/real.png"})
        if request.url.host == "img.example":
            return httpx.Response(200, content=raw)
        if request.url.path == "/sneaky.png":
            return httpx.Response(302, headers={"location": "http://internal.example/admin"})
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    got = asyncio.run(images.fetch_image("https://cdn.example/start.png", 1024**2, transport=transport))
    assert got == raw and checked == ["cdn.example", "img.example"]
    with pytest.raises(Invalid, match="public"):  # a redirect into the private network is refused too
        asyncio.run(images.fetch_image("https://cdn.example/sneaky.png", 1024**2, transport=transport))
    with pytest.raises(Invalid, match="larger"):
        asyncio.run(images.fetch_image("https://img.example/real.png", 10, transport=transport))
    with pytest.raises(Invalid, match="HTTP 404"):
        asyncio.run(images.fetch_image("https://cdn.example/missing.png", 1024**2, transport=transport))
