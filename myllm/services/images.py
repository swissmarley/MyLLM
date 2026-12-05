"""Images in chat messages, for vision models (Gemma 4, Qwen3.5/3.8, ...).

Accepted like OpenAI: content parts {"type": "image_url", "image_url": {"url": ...}} where the URL is a
``data:image/...;base64,...`` URL or an http(s) URL. Remote URLs are downloaded by the server, so they are
restricted: public addresses only (checked again on every redirect), a size limit, and real image files only.
Set MYLLM_IMAGE_URLS=off to accept data: URLs only.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import ipaddress
import socket
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx

from .registry import Invalid

MAX_IMAGES = 16
_REDIRECTS = (301, 302, 303, 307, 308)


def sniff(data: bytes) -> str | None:
    """The image format from its first bytes (PNG, JPEG, GIF, WebP, BMP), or None."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if data.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    if data.startswith(b"BM"):
        return "bmp"
    return None


def decode_data_url(url: str, max_bytes: int) -> bytes:
    header, _, payload = url.partition(",")
    if not header.startswith("data:") or not header.endswith(";base64"):
        raise Invalid("Image data URLs must be base64, like data:image/png;base64,iVBOR...")
    if len(payload) * 3 // 4 > max_bytes:
        raise Invalid(f"Image larger than {max_bytes // 1024**2} MB")
    try:
        return base64.b64decode("".join(payload.split()), validate=True)
    except (binascii.Error, ValueError):
        raise Invalid("The image data URL is not valid base64") from None


async def _check_public(host: str, port: int) -> None:
    try:
        infos = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror:
        raise Invalid(f"Cannot resolve the image host '{host}'") from None
    for info in infos:
        if not ipaddress.ip_address(info[4][0]).is_global:
            raise Invalid("Image URLs must point to public addresses (private, local and internal ones are refused)")


async def fetch_image(url: str, max_bytes: int, policy: str = "public",
                      transport: httpx.AsyncBaseTransport | None = None) -> bytes:
    if policy == "off":
        raise Invalid("Remote image URLs are disabled on this server (MYLLM_IMAGE_URLS=off): "
                      "send the image as a data: URL")
    current = url
    async with httpx.AsyncClient(timeout=15.0, follow_redirects=False, transport=transport) as client:
        for _ in range(4):
            parsed = urlparse(current)
            if parsed.scheme not in ("http", "https") or not parsed.hostname:
                raise Invalid("Only http(s) and data: image URLs are supported")
            await _check_public(parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80))
            async with client.stream("GET", current) as response:
                if response.status_code in _REDIRECTS and response.headers.get("location"):
                    current = urljoin(current, response.headers["location"])
                    continue
                if response.status_code != 200:
                    raise Invalid(f"Could not download the image (HTTP {response.status_code})")
                data = bytearray()
                async for chunk in response.aiter_bytes():
                    data += chunk
                    if len(data) > max_bytes:
                        raise Invalid(f"Image larger than {max_bytes // 1024**2} MB")
                return bytes(data)
        raise Invalid("Too many redirects while downloading the image")


async def load_images(messages: list[dict[str, Any]], max_bytes: int, policy: str = "public",
                      transport: httpx.AsyncBaseTransport | None = None) -> None:
    """Turn each message's ``image_urls`` into ``images``: base64 strings, as Ollama expects (in place)."""
    total = sum(len(m.get("image_urls") or []) for m in messages)
    if total > MAX_IMAGES:
        raise Invalid(f"At most {MAX_IMAGES} images per request")
    for message in messages:
        urls = message.pop("image_urls", None)
        if not urls:
            continue
        images = []
        for url in urls:
            if url.startswith("data:"):
                raw = decode_data_url(url, max_bytes)
            else:
                raw = await fetch_image(url, max_bytes, policy, transport)
            if sniff(raw) is None:
                raise Invalid("The image is not a PNG, JPEG, GIF, WebP or BMP file")
            images.append(base64.b64encode(raw).decode())
        message["images"] = images
