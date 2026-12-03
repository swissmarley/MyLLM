#!/usr/bin/env python3
"""Load test for a MyLLM server (or any OpenAI-compatible endpoint).

    python scripts/loadtest.py --base-url http://localhost:8000/v1 --key sk-myllm-... --model my-assistant \
        --requests 200 --concurrency 20 --stream-ratio 0.5 --max-tokens 64

Reports successes, errors by kind, latency percentiles, time to first token (streaming) and throughput.
Only needs httpx (installed with MyLLM).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import time
from collections import Counter

import httpx

PROMPTS = [
    "Say hello in one short sentence.",
    "What is 12 times 7?",
    "Name a colour of the rainbow.",
    "Give me one word that rhymes with 'light'.",
    "What is the capital of Italy?",
]


def pct(values: list[float], p: float) -> float:
    if not values:
        return float("nan")
    values = sorted(values)
    k = max(0, min(len(values) - 1, round(p / 100 * (len(values) - 1))))
    return values[k]


async def one_request(client: httpx.AsyncClient, args, stream: bool, results: dict) -> None:
    body = {"model": args.model, "max_tokens": args.max_tokens, "stream": stream,
            "messages": [{"role": "user", "content": random.choice(PROMPTS)}]}
    if args.temperature is not None:
        body["temperature"] = args.temperature
    started = time.perf_counter()
    try:
        if not stream:
            r = await client.post("/chat/completions", json=body)
            if r.status_code != 200:
                results["errors"][f"HTTP {r.status_code}"] += 1
                return
            data = r.json()
            results["tokens"] += data.get("usage", {}).get("completion_tokens", 0)
        else:
            first = None
            text_chunks = 0
            async with client.stream("POST", "/chat/completions", json=body) as r:
                if r.status_code != 200:
                    await r.aread()
                    results["errors"][f"HTTP {r.status_code}"] += 1
                    return
                async for line in r.aiter_lines():
                    if not line.startswith("data: ") or line == "data: [DONE]":
                        continue
                    chunk = json.loads(line[6:])
                    if chunk.get("error"):
                        results["errors"]["stream error: " + str(chunk["error"].get("message"))[:60]] += 1
                        return
                    delta = (chunk.get("choices") or [{}])[0].get("delta", {})
                    if delta.get("content") or delta.get("reasoning_content"):
                        text_chunks += 1
                        if first is None:
                            first = time.perf_counter() - started
            results["tokens"] += text_chunks
            if first is not None:
                results["ttft"].append(first)
        results["latency"].append(time.perf_counter() - started)
        results["ok"] += 1
    except httpx.HTTPError as exc:
        results["errors"][type(exc).__name__] += 1


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--key", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument("--stream-ratio", type=float, default=0.5, help="share of streaming requests (0..1)")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args()

    results = {"ok": 0, "errors": Counter(), "latency": [], "ttft": [], "tokens": 0}
    semaphore = asyncio.Semaphore(args.concurrency)
    limits = httpx.Limits(max_connections=args.concurrency + 5, max_keepalive_connections=args.concurrency)
    async with httpx.AsyncClient(base_url=args.base_url.rstrip("/"), timeout=args.timeout, limits=limits,
                                 headers={"Authorization": f"Bearer {args.key}"}) as client:
        async def guarded(i: int) -> None:
            async with semaphore:
                await one_request(client, args, random.random() < args.stream_ratio, results)

        started = time.perf_counter()
        await asyncio.gather(*(guarded(i) for i in range(args.requests)))
        elapsed = time.perf_counter() - started

    lat = results["latency"]
    print(f"requests: {args.requests}  concurrency: {args.concurrency}  model: {args.model}")
    print(f"ok: {results['ok']}  errors: {sum(results['errors'].values())} {dict(results['errors']) or ''}")
    print(f"wall time: {elapsed:.1f}s  throughput: {results['ok'] / elapsed:.1f} req/s  "
          f"~{results['tokens'] / elapsed:.1f} tokens/s")
    if lat:
        print(f"latency  p50 {pct(lat, 50):.3f}s  p95 {pct(lat, 95):.3f}s  p99 {pct(lat, 99):.3f}s  "
              f"max {max(lat):.3f}s  mean {statistics.mean(lat):.3f}s")
    if results["ttft"]:
        print(f"time to first token (streaming)  p50 {pct(results['ttft'], 50):.3f}s  "
              f"p95 {pct(results['ttft'], 95):.3f}s")
    return 0 if not results["errors"] else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
