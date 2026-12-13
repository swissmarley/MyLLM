"""CI check of an installed MyLLM (scripts/install.sh or install.ps1): the server answers, the admin token works,
a chat completion goes through, and with --expect-training the server sees a working PyTorch for fine-tuning."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

root = Path(__file__).resolve().parents[2]
myllm = root / ".venv" / ("Scripts/myllm.exe" if os.name == "nt" else "bin/myllm")
token = subprocess.run([str(myllm), "token"], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
base = f"http://127.0.0.1:{os.environ.get('MYLLM_PORT', '8000')}"


def call(path: str, body: dict | None = None) -> dict:
    request = urllib.request.Request(base + path, data=json.dumps(body).encode() if body else None,
                                     headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read())


for _ in range(60):  # the server may still be starting (auto-start, restart after an update or a crash)
    try:
        assert call("/healthz")["ok"]
        break
    except OSError:
        time.sleep(1)
else:
    sys.exit("the server did not answer within 60 seconds")
text = "ciao, è tutto ok? 🙂"
reply = call("/v1/chat/completions", {"model": "echo:test", "messages": [{"role": "user", "content": text}]})
answer = reply["choices"][0]["message"]["content"]
print("chat:", answer.encode("ascii", "backslashreplace").decode())
assert text in answer, answer
training = call("/api/status?refresh=true")["training"]
print("training environment:", json.dumps(training))
if "--expect-training" in sys.argv:
    assert training.get("can_train"), training
print("smoke test passed")
