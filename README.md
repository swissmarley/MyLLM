# MyLLM

**Your own self-hosted platform to develop, fine-tune, evaluate, deploy and continuously improve your own LLMs.**
No subscriptions, no per-token fees, no rate limits: it runs on hardware you control and talks the OpenAI API,
so every app, SDK and tool that works with OpenAI works with your models.

```
          ┌────────────── continuous improvement loop ──────────────┐
          ▼                                                          │
  Develop ──► Serve (OpenAI API) ──► Collect feedback ──► Dataset ──► Fine-tune ──► Evaluate ──► Promote
  base model    /v1/chat/completions   👍 👎 ✎ corrections            LoRA/QLoRA    vs production   new prod version
  + prompt
```

| | |
|---|---|
| **Develop** | Create models on top of open-weight bases (Qwen, Llama, Gemma, Mistral, Phi…) with a system prompt and parameters. Every change is a numbered **version**; one version is **prod**. |
| **Serve** | OpenAI-compatible `/v1/chat/completions` (streaming), `/v1/completions`, `/v1/embeddings`, `/v1/models`, API keys, usage tracking. |
| **Train** | LoRA / QLoRA / full fine-tuning on your data, run on this server or – with one click – as a **remote bundle** for a free or rented GPU. Results are imported back as a new version. |
| **Evaluate** | Run evaluation sets against several versions side by side: reference scores (exact / contains / token-F1), rule checks (contains / regex / length) and an optional **LLM judge**. |
| **Iterate** | Chats from the playground (and, if you enable it, from the API) are saved; rate them 👍/👎 or write the ideal answer, turn them into a dataset, fine-tune, evaluate, and **auto-promote** the new version only if it beats production. |
| **Run 24/7** | Docker Compose with restart policies and health checks, or a systemd unit. One-command backups. |

Everything is in one Python package (FastAPI + SQLite) with a dependency-free web dashboard.

---

## What "free" means here

The software is MIT-licensed and has no usage limits, accounts or phone-home. What it cannot do is create
computing power: a model has to run on *some* machine. Your options:

* **Your own computer or a home server.** Only electricity. A recent laptop runs 1–8B models fine with Ollama;
  an NVIDIA GPU makes everything faster and lets you fine-tune locally.
* **A free-tier cloud VM** for 24/7 hosting of small models on CPU (for example Oracle Cloud's "Always Free"
  ARM instances – check the provider's current terms, they change).
* **Free GPU notebooks for training** (Google Colab, Kaggle): download a remote training bundle, run it there,
  import the result. Session lengths and quotas are set by those providers.
* **Rented GPUs** (RunPod, vast.ai, Lambda, …) when you need more power – pay only for the hours of training,
  then serve the result at home for free.

Open-weight models come with their own licences (Apache-2.0 for Qwen 2.5 and Mistral 7B, the Llama Community
License, Gemma Terms of Use, …). Check the licence of the base model before using a fine-tune commercially.

---

## Quick start with Docker (recommended)

```bash
git clone <this repo> myllm && cd myllm
cp .env.example .env                 # optional: set a fixed admin token, port, HF token…
docker compose up -d --build         # MyLLM + Ollama, restarted automatically
docker compose exec myllm myllm token   # prints the admin token
```

Open <http://localhost:8000>, sign in with the token and follow **Get started** on the overview page:

1. **Base models** → download e.g. `qwen2.5:3b` (or `llama3.2:1b` for small machines).
2. **Models** → create `my-assistant` on that base with a system prompt.
3. **Playground** → chat with it, rate answers, correct bad ones.
4. **API keys** → create a key and use the model from any OpenAI client.
5. **Datasets** → upload your data or build one from feedback.
6. **Training** → fine-tune a new version; **Evaluations** → compare it with production; promote the winner.

With an NVIDIA GPU (needs the NVIDIA Container Toolkit):

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
```

This also builds MyLLM with PyTorch + PEFT so fine-tuning runs on the same machine. The image starts from
`pytorch/pytorch:2.8.0-cuda12.6-cudnn9-runtime` and never replaces its PyTorch build, so it needs an NVIDIA
driver that supports CUDA 12.6 (driver 560 or newer; most 12.x drivers work through CUDA's minor-version
compatibility). Change `BASE_IMAGE` in `docker-compose.gpu.yml` to match an older or newer driver.

## Quick start without Docker

```bash
./scripts/install.sh            # add --train for local fine-tuning, --with-ollama to install Ollama (Linux)
.venv/bin/myllm serve           # http://localhost:8000
.venv/bin/myllm token           # admin token
```

Requirements: Python 3.10+, [Ollama](https://ollama.com/download) running locally (or set `MYLLM_OLLAMA_URL`).

---

## Using your models from code

The base URL is `http://<server>:8000/v1`; the API key is one you created in the dashboard
(the admin token works too).

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="sk-myllm-...")
reply = client.chat.completions.create(
    model="my-assistant",
    messages=[{"role": "user", "content": "Hi!"}],
)
print(reply.choices[0].message.content)
```

```bash
curl -N http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer sk-myllm-..." -H "Content-Type: application/json" \
  -d '{"model": "my-assistant", "stream": true, "messages": [{"role": "user", "content": "Hi!"}]}'
```

The `model` field selects what answers:

| `model` | Meaning |
|---|---|
| `my-assistant` or `my-assistant@prod` | the production version (newest version if none was promoted) |
| `my-assistant@3` / `my-assistant@v3` | exactly version 3 – handy for A/B tests and rollbacks |
| `my-assistant@latest` | the newest version |
| `ollama:qwen2.5:3b` | a raw Ollama model, no system prompt or parameters added |
| `hf:/path/or/hub-id` | a raw Hugging Face model served by transformers |

The version's system prompt is prepended to the conversation (a system message in the request is appended to it),
and its default parameters (`temperature`, `top_p`, `top_k`, `max_tokens`, `stop`, `seed`, `repeat_penalty`,
`num_ctx`, …) apply unless the request overrides them. Each response carries an `X-MyLLM-Model-Version` header
naming the exact version that answered.

Works with Open WebUI, LibreChat, Continue, n8n, LangChain, LlamaIndex and anything else that speaks the OpenAI API.
Interactive API docs: <http://localhost:8000/docs>.

---

## Fine-tuning

The trainer (`myllm/training/train.py`) is a single standalone script around 🤗 transformers + PEFT:

* **LoRA** (default) – trains small adapter matrices, then merges them into the base model.
* **QLoRA** – the same on a 4-bit base model; the cheapest way to tune 7–8B models (NVIDIA only).
* **Full** – updates every weight; needs a lot of GPU memory.

Only the assistant turns are trained on (the prompt tokens are masked), validation loss is tracked per epoch,
and progress/loss curves are streamed live to the dashboard.

**Where it runs**

* *On the server* – if PyTorch, transformers and PEFT are installed (`pip install -e ".[train]"` or the GPU
  Docker image). The dashboard tells you whether the server can train and which GPU it sees.
* *Anywhere else* – **Download remote bundle** produces a zip with `train.py`, your dataset, the config and
  `run.sh`. On Colab/Kaggle: upload the zip and run
  `!unzip -o myllm-train-*.zip -d job && bash job/run.sh`. On any GPU box: `bash run.sh`.
  When it finishes, every output (merged model, the same model as GGUF, LoRA adapter, metrics, progress log,
  config, training log) is packed into **one file, `myllm-artifacts.tar.gz`** – download it before the machine
  is shut down, because rented and free GPUs wipe their disks. Upload it in *Models → your model → Import
  trained weights*.

**After training** the merged model is converted to **GGUF** (8-bit `q8_0` by default) with llama.cpp's official
converter and imported into Ollama as `myllm-<model>:v<N>`, then registered as a new version. Why GGUF: recent
Ollama releases only import raw safetensors through their MLX engine, which most Linux servers don't have, while
GGUF imports everywhere (and Ollama picks up the chat template from it). The converter is downloaded once with
`git` (a ~5 MB sparse checkout) into `<data>/tools/llama.cpp`. If conversion fails, MyLLM tries Ollama's direct
safetensors import, and as a last resort serves the folder with transformers (`hf` backend) – the job page says
which path was taken. You can also convert any model folder by hand:
`python myllm/training/train.py --gguf-only path/to/model --outtype q8_0`.

Attach an evaluation set and tick *auto-promote*: the new version is evaluated against production and promoted
only if it scores at least as well.

Rough GPU memory needs (batch size 1–4, 1–2k token sequences): LoRA on 0.5–1.5B models fits a free 16 GB T4;
QLoRA on 7–8B models needs ~10–16 GB; LoRA in 16-bit on 7–8B models needs ~24 GB+; full fine-tuning needs
several times more. CPU training only makes sense for toy models.

For gated base models (Llama, Gemma) accept the licence on Hugging Face and set `HF_TOKEN`.

### Qwen3.8, Gemma 4 and other multimodal / reasoning models

* **Multimodal checkpoints** (Qwen3.5/3.6/3.8, Gemma 4) are loaded with the class the checkpoint declares, LoRA
  goes on the language model only, and the merged model keeps its vision (and audio) tower, architecture and
  processor files. The GGUF export contains the text model.
* **Ollama formatting**: these families are formatted by Ollama's built-in renderers rather than a template, so
  imports set them like the official models do – Gemma 4 → `gemma4`, Qwen3.8 → `qwen3.8` (parser `qwen3.5`),
  Qwen3.5/3.6 → `qwen3.5`. Without this an imported Gemma 4 would receive prompts without turn markers.
* **Reasoning**: their "thinking" is returned separately as `reasoning_content` and can be switched off per
  request (`"reasoning_effort": "none"` or `"think": false`) or per version (`{"think": false}` in its
  parameters). Thinking counts against `max_tokens`: with a small limit the answer can be empty.
* **Training data without reasoning** teaches the model to answer directly: Qwen3.8's template wraps each
  training answer in an empty `<think></think>` block. Include the reasoning in your data if you want to keep it.
  Qwen3.8's template also adds a default system preamble ("Reasoning effort is set to xhigh…").
* **Sizes**: Gemma 4 comes as E2B, E4B, 12B, 26B-A4B (MoE) and 31B; Qwen3.8 starts at 27B. Gemma 4 E2B/E4B run
  in Ollama on a CPU; Qwen3.8-27B needs ~17 GB (4-bit) to serve and a 48 GB GPU for QLoRA.

Verified with real Ollama 0.40.19: `gemma4:e2b` chat/streaming/reasoning through MyLLM, and for both
architectures (real configs and tokenizers, tiny random weights) the whole path LoRA → merge → GGUF → Ollama
import with the right renderer → chat (`tests/test_integration_real.py`). A fine-tune of the real Qwen3.8-27B
weights on a GPU has not been run yet.

---

## Datasets

Upload JSONL, JSON arrays or CSV. Accepted row formats:

```jsonc
{"messages": [{"role": "system", "content": "…"}, {"role": "user", "content": "…"}, {"role": "assistant", "content": "…"}]}
{"prompt": "…", "completion": "…"}                  // also response / output / answer, optional "system"
{"instruction": "…", "input": "…", "output": "…"}   // Alpaca
{"conversations": [{"from": "human", "value": "…"}, {"from": "gpt", "value": "…"}]}   // ShareGPT
```

CSV needs `prompt,completion` (or `instruction,output`) columns. Invalid rows are skipped and reported.

**Evaluation sets** use the same formats – the final answer is the reference – and can add rule checks:

```json
{"prompt": "What is our refund window?", "expected": "30 days",
 "checks": {"contains": ["30 days"], "not_contains": ["60"], "regex": "\\b30\\b", "max_chars": 400}}
```

The score of an answer is the LLM judge's grade if a judge model is selected, otherwise token-F1 against the
reference, averaged with the rule checks.

---

## Running it 24/7

* **Restarts** – both containers use `restart: unless-stopped` and health checks, so they come back after
  crashes and reboots. Without Docker use `deploy/myllm.service` (systemd, `Restart=always`).
  Job state is stored in SQLite: queued jobs survive restarts, a job interrupted by a restart is marked failed
  and can be retried with one click.
* **Access from anywhere** – by default the port is bound to `127.0.0.1`. Safe options to reach it remotely:
  [Tailscale](https://tailscale.com) (private network between your devices; `tailscale serve 8000` adds HTTPS),
  or a Cloudflare Tunnel / a reverse proxy with HTTPS (Caddy, nginx) if you want a public URL. Set
  `MYLLM_BIND=0.0.0.0` only if you want every device on your network to reach it directly.
* **Backups** – `myllm backup` (or `docker compose exec myllm myllm backup --output /data/backup.tar.gz`) writes
  a consistent snapshot of the database, datasets, jobs and trained models. Base models in Ollama can always be
  downloaded again; your fine-tunes are inside the backup.
* **Keep models warm** – `OLLAMA_KEEP_ALIVE` (e.g. `24h` or `-1`) controls how long models stay loaded.

---

## Configuration

Environment variables (all optional):

| Variable | Default | |
|---|---|---|
| `MYLLM_DATA_DIR` | `./data` (`/data` in Docker) | database, datasets, jobs, trained models |
| `MYLLM_ADMIN_TOKEN` | generated, stored in `<data>/admin_token` | dashboard + management API token |
| `MYLLM_OLLAMA_URL` | `http://localhost:11434` | Ollama server |
| `MYLLM_HOST` / `MYLLM_PORT` | `0.0.0.0` / `8000` | listen address inside the process/container |
| `MYLLM_OLLAMA_KEEP_ALIVE` | `30m` | keep-alive sent with each Ollama request |
| `MYLLM_ENABLE_HF` | `true` | serve models with transformers (`hf:` backend) |
| `MYLLM_HF_MAX_LOADED` | `1` | transformers models kept in memory at once |
| `MYLLM_ENABLE_ECHO` | `true` | the `echo` test backend (repeats your message; useful to try the platform without a model) |
| `MYLLM_EVAL_CONCURRENCY` | `2` | evaluation/import jobs running in parallel (training is always one at a time) |
| `MYLLM_REQUEST_TIMEOUT` | `600` | seconds to wait for a backend |
| `MYLLM_MAX_UPLOAD_MB` | `50000` | largest accepted model upload |
| `MYLLM_CORS_ORIGINS` | – | comma-separated origins allowed to call the API from browsers |
| `MYLLM_PYTHON` | current interpreter | Python used to run training jobs and the GGUF converter |
| `MYLLM_GGUF_TYPE` | `q8_0` | GGUF precision for Ollama exports: `q8_0`, `f16`, `bf16`, `f32`, or `none` to skip conversion |
| `MYLLM_LLAMA_CPP_DIR` | `<data>/tools/llama.cpp` | where llama.cpp's converter is downloaded |
| `MYLLM_LLAMA_CPP_REF` | default branch | llama.cpp tag/branch to download (pin it for reproducible exports) |
| `HF_TOKEN`, `HF_HOME` | – | Hugging Face credentials / cache location |

## Security

* The dashboard and `/api/*` require the admin token; `/v1/*` accepts API keys (stored as SHA-256 hashes,
  shown once) or the admin token. Keys can be revoked at any time.
* Uploaded archives are extracted with path-traversal and link checks.
* Conversations are only stored when you chat in the playground with *Save chats* on, or when you enable
  *capture* on a model. Everything stays on your machine.
* Use HTTPS (Tailscale, a tunnel or a reverse proxy) before exposing the server beyond your own machine.

---

## Command line

```
myllm serve [--host H] [--port P]   start API + dashboard
myllm token                         print the admin token
myllm key create NAME | key list    manage API keys
myllm train --config cfg.json       run the trainer directly (same as training/train.py)
myllm backup [--output FILE]        snapshot everything into a .tar.gz
```

## Development

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev]"   # add ,train to run the training tests
.venv/bin/pytest -q
```

The default test-suite runs against an in-memory fake of the Ollama API. With the `train` extra installed it
also fine-tunes a tiny randomly initialised Llama model on CPU end to end: training through the API, import into
(fake) Ollama, serving with transformers, evaluation + auto-promotion, cancellation, and the full remote-bundle
round trip.

`tests/test_integration_real.py` runs the same flows against a **real Ollama server and real Hugging Face
models** (opt-in, downloads a few hundred MB):

```bash
MYLLM_IT_OLLAMA_URL=http://127.0.0.1:11434 MYLLM_IT_HF_BASE=HuggingFaceTB/SmolLM2-135M-Instruct \
  .venv/bin/pytest -q -s tests/test_integration_real.py
```

It pulls `qwen2.5:0.5b` and `all-minilm`, chats (streaming and not) through MyLLM and through the official
OpenAI SDK against a live server, fine-tunes the base model on CPU to learn a new name, exports it to GGUF,
imports it into Ollama, checks that the answer changed, evaluates and auto-promotes it, and repeats the
remote-bundle round trip with real weights. Last verified with Ollama 0.40.19, SmolLM2-135M-Instruct and
Qwen2.5-0.5B-Instruct, transformers 5.25 and PEFT 0.22.

```
myllm/
  app.py              FastAPI app (API + dashboard)
  api/openai.py       OpenAI-compatible /v1 endpoints
  api/admin.py        management API used by the dashboard
  backends/           ollama, hf (transformers), echo
  services/           registry (models/versions), inference, datasets, jobs, evals, remote bundles
  training/train.py   standalone LoRA/QLoRA/full fine-tuning script
  web/                dashboard (vanilla JS, no build step)
deploy/               systemd unit
tests/
```

## License

MIT
