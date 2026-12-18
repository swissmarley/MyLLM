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
| **Serve** | OpenAI-compatible `/v1/chat/completions` (streaming, tool calling, images, reasoning), `/v1/completions`, `/v1/embeddings`, `/v1/models`, API keys, usage tracking. Models run in Ollama, transformers, or an **inference server** such as vLLM, SGLang or llama.cpp. |
| **Train** | LoRA / QLoRA / full fine-tuning on your data, run on this server or – with one click – as a **remote bundle** for a free or rented GPU. Results are imported back as a new version. |
| **Evaluate** | Run evaluation sets against several versions side by side: reference scores (exact / contains / token-F1), rule checks (contains / regex / length) and an optional **LLM judge**. |
| **Iterate** | Chats from the playground (and, if you enable it, from the API) are saved; rate them 👍/👎 or write the ideal answer, turn them into a dataset, fine-tune, evaluate, and **auto-promote** the new version only if it beats production. |
| **Run 24/7** | Docker Compose with restart policies and health checks, or a native install on Linux, macOS or Windows that starts at login and restarts after crashes. One-command backups. |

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

Linux and macOS:

```bash
./scripts/install.sh            # add --train for local fine-tuning, --autostart to start it at login
.venv/bin/myllm serve           # http://localhost:8000
.venv/bin/myllm token           # admin token
```

Windows (PowerShell, in the repository folder):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\install.ps1    # add -Train for local fine-tuning, -Autostart
.venv\Scripts\myllm serve                                      # http://localhost:8000
.venv\Scripts\myllm token                                      # admin token
```

Requirements: Python 3.10+ (3.12 recommended), [Ollama](https://ollama.com/download) running locally (or set
`MYLLM_OLLAMA_URL`), and git if you fine-tune on this machine (it downloads llama.cpp's GGUF converter). Without
Docker the server only listens on this computer (`127.0.0.1`); set `MYLLM_HOST=0.0.0.0` to open it to your network.
Running the installer again updates an existing installation.

### Windows 10/11

A native install is the simplest way to use an NVIDIA GPU on a Windows PC or gaming laptop: Ollama and the
trainer both use it directly.

1. Install [Python 3.12](https://www.python.org/downloads/windows/) (tick *Add python.exe to PATH*),
   [Git](https://git-scm.com/download/win) and [Ollama](https://ollama.com/download/windows) – or
   `winget install -e --id Python.Python.3.12`, `winget install -e --id Git.Git`, `winget install -e --id Ollama.Ollama`.
   Ollama starts by itself when you log in.
2. Clone this repository and run, in PowerShell:
   `powershell -ExecutionPolicy Bypass -File scripts\install.ps1 -Train -Autostart`
   * `-Train` installs PyTorch with CUDA when `nvidia-smi` finds an NVIDIA GPU – the newest CUDA build your
     driver supports (`-TorchIndex cu128` picks one) – plus bitsandbytes for QLoRA. Update the NVIDIA driver
     first: new PyTorch releases are only built for recent CUDA versions.
   * `-Autostart` creates a scheduled task, *MyLLM*, that starts the server when you log in (also on battery,
     no time limit) and restarts it 5 seconds after it stops. Log: `data\myllm.log`. Stop / start it with
     `Stop-ScheduledTask MyLLM` / `Start-ScheduledTask MyLLM`; remove it with `install.ps1 -RemoveAutostart`.
3. Open <http://localhost:8000> and sign in with the token from `.venv\Scripts\myllm token`.

Settings (`MYLLM_*`, `HF_TOKEN`, …) are user environment variables, e.g. `setx HF_TOKEN hf_...`; restart the task
afterwards. With little GPU memory (8 GB on a laptop RTX 4060, for example) MyLLM unloads Ollama's models from the
GPU before a training job starts, so the two don't compete for it (`MYLLM_FREE_GPU_FOR_TRAINING=false` turns this
off). 8 GB is tight for training: at best QLoRA on models up to about 4B parameters with 1024-token sequences
(not yet confirmed on a real 8 GB GPU), while Qwen3.5-9B in 4-bit does not fit at all (see *Rough GPU memory
needs* under *Fine-tuning* for what was measured). Train bigger models on a rented GPU with a remote bundle. A laptop that goes to sleep stops
serving: change the power settings if other devices use it.

Docker Desktop (WSL 2 backend) works too, including the GPU compose file if Docker Desktop's GPU support is set up,
but the native install avoids the extra virtual machine and its memory.

### macOS

Install natively: Docker on a Mac cannot use the Apple GPU, so Ollama in a container would run on the CPU only.

```bash
brew install python@3.12 git      # Homebrew: https://brew.sh – or Python from python.org
./scripts/install.sh --train --with-ollama --autostart
```

`--with-ollama` installs Ollama with Homebrew and starts it as a background service (or install the
[Ollama app](https://ollama.com/download/mac) instead). `--autostart` adds a LaunchAgent
(`~/Library/LaunchAgents/com.myllm.server.plist`) that starts MyLLM at login and restarts it if it stops; log:
`~/Library/Logs/MyLLM/myllm.log`; remove it with `./scripts/install.sh --remove-autostart`. The LaunchAgent gets
the `MYLLM_*` and `HF_*` variables of the shell you ran the installer from: export them and run it again to change
them. Fine-tuning uses the Apple GPU (MPS) with LoRA; QLoRA needs an NVIDIA GPU.

### Linux

`./scripts/install.sh --autostart` installs a systemd user service (`systemctl --user status myllm`, log:
`journalctl --user -u myllm`); `sudo loginctl enable-linger $USER` keeps it running while you are logged out.
For a system-wide service under its own user, see `deploy/myllm.service`. With `--train` the installer adds
bitsandbytes (QLoRA) when an NVIDIA GPU is present, and the CPU build of PyTorch when there is none.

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
| `gpu:Qwen/Qwen3-8B` | a raw model of the [inference service](#inference-services-vllm-sglang-llamacpp-lm-studio-cloud-apis) named `gpu` |

The version's system prompt is prepended to the conversation (a system message in the request is appended to it),
and its default parameters (`temperature`, `top_p`, `top_k`, `min_p`, `max_tokens`, `stop`, `seed`,
`repeat_penalty`, `num_ctx`, `reasoning_effort`, …) apply unless the request overrides them. Each response carries an `X-MyLLM-Model-Version` header
naming the exact version that answered.

Works with Open WebUI, LibreChat, Continue, n8n, LangChain, LlamaIndex and anything else that speaks the OpenAI API.
Interactive API docs: <http://localhost:8000/docs>.

**Tool calling** (models that support tools – Qwen 2.5+, Llama 3.1+, Gemma 4, … – served by Ollama or an
inference service): send `tools`
and optionally `tool_choice` (`auto`, `none` or `{"type": "function", "function": {"name": …}}`) exactly as with
OpenAI. The model answers with `tool_calls` (`finish_reason: "tool_calls"`, also when streaming); run the tool
and send its result back as a `{"role": "tool", "tool_call_id": …, "content": …}` message. Agent frameworks work
unchanged. Tool conversations are not turned into training data.

**Images** (vision models served by Ollama or an inference service, e.g. Gemma 4, Qwen3.5/3.8): use OpenAI's content parts
`{"type": "image_url", "image_url": {"url": …}}` with a `data:` URL or an `http(s)` URL, which MyLLM downloads
itself (public addresses only, redirects re-checked, at most `MYLLM_MAX_IMAGE_MB` per image and 16 per request).
The playground has a 📎 button. Saved chats keep the text and an `[image]` marker, never the pixels.

**Reasoning models** (Qwen3.x, Gemma 4, …) return their thinking separately as `reasoning_content`; switch it off
with `"reasoning_effort": "none"` or `"think": false` (see below).

---

## Inference services (vLLM, SGLang, llama.cpp, LM Studio, cloud APIs)

Ollama is the easiest way to run models. For a GPU server with many users, the newest model families on day one or
the highest throughput, a dedicated inference server is often better. MyLLM connects to any server that speaks the
OpenAI API and gives its models everything Ollama's get: versions with system prompts and parameters, evaluations,
saved chats, API keys and usage tracking. Your apps keep talking to MyLLM; which machine answers is a detail of
the version.

| Kind | Server | What MyLLM adapts |
|---|---|---|
| `vllm` | [vLLM](https://docs.vllm.ai) | `top_k`, `min_p`, `repetition_penalty` and `chat_template_kwargs` are passed on; **LoRA adapters are deployed at runtime** |
| `sglang` | [SGLang](https://docs.sglang.ai) | the same, LoRA adapters included |
| `llamacpp` | llama.cpp's `llama-server` | the sampling extras; the reasoning effort goes in `chat_template_kwargs` |
| `lmstudio` | LM Studio | standard fields |
| `tgi` | Hugging Face TGI | standard fields, no `reasoning_effort` |
| `openai` | OpenAI and compatible cloud APIs | `max_tokens` is sent as `max_completion_tokens` |
| `other` | anything else OpenAI-compatible | standard fields |
| `auto` (default) | – | recognised from `/v1/models`: vLLM (its Python and its Rust front end), SGLang and llama.cpp say who they are, anything else is `other` |

Add a service under **Inference services** in the dashboard (it shows how to start each server), with
`POST /api/services`, or in the environment:

```bash
MYLLM_SERVICES="gpu:vllm=http://192.168.1.50:8001,cloud:openai=https://api.example.com/v1"
MYLLM_SERVICE_CLOUD_API_KEY=sk-...   # optional, per service
```

Entries are `name=url` or `name:kind=url`, separated by commas (a URL without a path gets `/v1`). Services from the
environment are kept in sync at every start and are read-only in the dashboard. A service's models are then
addressed as `<service>:<model id>` (as listed by its `/v1/models`), raw like `ollama:…`, or used as the base of
a model's versions in the dashboard. `/v1/models` lists the models of every service that is reachable.

* **Everything passes through**: streaming, tool calls (also when streamed in pieces), images (as `image_url`
  parts), embeddings, and reasoning (`reasoning_content`, also sent back in multi-turn conversations).
* **Reasoning**: `reasoning_effort` (`none`, `low`, `medium`, `high`, …) and `"think": false` are translated
  for each server. Chat templates with a plain on/off switch (Qwen 3.x, GLM, Gemma 4) also get
  `chat_template_kwargs.enable_thinking`: vLLM sets it itself from the effort (only `none` turns thinking off,
  after applying its `--reasoning-effort-map`), MyLLM sets it for SGLang and llama.cpp. Send
  `chat_template_kwargs` for any other switch of a model's chat template. A model may know only some efforts
  (Qwen 4: `off`, `low`, `high`, `xhigh`): when the server refuses one, MyLLM asks again with the closest one
  the model knows (`medium` → `high`, `minimal` → `low`, `max` → `xhigh`) and says so once in its log. Start
  vLLM with `--reasoning-effort-map` to choose the mapping yourself.
* **Defaults per service**: the `extra_body` option adds fields to every request to that service (for example
  `{"top_k": 20}`); fields of the request win. `timeout` sets how long to wait for it.
* **API keys** of services are stored in MyLLM's database (and so in backups), sent only to their service, and
  never shown in full again.

**Starting vLLM** (Linux with an NVIDIA GPU), for example:

```bash
pip install vllm
VLLM_ALLOW_RUNTIME_LORA_UPDATING=True vllm serve Qwen/Qwen3-8B --port 8001 \
  --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3 \
  --enable-lora --max-lora-rank 64
```

The tool-call and reasoning parsers depend on the model family (see vLLM's recipes); without them tools and
reasoning come back as plain text. The last line and the environment variable are only needed for fine-tuned
adapters.

vLLM compiles some of its GPU kernels (Triton, FlashInfer) when it starts a model, so the machine needs a C
compiler and Python's headers (`sudo apt install gcc python3-dev` on Debian and Ubuntu). Without them vLLM stops
with `RuntimeError: Failed to find C compiler`; slim container images and rented GPU boxes often lack both. On a
fresh machine the first start with `--enable-lora` also compiles the LoRA kernels: Qwen3-0.6B took over 3½ minutes
on a 4-core GPU box (vLLM 0.36 nightly), so wait until `/v1/models` answers before deploying adapters.

From vLLM 0.36, text-only models are served by a new Rust front end; MyLLM recognises it as vLLM, and it has the
same endpoints for LoRA adapters. LoRA deployment has been tried with the Python front end, though: if adapters
misbehave on the Rust one, start vLLM with `VLLM_USE_RUST_FRONTEND=0` to get the Python front end back.

**Qwen 4** needs a vLLM newer than 0.35 (in December 2026, the nightly build) and its own parsers:

```bash
uv pip install -U vllm --torch-backend=auto --extra-index-url https://wheels.vllm.ai/nightly
vllm serve Qwen/Qwen4-35B-A3B-FP8 --port 8002 --trust-remote-code --max-model-len 32768 \
  --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 \
  --reasoning-effort-map '{"minimal": "low", "medium": "high", "max": "xhigh"}'
```

Verified on a rented NVIDIA L40S (48 GB, December 2026) with vLLM 0.36.0rc1 (nightly) and the FP8 checkpoint,
as a MyLLM service: reasoning on (the default and `low`) and off (`reasoning_effort: "none"` and
`"think": false`), streaming, tool calls (also streamed) and the answer after the tool's result, a question about
an image, a model version with a system prompt in Italian, and an evaluation. One request ran at 98 tokens/s,
eight at once at 450 in all, and MyLLM added 3 ms to the latency (0.154 s straight to vLLM, 0.157 s through
MyLLM). The weights take 36 GB of the GPU, which left room for about 100,000 tokens of KV cache with
`--gpu-memory-utilization 0.93`. Started without the effort map, vLLM refused `medium`; MyLLM now asks again
with `high`, as described above. The same model from Ollama 0.40.23 (`qwen4:35b-a3b`) worked through MyLLM too:
thinking on and off, streaming at ~150 tokens/s, tool calls and images; a training job on the same GPU first
unloaded it from Ollama.

**No NVIDIA GPU at hand?** vLLM's official CPU image (Linux, x86-64; best with AVX-512, AVX2 has fewer features)
runs small models slowly, but well enough to try all of this. Tested with vLLM 0.35 and Qwen3-0.6B on 4 CPU cores
with AVX-512: a LoRA fine-tune deployed at runtime, reasoning on and
off, tool calls (also streamed), evaluations; 7–13 tokens/s for one request, 32–41 for four at once, and MyLLM's
own latency was within the noise (10 ms at most):

```bash
docker run --rm --network host --shm-size 2g -v ~/.cache/huggingface:/root/.cache/huggingface \
  -v "$PWD/data:$PWD/data" -e VLLM_ALLOW_RUNTIME_LORA_UPDATING=True vllm/vllm-openai-cpu:v0.35.0-x86_64 \
  Qwen/Qwen3-0.6B --port 8001 --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3 \
  --enable-lora --max-lora-rank 64
```

Run it from the folder MyLLM runs in: `-v "$PWD/data:$PWD/data"` shows MyLLM's data folder to the container at
the same path, so it finds the adapters MyLLM deploys.

**Fine-tuned adapters on vLLM / SGLang.** Pick the service as *Deploy to* when you fine-tune with LoRA or QLoRA:
the adapter is not merged or converted, it is copied to `<data>/models/<model>/v<N>-adapter` and loaded into the
running server as `myllm-<model>-v<N>`, in seconds. The server keeps running its base model and serves every
adapter on top of it, so the adapter must be trained on that same base model (MyLLM warns when it is not). The
same works for *Import trained weights* with the `myllm-artifacts.tar.gz` of a remote run, or any PEFT adapter.
What the server needs:

* vLLM: `--enable-lora`, `VLLM_ALLOW_RUNTIME_LORA_UPDATING=True`, and `--max-lora-rank` at least your LoRA rank `r`
  (vLLM's default is 16). SGLang: `--enable-lora --max-lora-rank 64 --lora-target-modules all`.
* It must be able to read the adapter folder: run it on the same machine, or set the service's `adapter_root`
  option to where MyLLM's data folder is mounted on its side (for example `/data` for a container started with
  `-v ./data:/data`).

When the server restarts it forgets its adapters; MyLLM loads them again on their first request. Deleting a
version unloads its adapter.

---

## Fine-tuning

The trainer (`myllm/training/train.py`) is a single standalone script around 🤗 transformers + PEFT:

* **LoRA** (default) – trains small adapter matrices, then merges them into the base model (or deploys them as
  they are to a [vLLM / SGLang service](#inference-services-vllm-sglang-llamacpp-lm-studio-cloud-apis)).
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
GGUF imports everywhere (and Ollama picks up the chat template from it). Ollama 0.40 no longer accepts LoRA
adapters, so the adapter is always merged first. The converter is downloaded once with `git` (a ~5 MB sparse
checkout) into `<data>/tools/llama.cpp`. Every import is then **tried once** (a one-token answer), because Ollama
accepts files it cannot run and would only fail at the first chat. If conversion or that try fails, MyLLM tries
Ollama's direct safetensors import, and as a last resort serves the folder with transformers (`hf` backend) – the
job page says which path was taken and why. You can also convert any model folder by hand:
`python myllm/training/train.py --gguf-only path/to/model --outtype q8_0`.

* **Memory for the GGUF export**: llama.cpp's converter expands the largest tensor to float32, so it needs far
  more RAM than the model's size suggests – Gemma 4 E2B (10 GB on disk) needs ~16 GB. MyLLM estimates this from
  the file headers, compares it with the free memory (and a container's memory limit) and refuses up front instead of letting the kernel kill a process; the model is then served
  with transformers. Convert on a bigger machine (a remote training bundle does it on the GPU box) or set
  `MYLLM_GGUF_IGNORE_MEMORY=1` to try anyway.
* **Precision**: *auto* uses bf16/fp16 on GPUs and fp32 on CPU, unless fp32 would not fit in RAM – then bf16
  (that is how Gemma 4 E2B fine-tunes on a 15 GB CPU-only machine). It can be forced in the training form.
* **On a GPU** the base model is loaded straight into GPU memory, and the adapter is merged there when the model
  fits – rented GPU boxes often have less RAM than GPU memory. Merged models are saved in 4 GB shards.
* **Test prompts**: up to 8 prompts answered by the trained model at the end of the job, shown on the job page –
  a quick look at what it learned before you evaluate or promote it.
* **Mix your data**: a dataset that only teaches one thing (say, the assistant's name) makes small models answer
  with that to *everything* – a Gemma 4 E2B trained only on persona lines replied "My name is Marlowe" to
  "What is the capital of France?". Add ordinary question/answer pairs next to the new behaviour.

Attach an evaluation set and tick *auto-promote*: the new version is evaluated against production and promoted
only if it scores at least as well.

Rough GPU memory needs (batch size 1–4, 1–2k token sequences): LoRA on 0.5–1.5B models fits a free 16 GB T4;
QLoRA on 7–8B models needs ~10–16 GB; LoRA in 16-bit on 7–8B models needs ~24 GB+; full fine-tuning needs
several times more. CPU training only makes sense for toy models.

The vocabulary counts as much as the parameters. The loss needs a score for every token of the vocabulary at
every position: in float32 that is about 1 GB per 1024-token sequence for Qwen3.5/3.8 (248K tokens) and Gemma 4
(262K). The trainer therefore computes the loss in chunks when those scores would take more than 5% of the GPU's
memory: the same loss and gradients, but for a 248K vocabulary and 1024 tokens that step needs 0.4 GB instead of
2.7 GB (measured on a CPU). `chunked_loss` in the training request or a bundle's `config.json` sets it: `"auto"`
(the default), `true` or `false`.

Measured on a rented GPU limited to 7 GiB, to stand in for an 8 GB laptop GPU (December 2026): Qwen3.5-9B in
4-bit needs 7.2 GiB for its weights alone, so it does not fit. LoRA on Qwen3.5-2B and QLoRA on Qwen3.5-4B (1024 tokens,
batch size 1) loaded but ran out of memory in the loss, with 6.2–6.4 GiB in use and another 1 GB asked for its
scores. That was before the loss in chunks; whether they fit with it has not been measured on a GPU yet.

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
* **Training data without reasoning** is formatted with thinking off, the way the model is asked when served
  with `"think": false`: each answer follows an empty `<think></think>` block, without the system preamble that
  Qwen3.8's template adds in thinking mode ("Reasoning effort is set to xhigh…"). The answers shown right after
  training are generated the same way. MyLLM's datasets keep each message's role and content only; if you run
  the trainer yourself on a JSONL whose assistant turns carry `reasoning_content`, those conversations keep the
  template's default (thinking on) and their reasoning is trained too.
* **Sizes**: Gemma 4 comes as E2B, E4B, 12B, 26B-A4B (MoE) and 31B; Qwen3.8 starts at 27B. Gemma 4 E2B/E4B run
  in Ollama on a CPU; Qwen3.8-27B needs ~17 GB (4-bit) to serve and a 48 GB GPU for QLoRA.
* **No MTP block in fine-tunes**: Qwen3.5/3.8 checkpoints include a multi-token-prediction block that
  transformers drops when loading, so fine-tunes do not have it. MyLLM tells the converter (`--no-mtp`); without
  that, the GGUF announces a layer that is not there and older llama.cpp builds refuse it.
* **No compiled kernels from the Hub**: on a GPU, transformers 5 swaps some layers for "hub kernels" that it
  downloads from the Hugging Face Hub while loading a model. MyLLM keeps the models' own PyTorch layers
  (`USE_HUB_KERNELS=0`) for training and for the transformers backend: the kernels are optional speed-ups with
  their own Python dependencies, and loading Qwen3.8-27B on a rented L40S failed because one of them
  (`kernels-community/mamba-ssm`) needs `einops`. Qwen3.8's linear-attention layers then run on the reference
  PyTorch code, which transformers warns is slower. Set `USE_HUB_KERNELS=1` in the server's environment to use
  the kernels anyway.
* **Ollama version**: keep Ollama up to date. The official models need Ollama 0.30.9+ (Gemma 4), 0.30.0+
  (Qwen3.5/3.6) and 0.32.12+ (Qwen3.8). On an older Ollama, MyLLM gives Qwen3.8 fine-tunes the `qwen3.5` format
  and says so on the job: Ollama 0.32.11 accepts the name `qwen3.8` but then fails every chat with
  `unknown renderer "qwen3.8"`. The GGUF file has to match too: tested with Ollama 0.32.11, a Gemma 4 GGUF from
  the current converter works, while a Qwen3.8 one cannot be read (the tensor layout changed in llama.cpp since).
  MyLLM notices this at import and serves the model with transformers instead. Setting `MYLLM_LLAMA_CPP_REF` to
  the llama.cpp commit inside that Ollama (`/usr/lib/ollama/llama-server --version` in its container prints it;
  `0b1bad14f` for 0.32.11) made the Qwen3.8 export work there, but that older converter could not read Gemma 4's
  current configuration – updating Ollama fixes both.

Verified with real Ollama 0.40.19: `gemma4:e2b` chat/streaming/reasoning/tool calling/images through MyLLM, and
for both architectures (real configs and tokenizers, tiny random weights) the whole path LoRA → merge → GGUF →
Ollama import with the right renderer → chat (`tests/test_integration_real.py`); the same with Ollama 0.32.11 as
described above. A real Gemma 4 E2B LoRA fine-tune ran on CPU (bf16) and was served with transformers (its GGUF
export needs ~16 GB of RAM).

**Verified on a GPU** (a rented NVIDIA L40S, 48 GB, December 2026): a LoRA fine-tune of the real Gemma 4 E4B
weights through MyLLM's API – 84 mixed examples (a new name for the assistant plus ordinary questions, in English
and Italian), 3 epochs (63 steps) in 47 s, merge on the GPU, q8_0 GGUF (7.4 GB) in under a minute, import into
Ollama 0.40.21 with the `gemma4` renderer, evaluation and auto-promotion. The served model answered all 8 test
questions it had never seen correctly (its new name, asked in new ways in English and Italian, and general
knowledge: Tokyo, 144, Jupiter, Manzoni); streaming and tool calling worked, at ~108 tokens/s. The whole job took
5½ minutes and the box was billed for about 6.

On the same kind of box, a QLoRA fine-tune of the real Qwen3.8-27B weights (4-bit NF4, LoRA r=16 on all linear
layers of the language model, 117 M trainable parameters) with the same 84 examples: the model loaded in 51 s,
2 epochs (42 steps) took 83 s using about 30 GB of GPU memory, the merge ran on the CPU in about a minute (the
bf16 model, about 55 GB, does not fit in 48 GB), the q8_0 GGUF (28.6 GB) took 2½ minutes and the import into
Ollama 0.40.21 with the `qwen3.8` renderer 2¼ minutes. The served model again answered all 8 unseen test
questions correctly, streaming and tool calling worked, at ~24.5 tokens/s. The job took 10½ minutes; the box was
billed for about 11 (the weights were already in the box's cache from a first attempt, which had stopped on the
hub kernels described above). The answers printed right after training drifted into reasoning: the trainer then
used the template's default, thinking on; it now formats answers without reasoning with thinking off, as
described above.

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
reference, averaged with the rule checks. Answers are generated at temperature 0 and capped at 512 tokens, so a
model that rambles cannot hold up the job; a version with its own `max_tokens` keeps it.

**Choosing a judge**: use a model at least as strong as the ones it grades, ideally a bigger one. Measured on a
small general-knowledge set with a reference answer per question: `qwen2.5:0.5b` gave 10/10 to plainly wrong
answers, so it is useless as a judge; `gemma4:e2b` grades correct answers reliably (10/10, short ones included)
but is lenient with some wrong ones (a wrong number got 4/10, a wrong planet 7/10, a wrong author 1/10). The evaluation page shows each raw
judge reply next to its score, so you can check how your judge behaves before trusting its averages.

---

## Running it 24/7

* **Restarts** – both containers use `restart: unless-stopped` and health checks, so they come back after
  crashes and reboots. Without Docker, `install.sh --autostart` / `install.ps1 -Autostart` do the same with
  systemd, launchd or the Windows Task Scheduler (see *Quick start without Docker*), or use
  `deploy/myllm.service` for a system-wide systemd service.
  Job state is stored in SQLite: queued jobs survive restarts, a job interrupted by a restart is marked failed
  ("Interrupted because the server was stopped") and can be retried with one click. A training process whose
  server died stops by itself instead of holding the GPU.
* **Access from anywhere** – by default the port is bound to `127.0.0.1`. Safe options to reach it remotely:
  [Tailscale](https://tailscale.com) (private network between your devices; `tailscale serve 8000` adds HTTPS),
  or a Cloudflare Tunnel / a reverse proxy with HTTPS (Caddy, nginx) if you want a public URL. Set
  `MYLLM_BIND=0.0.0.0` only if you want every device on your network to reach it directly.
* **Backups** – `myllm backup` (or `docker compose exec myllm myllm backup --output /data/backup.tar.gz`) writes
  a consistent snapshot of the database, datasets, jobs and trained models. Base models in Ollama can always be
  downloaded again; your fine-tunes are inside the backup.
* **Restore / move to a new machine** – stop MyLLM, run `myllm restore backup.tar.gz` (it refuses a non-empty data
  folder unless you add `--force`, which moves the old one aside), start it again. On startup MyLLM fixes the
  stored paths and brings Ollama back in line: fine-tunes are re-imported from the GGUF files in the backup and
  base models are pulled again. The overview page shows the result (*Restore check*, with a button to run it
  again; API: `POST /api/maintenance/resync-ollama`).
* **Keep models warm** – `OLLAMA_KEEP_ALIVE` (e.g. `24h` or `-1`) controls how long models stay loaded.
* **Many users at once** – MyLLM itself is not the bottleneck: with the test backend it served 2,000 requests
  from 50 concurrent clients at ~325 req/s (p50 0.09 s) on a 4-core machine. The model is: on that CPU,
  `qwen2.5:0.5b` handled 8 concurrent chats at 1.4 req/s with a p95 of 27 s, because Ollama answers requests to a
  model one after another unless you set `OLLAMA_NUM_PARALLEL` (on a GPU with spare memory, 2–4 is a good start).
  The dashboard stayed responsive throughout (5 ms median). Measure your own setup with
  `python scripts/loadtest.py --key sk-myllm-... --model my-assistant --requests 200 --concurrency 20`.

---

## Configuration

Environment variables (all optional):

| Variable | Default | |
|---|---|---|
| `MYLLM_DATA_DIR` | `./data` (`/data` in Docker) | database, datasets, jobs, trained models |
| `MYLLM_ADMIN_TOKEN` | generated, stored in `<data>/admin_token` | dashboard + management API token |
| `MYLLM_OLLAMA_URL` | `http://localhost:11434` | Ollama server |
| `MYLLM_HOST` / `MYLLM_PORT` | `127.0.0.1` (`0.0.0.0` in Docker) / `8000` | listen address; `0.0.0.0` opens it to your network |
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
| `MYLLM_GGUF_IGNORE_MEMORY` | – | `1` converts to GGUF even when the converter is estimated not to fit in RAM |
| `MYLLM_LLAMA_CPP_DIR` | `<data>/tools/llama.cpp` | where llama.cpp's converter is downloaded |
| `MYLLM_LLAMA_CPP_REF` | default branch | llama.cpp tag, branch or commit for the converter (each one gets its own folder); pin it for reproducible exports or to match an older Ollama |
| `MYLLM_IMAGE_URLS` | `public` | images given by `http(s)` URL: `public` downloads them (public addresses only), `off` accepts only `data:` URLs |
| `MYLLM_MAX_IMAGE_MB` | `20` | largest accepted image |
| `MYLLM_FREE_GPU_FOR_TRAINING` | `true` | unload Ollama's models from the GPU before a training job that uses it |
| `MYLLM_SERVICES` | – | [inference services](#inference-services-vllm-sglang-llamacpp-lm-studio-cloud-apis) to connect: `name=url` or `name:kind=url`, comma-separated |
| `MYLLM_SERVICE_<NAME>_API_KEY` | – | API key for the service `<name>` from `MYLLM_SERVICES` |
| `HF_TOKEN`, `HF_HOME` | – | Hugging Face credentials / cache location |

## Security

* The dashboard and `/api/*` require the admin token; `/v1/*` accepts API keys (stored as SHA-256 hashes,
  shown once) or the admin token. Keys can be revoked at any time.
* Uploaded archives are extracted with path-traversal and link checks.
* API keys of inference services are stored in the database (and in backups) and never returned in full by the
  API; protect the data folder and backups accordingly.
* Image URLs in chat requests are only fetched from public addresses (no localhost, private networks or cloud
  metadata endpoints, also after redirects), with a size limit; `MYLLM_IMAGE_URLS=off` disables fetching.
* Conversations are only stored when you chat in the playground with *Save chats* on, or when you enable
  *capture* on a model. Everything stays on your machine.
* Use HTTPS (Tailscale, a tunnel or a reverse proxy) before exposing the server beyond your own machine.

---

## Command line

```
myllm serve [--host H] [--port P]   start API + dashboard (--log-file F: write the output to F)
myllm token                         print the admin token
myllm key create NAME | key list    manage API keys
myllm train --config cfg.json       run the trainer directly (same as training/train.py)
myllm backup [--output FILE]        snapshot everything into a .tar.gz
myllm restore FILE [--force]        unpack a backup into the data folder (server stopped)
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
OpenAI SDK against a live server, runs a tool-calling loop, fine-tunes the base model on CPU to learn a new name,
exports it to GGUF, imports it into Ollama, checks that the answer changed, evaluates and auto-promotes it,
repeats the remote-bundle round trip with real weights, and runs the Qwen3.8 / Gemma 4 architecture pipeline.
`MYLLM_IT_VISION_MODEL=gemma4:e2b` adds a test with a real image (~5 GB download);
`MYLLM_IT_LLAMA_CPP_REF` pins the converter for an older Ollama. Last verified with Ollama 0.40.19 (and the
architecture pipeline with 0.32.11), SmolLM2-135M-Instruct and Qwen2.5-0.5B-Instruct, transformers 5.25 and
PEFT 0.22.

```
myllm/
  app.py              FastAPI app (API + dashboard)
  api/openai.py       OpenAI-compatible /v1 endpoints
  api/admin.py        management API used by the dashboard
  backends/           ollama, hf (transformers), echo
  services/           registry (models/versions), inference, datasets, jobs, evals, remote bundles
  training/train.py   standalone LoRA/QLoRA/full fine-tuning script
  web/                dashboard (vanilla JS, no build step)
deploy/               systemd unit, macOS LaunchAgent template
scripts/              installers (install.sh: Linux/macOS, install.ps1: Windows), load test
tests/
```

## License

MIT
