# MyLLM server image.
#   CPU (default):  docker build -t myllm .
#   GPU + training: docker build -t myllm:gpu \
#                     --build-arg BASE_IMAGE=pytorch/pytorch:2.8.0-cuda12.6-cudnn9-runtime \
#                     --build-arg EXTRAS=train,qlora .
ARG BASE_IMAGE=python:3.12-slim
FROM ${BASE_IMAGE}

ARG EXTRAS=""
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MYLLM_DATA_DIR=/data \
    MYLLM_HOST=0.0.0.0 \
    MYLLM_PORT=8000 \
    HF_HOME=/data/hf-cache

# Training images need git: it downloads llama.cpp's GGUF converter the first time a fine-tune is exported to
# Ollama. (The CPU image cannot convert anyway - no torch - and imports ready-made GGUF files instead.)
RUN case ",${EXTRAS}," in *,train,*) \
      command -v git >/dev/null || (apt-get update && apt-get install -y --no-install-recommends git \
        && rm -rf /var/lib/apt/lists/*) ;; \
    esac

WORKDIR /app
COPY pyproject.toml README.md ./
COPY myllm ./myllm
# Never replace a torch that ships with the base image: its CUDA build matches the image (and your driver).
# Without this pin, pip may "upgrade" it to a wheel for a newer CUDA than your GPU driver supports.
RUN pip install --upgrade pip \
 && (pip freeze | grep -iE '^torch(==| @)' || true) > /tmp/keep-torch.txt \
 && pip install -c /tmp/keep-torch.txt ".${EXTRAS:+[$EXTRAS]}" \
 && rm /tmp/keep-torch.txt

VOLUME /data
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=4)" || exit 1
CMD ["myllm", "serve"]
