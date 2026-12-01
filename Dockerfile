# MyLLM server image.
#   CPU (default):  docker build -t myllm .
#   GPU + training: docker build -t myllm:gpu \
#                     --build-arg BASE_IMAGE=pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime \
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

WORKDIR /app
COPY pyproject.toml README.md ./
COPY myllm ./myllm
RUN pip install --upgrade pip \
 && pip install ".${EXTRAS:+[$EXTRAS]}"

VOLUME /data
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=4)" || exit 1
CMD ["myllm", "serve"]
