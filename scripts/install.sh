#!/usr/bin/env bash
# Bare-metal install (Linux/macOS). Docker users: see README ("docker compose up -d").
#   ./scripts/install.sh              # server only (inference through Ollama)
#   ./scripts/install.sh --train      # + PyTorch/transformers/PEFT for fine-tuning on this machine
#   ./scripts/install.sh --with-ollama  # also install Ollama with its official installer (Linux)
set -euo pipefail
cd "$(dirname "$0")/.."

TRAIN=0; OLLAMA=0
for arg in "$@"; do
  case "$arg" in
    --train) TRAIN=1 ;;
    --with-ollama) OLLAMA=1 ;;
    *) echo "unknown option $arg"; exit 2 ;;
  esac
done

python3 -c 'import sys; assert sys.version_info >= (3, 10), "Python 3.10+ required"'
python3 -m venv .venv
.venv/bin/pip install -q --upgrade pip
if [ "$TRAIN" = 1 ]; then .venv/bin/pip install -e ".[train]"; else .venv/bin/pip install -e .; fi

if [ "$OLLAMA" = 1 ] && ! command -v ollama >/dev/null; then
  curl -fsSL https://ollama.com/install.sh | sh
fi
command -v ollama >/dev/null || echo "NOTE: Ollama not found - install it from https://ollama.com/download"

echo
echo "Installed. Start the server with:"
echo "  .venv/bin/myllm serve"
echo "Admin token for the dashboard:"
echo "  .venv/bin/myllm token"
echo "Run it 24/7 with systemd: see deploy/myllm.service"
