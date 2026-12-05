#!/usr/bin/env bash
# Bare-metal install on Linux or macOS. Windows: scripts\install.ps1. Docker users: see README ("docker compose up -d").
#   ./scripts/install.sh                    # server only (inference through Ollama)
#   ./scripts/install.sh --train            # + PyTorch/transformers/PEFT for fine-tuning on this machine
#                                           #   (+ bitsandbytes for QLoRA when an NVIDIA GPU is present)
#   ./scripts/install.sh --with-ollama      # also install Ollama (Linux: official installer; macOS: Homebrew)
#   ./scripts/install.sh --autostart        # start MyLLM at login and restart it if it stops
#                                           #   (macOS: LaunchAgent; Linux: systemd user service)
#   ./scripts/install.sh --remove-autostart
# PYTHON=/path/to/python3.12 picks the interpreter. Running it again updates the installation.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
OS="$(uname -s)"
LABEL=com.myllm.server
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
UNIT="$HOME/.config/systemd/user/myllm.service"
PORT="${MYLLM_PORT:-8000}"

TRAIN=0; OLLAMA=0; AUTOSTART=0; REMOVE=0
for arg in "$@"; do
  case "$arg" in
    --train) TRAIN=1 ;;
    --with-ollama) OLLAMA=1 ;;
    --autostart) AUTOSTART=1 ;;
    --remove-autostart) REMOVE=1 ;;
    *) echo "unknown option $arg"; exit 2 ;;
  esac
done

remove_autostart() {
  if [ "$OS" = Darwin ]; then
    launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
    rm -f "$PLIST"
  else
    systemctl --user disable --now myllm.service 2>/dev/null || true
    rm -f "$UNIT"
    systemctl --user daemon-reload 2>/dev/null || true
  fi
}

if [ "$REMOVE" = 1 ]; then
  remove_autostart
  echo "Auto-start removed."
  exit 0
fi

find_python() {
  local candidates
  if [ -n "${PYTHON:-}" ]; then candidates="$PYTHON"; else candidates="python3.12 python3.13 python3.11 python3.10 python3"; fi
  for candidate in $candidates; do
    if command -v "$candidate" >/dev/null 2>&1 &&
       "$candidate" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then
      command -v "$candidate"
      return 0
    fi
  done
  return 1
}

if ! PY="$(find_python)"; then
  echo "Python 3.10 or newer not found${PYTHON:+ (PYTHON=$PYTHON)}."
  if [ "$OS" = Darwin ]; then
    echo "Install it with Homebrew (https://brew.sh): brew install python@3.12"
    echo "or from https://www.python.org/downloads/macos/ - then run this again."
  else
    echo "Install it with your package manager, e.g. sudo apt install python3 python3-venv (Ubuntu 22.04+)."
  fi
  exit 1
fi
echo "Using $("$PY" -c 'import sys; print(sys.version.split()[0])') ($PY)"

if [ ! -x .venv/bin/python ]; then
  if ! "$PY" -m venv .venv; then
    rm -rf .venv
    echo "Could not create a virtual environment. On Debian/Ubuntu: sudo apt install python3-venv"
    exit 1
  fi
fi
.venv/bin/python -m pip install -q --upgrade pip

if [ "$TRAIN" = 1 ]; then
  EXTRAS=train
  if command -v nvidia-smi >/dev/null 2>&1; then
    EXTRAS=train,qlora
  elif [ "$OS" = Linux ]; then
    # without an NVIDIA GPU, the CPU build: PyPI's Linux wheel would add ~3 GB of CUDA libraries
    .venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
  fi
  .venv/bin/python -m pip install -e ".[$EXTRAS]"
  .venv/bin/python -c "import torch; gpu = 'CUDA' if torch.cuda.is_available() else ('Apple GPU (MPS)' if torch.backends.mps.is_available() else 'CPU only'); print('PyTorch', torch.__version__, '-', gpu)"
  command -v git >/dev/null || echo "NOTE: git not found. It is needed to export fine-tunes to Ollama (MyLLM downloads llama.cpp's converter with it)."
else
  .venv/bin/python -m pip install -e .
fi

if [ "$OLLAMA" = 1 ] && ! command -v ollama >/dev/null; then
  if [ "$OS" = Darwin ]; then
    if command -v brew >/dev/null; then
      brew install ollama && brew services start ollama
    else
      echo "NOTE: Homebrew not found - install the Ollama app from https://ollama.com/download/mac"
    fi
  else
    curl -fsSL https://ollama.com/install.sh | sh
  fi
fi
command -v ollama >/dev/null || [ -d /Applications/Ollama.app ] ||
  echo "NOTE: Ollama not found - install it from https://ollama.com/download"

# The auto-start service gets the MyLLM/Hugging Face settings of this shell (MYLLM_*, HF_*); run this again to change them.
render_service() {  # $1 = template (- for the built-in systemd unit), $2 = destination
  .venv/bin/python - "$1" "$2" "$ROOT" <<'PY'
import os, sys
from pathlib import Path
from xml.sax.saxutils import escape

template, dest, root = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
env = {k: v for k, v in sorted(os.environ.items()) if k.startswith(("MYLLM_", "HF_"))}
if template == "-":  # systemd user unit
    def quote(s):  # systemd: quoted word, no % specifiers
        return '"' + s.replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%") + '"'
    text = "\n".join([
        "# Created by scripts/install.sh --autostart (remove: scripts/install.sh --remove-autostart)",
        "[Unit]", "Description=MyLLM - your own LLM platform", "After=network-online.target", "",
        "[Service]", f"WorkingDirectory={root}", f"ExecStart={quote(root + '/.venv/bin/myllm')} serve",
        "Environment=PYTHONUTF8=1", *(f"Environment={quote(f'{k}={v}')}" for k, v in env.items()),
        "Restart=always", "RestartSec=5", "", "[Install]", "WantedBy=default.target", ""])
else:  # launchd plist
    logs = Path.home() / "Library" / "Logs" / "MyLLM"
    logs.mkdir(parents=True, exist_ok=True)
    entries = "".join(f"    <key>{escape(k)}</key>\n    <string>{escape(v)}</string>\n" for k, v in env.items())
    text = (Path(template).read_text(encoding="utf-8").replace("@ROOT@", escape(root))
            .replace("@LOGS@", escape(str(logs))).replace("@ENV@", entries))
dest.parent.mkdir(parents=True, exist_ok=True)
dest.write_text(text, encoding="utf-8")
dest.chmod(0o600)  # may hold HF_TOKEN / MYLLM_ADMIN_TOKEN
PY
}

wait_healthy() {
  for _ in $(seq 1 45); do
    if curl -fsS -o /dev/null "http://127.0.0.1:$PORT/healthz" 2>/dev/null; then return 0; fi
    sleep 2
  done
  return 1
}

echo
if [ "$AUTOSTART" = 1 ]; then
  remove_autostart
  if [ "$OS" = Darwin ]; then
    render_service deploy/com.myllm.server.plist "$PLIST"
    for attempt in 1 2 3 4 5; do  # the old agent may still be shutting down
      launchctl bootstrap "gui/$(id -u)" "$PLIST" 2>/dev/null && break
      [ "$attempt" = 5 ] && launchctl bootstrap "gui/$(id -u)" "$PLIST"
      sleep 2
    done
    LOG="$HOME/Library/Logs/MyLLM/myllm.log"
    STOP="launchctl bootout gui/$(id -u)/$LABEL"
  else
    render_service - "$UNIT"
    systemctl --user daemon-reload
    systemctl --user enable --now myllm.service
    LOG="journalctl --user -u myllm"
    STOP="systemctl --user stop myllm"
  fi
  HEALTHY=1
  if wait_healthy; then
    echo "MyLLM is running at http://localhost:$PORT and starts by itself when you log in."
  else
    HEALTHY=0
    echo "The auto-start service was created but MyLLM did not answer within 90 seconds. End of the log:"
    if [ "$OS" = Darwin ]; then tail -n 20 "$LOG" "$HOME/Library/Logs/MyLLM/launchd.log" 2>/dev/null || true
    else journalctl --user -u myllm -n 20 --no-pager 2>/dev/null || true; fi
  fi
  echo "Log: $LOG"
  echo "Stop it: $STOP   Remove auto-start: ./scripts/install.sh --remove-autostart"
  if [ "$OS" = Linux ]; then
    echo "To keep it running while you are logged out (e.g. on a server): sudo loginctl enable-linger $USER"
  fi
elif [ "$OS" = Darwin ] && [ -f "$PLIST" ]; then
  launchctl kickstart -k "gui/$(id -u)/$LABEL" && echo "Updated. MyLLM was restarted by its LaunchAgent: http://localhost:$PORT"
elif [ "$OS" = Linux ] && [ -f "$UNIT" ]; then
  systemctl --user restart myllm.service && echo "Updated. MyLLM was restarted by its systemd user service: http://localhost:$PORT"
else
  echo "Installed. Start the server with:"
  echo "  .venv/bin/myllm serve"
  echo "Start it at login and restart it if it stops: run this again with --autostart"
  if [ "$OS" = Linux ]; then echo "(or system-wide with systemd: see deploy/myllm.service)"; fi
fi
echo "Admin token for the dashboard:"
echo "  .venv/bin/myllm token"
if [ "$AUTOSTART" = 1 ] && [ "$HEALTHY" = 0 ]; then exit 1; fi
