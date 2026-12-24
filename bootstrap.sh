#!/usr/bin/env bash
# Kryptos one-command setup.
#   ./bootstrap.sh [--cuda|--rocm|--cpu] [--check-only]
set -euo pipefail

ACCEL="cpu"
CHECK_ONLY=0
for arg in "$@"; do
  case "$arg" in
    --cuda) ACCEL="cuda" ;;
    --rocm) ACCEL="rocm" ;;
    --cpu) ACCEL="cpu" ;;
    --check-only) CHECK_ONLY=1 ;;
    -h|--help)
      sed -n '2,3p' "$0"; exit 0 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

cd "$(dirname "$0")"

say() { printf '%s\n' "$*"; }
have() { command -v "$1" >/dev/null 2>&1; }

say "Kryptos bootstrap (accelerator: $ACCEL, check-only: $CHECK_ONLY)"

if [[ $CHECK_ONLY -eq 0 ]]; then
  if [[ ! -d .venv ]]; then
    if have uv; then
      uv venv .venv
    else
      python3 -m venv .venv
    fi
  fi
  PY=.venv/bin/python
  install() {
    if have uv; then uv pip install --python "$PY" "$@"; else "$PY" -m pip install "$@"; fi
  }
  case "$ACCEL" in
    cuda) install -e ".[ml]" ;;
    rocm)
      install torch --index-url https://download.pytorch.org/whl/rocm6.2 || install torch
      install -e ".[ml]" ;;
    cpu)
      install torch --index-url https://download.pytorch.org/whl/cpu || install torch
      install -e ".[ml]" ;;
  esac
else
  PY=.venv/bin/python
  [[ -x "$PY" ]] || PY=python3
fi

say ""
say "Environment check:"
"$PY" -m kryptos.cli doctor || true

say ""
missing=0
LLAMA_DIR="${LLAMA_CPP_DIR:-$HOME/llama.cpp}"
if have llama-quantize || [[ -x "$LLAMA_DIR/build/bin/llama-quantize" ]]; then
  say "[ok] llama-quantize"
else
  say "[--] llama-quantize not found. Build llama.cpp:"
  say "     git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp && cmake -B build && cmake --build build --config Release -j"
  say "     export LLAMA_CPP_DIR=/path/to/llama.cpp"
  missing=1
fi
if [[ -f "$LLAMA_DIR/convert_hf_to_gguf.py" ]] || have convert_hf_to_gguf.py; then
  say "[ok] convert_hf_to_gguf.py"
else
  say "[--] convert_hf_to_gguf.py not found (ships with the llama.cpp checkout; set LLAMA_CPP_DIR)"
  missing=1
fi
if have ollama; then say "[ok] ollama"; else say "[--] ollama not found: https://ollama.com/download"; missing=1; fi

say ""
say "Activate the environment with:  source .venv/bin/activate"
say "Then:  kryptos doctor && kryptos plan configs/qwen35-9b-24gb.yaml"
exit 0
