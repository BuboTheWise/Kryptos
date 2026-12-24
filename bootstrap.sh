#!/usr/bin/env bash
# Kryptos one-command setup.
#   ./bootstrap.sh [--cuda|--rocm|--cpu|--base-only] [--skip-llama-cpp] [--check-only]
set -euo pipefail

ACCEL="cpu"
BASE_ONLY=0
SKIP_LLAMA=0
CHECK_ONLY=0
for arg in "$@"; do
  case "$arg" in
    --cuda) ACCEL="cuda" ;;
    --rocm) ACCEL="rocm" ;;
    --cpu) ACCEL="cpu" ;;
    --base-only) BASE_ONLY=1; SKIP_LLAMA=1 ;;
    --skip-llama-cpp) SKIP_LLAMA=1 ;;
    --check-only) CHECK_ONLY=1 ;;
    -h|--help)
      sed -n '2,3p' "$0"; exit 0 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

REPO_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$REPO_DIR"

say() { printf '%s\n' "$*"; }
have() { command -v "$1" >/dev/null 2>&1; }

say "Kryptos bootstrap (accelerator: $ACCEL, base-only: $BASE_ONLY, check-only: $CHECK_ONLY)"

if [[ $CHECK_ONLY -eq 0 ]]; then
  if [[ ! -d .venv ]]; then
    if have uv; then
      uv venv .venv
    else
      python3 -m venv .venv
    fi
  fi
  PY="$REPO_DIR/.venv/bin/python"
  install() {
    if have uv; then uv pip install --python "$PY" "$@"; else "$PY" -m pip install "$@"; fi
  }
  if [[ $BASE_ONLY -eq 1 ]]; then
    install -e .
  else
    case "$ACCEL" in
      cuda) install -e ".[ml]" gguf sentencepiece protobuf ;;
      rocm)
        install torch --index-url https://download.pytorch.org/whl/rocm6.2 || install torch
        install -e ".[ml]" gguf sentencepiece protobuf ;;
      cpu)
        install torch --index-url https://download.pytorch.org/whl/cpu || install torch
        install -e ".[ml]" gguf sentencepiece protobuf ;;
    esac
  fi

  # Link kryptos into ~/.local/bin so it works without activating .venv.
  mkdir -p "$HOME/.local/bin"
  ln -sf "$REPO_DIR/.venv/bin/kryptos" "$HOME/.local/bin/kryptos"
  say "[ok] linked $HOME/.local/bin/kryptos -> $REPO_DIR/.venv/bin/kryptos"

  # Clone and build llama-quantize if missing (CPU-only build; no CUDA headers required).
  LLAMA_DIR="${LLAMA_CPP_DIR:-$HOME/llama.cpp}"
  if [[ $SKIP_LLAMA -eq 0 ]]; then
    if [[ ! -f "$LLAMA_DIR/convert_hf_to_gguf.py" ]]; then
      if have git; then
        say "[..] cloning llama.cpp into $LLAMA_DIR ..."
        git clone --depth 1 https://github.com/ggml-org/llama.cpp "$LLAMA_DIR"
      else
        say "[!!] git not found; cannot clone llama.cpp automatically"
      fi
    fi
    if ! have llama-quantize && [[ ! -x "$LLAMA_DIR/build/bin/llama-quantize" ]]; then
      if have cmake && [[ -d "$LLAMA_DIR" ]]; then
        say "[..] building llama-quantize (CPU-only) in $LLAMA_DIR/build ..."
        cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" -DGGML_CUDA=OFF
        cmake --build "$LLAMA_DIR/build" --target llama-quantize -j"$(nproc 2>/dev/null || echo 4)"
      else
        say "[!!] cmake not found; install cmake + g++/clang++ and re-run ./bootstrap.sh to build llama-quantize"
      fi
    fi
  fi
else
  PY="$REPO_DIR/.venv/bin/python"
  [[ -x "$PY" ]] || PY=python3
fi

say ""
say "Environment check:"
"$PY" -m kryptos.cli doctor || true

say ""
LLAMA_DIR="${LLAMA_CPP_DIR:-$HOME/llama.cpp}"
if have llama-quantize || [[ -x "$LLAMA_DIR/build/bin/llama-quantize" ]]; then
  say "[ok] llama-quantize"
else
  say "[--] llama-quantize not found (install cmake + a C++ compiler and re-run ./bootstrap.sh)"
fi
if [[ -f "$LLAMA_DIR/convert_hf_to_gguf.py" ]] || have convert_hf_to_gguf.py; then
  say "[ok] convert_hf_to_gguf.py"
else
  say "[--] convert_hf_to_gguf.py not found"
fi
if have ollama; then say "[ok] ollama"; else say "[--] ollama not found: https://ollama.com/download"; fi

say ""
if [[ ":$PATH:" != *":$HOME/.local/bin:"* ]]; then
  say "Note: add $HOME/.local/bin to PATH, or run:  source .venv/bin/activate"
fi
say "Ready! Run:  kryptos doctor && kryptos plan configs/qwen35-9b-24gb.yaml"
exit 0
