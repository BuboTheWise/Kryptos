#!/usr/bin/env bash
# Kryptos one-command setup.
#   ./bootstrap.sh [--cuda|--rocm|--cpu|--base-only] [--with-optional|--with-heretic] [--skip-llama-cpp] [--no-sys-deps] [--check-only]
set -euo pipefail

ACCEL="cpu"
BASE_ONLY=0
SKIP_LLAMA=0
NO_SYS_DEPS=0
WITH_OPTIONAL=0
CHECK_ONLY=0
for arg in "$@"; do
  case "$arg" in
    --cuda) ACCEL="cuda" ;;
    --rocm) ACCEL="rocm" ;;
    --cpu) ACCEL="cpu" ;;
    --base-only) BASE_ONLY=1; SKIP_LLAMA=1 ;;
    --skip-llama-cpp) SKIP_LLAMA=1 ;;
    --with-optional|--with-heretic) WITH_OPTIONAL=1 ;;
    --no-sys-deps) NO_SYS_DEPS=1 ;;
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

run_root() {
  if [[ $(id -u) -eq 0 ]]; then
    "$@"
  elif have sudo; then
    sudo "$@"
  else
    say "[!!] root privileges (sudo) required to run: $*"
    return 1
  fi
}

install_sys_deps() {
  local need_build=0
  local need_venv=0
  if [[ $SKIP_LLAMA -eq 0 ]]; then
    if ! have git || ! have cmake || ! have make || (! have g++ && ! have clang++ && ! have c++); then
      need_build=1
    fi
  fi
  if ! have uv && ! python3 -m venv --help >/dev/null 2>&1; then
    need_venv=1
  fi
  if [[ $need_build -eq 0 && $need_venv -eq 0 ]]; then
    return 0
  fi

  say "[..] installing missing system dependencies..."
  if have apt-get; then
    local pkgs=(git)
    [[ $need_build -eq 1 ]] && pkgs+=(cmake build-essential)
    [[ $need_venv -eq 1 ]] && pkgs+=(python3-venv)
    run_root apt-get update -qq
    run_root apt-get install -y "${pkgs[@]}"
  elif have dnf; then
    local pkgs=(git)
    [[ $need_build -eq 1 ]] && pkgs+=(cmake gcc-c++ make)
    run_root dnf install -y "${pkgs[@]}"
  elif have pacman; then
    local pkgs=(git)
    [[ $need_build -eq 1 ]] && pkgs+=(cmake base-devel)
    run_root pacman -Sy --noconfirm --needed "${pkgs[@]}"
  elif have zypper; then
    local pkgs=(git)
    [[ $need_build -eq 1 ]] && pkgs+=(cmake gcc-c++ make)
    run_root zypper --non-interactive install "${pkgs[@]}"
  elif have brew; then
    local pkgs=()
    [[ $need_build -eq 1 ]] && pkgs+=(cmake)
    if [[ ${#pkgs[@]} -gt 0 ]]; then brew install "${pkgs[@]}"; fi
  else
    say "[!!] unsupported package manager; install git, cmake, and a C++ compiler manually"
    return 1
  fi
}

say "Kryptos bootstrap (accelerator: $ACCEL, base-only: $BASE_ONLY, optional: $WITH_OPTIONAL, check-only: $CHECK_ONLY)"

if [[ $CHECK_ONLY -eq 0 ]]; then
  if [[ $NO_SYS_DEPS -eq 0 ]]; then
    install_sys_deps || say "[!!] continuing despite system-dependency install issue"
  fi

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

  if [[ $WITH_OPTIONAL -eq 1 && $BASE_ONLY -eq 0 ]]; then
    say "[..] installing optional tools (heretic-llm, AGPL-3.0, separate CLI)..."
    install heretic-llm || say "[!!] heretic-llm install failed; built-in abliteration backend still works"
  fi

  # Link kryptos into ~/.local/bin so it works without activating .venv.
  mkdir -p "$HOME/.local/bin"
  ln -sf "$REPO_DIR/.venv/bin/kryptos" "$HOME/.local/bin/kryptos"
  say "[ok] linked $HOME/.local/bin/kryptos -> $REPO_DIR/.venv/bin/kryptos"
  if [[ -x "$REPO_DIR/.venv/bin/heretic" ]]; then
    ln -sf "$REPO_DIR/.venv/bin/heretic" "$HOME/.local/bin/heretic"
    say "[ok] linked $HOME/.local/bin/heretic -> $REPO_DIR/.venv/bin/heretic"
  fi

  # Clone and build llama-quantize if missing (CPU-only build; no CUDA/curl headers required).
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
        cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" -DGGML_CUDA=OFF -DLLAMA_CURL=OFF
        cmake --build "$LLAMA_DIR/build" --target llama-quantize -j"$(nproc 2>/dev/null || echo 4)"
      else
        say "[!!] cmake not found; install cmake + a C++ compiler and re-run ./bootstrap.sh"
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
  say "[--] llama-quantize not found"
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
