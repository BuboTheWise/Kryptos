"""Environment diagnostics."""
from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path

from . import hardware
from .abliterate import heretic_available
from .quantize import find_llama_cpp


def _has(mod: str) -> bool:
    try:
        return importlib.util.find_spec(mod) is not None
    except (ImportError, ValueError):
        return False


def find_polygraph() -> str | None:
    for c in (Path.home() / "Polygraph", Path.home() / "polygraph",
              Path.home() / ".hermes" / "skills" / "polygraph"):
        if c.exists():
            return str(c)
    return None


def run(path: str = ".") -> dict:
    hw = hardware.summary()
    llama = find_llama_cpp()
    free = hardware.free_disk_bytes(path)
    checks = {
        "python_ok": sys.version_info >= (3, 10),
        "pyyaml": _has("yaml"),
        "huggingface_hub": _has("huggingface_hub"),
        "torch": _has("torch"),
        "transformers": _has("transformers"),
        "safetensors": _has("safetensors"),
        "accelerate": _has("accelerate"),
        "numpy": _has("numpy"),
        "llama_convert": bool(llama["convert"]),
        "llama_quantize": bool(llama["quantize"]),
        "ollama": bool(shutil.which("ollama")),
        "heretic_optional": bool(heretic_available()),
        "polygraph_optional": find_polygraph(),
    }
    gpus = hw["gpus"]
    if gpus:
        best = max(g["vram_gb"] for g in gpus)
        fit = f"{best} GB VRAM -> up to ~{hardware.max_bf16_params_b(best)}B parameters in BF16"
    else:
        ram = hw.get("ram_gb") or 0
        fit = f"no GPU detected; CPU with {ram} GB RAM -> up to ~{hardware.max_bf16_params_b(max(ram - 4, 0))}B BF16 (slow)"
    missing_core = [k for k in ("pyyaml", "huggingface_hub") if not checks[k]]
    missing_ml = [k for k in ("torch", "transformers", "safetensors") if not checks[k]]
    notes = []
    if missing_ml:
        notes.append("ML extras missing (needed for abliteration): run ./bootstrap.sh --cuda or pip install 'kryptos[ml]'")
    if not checks["llama_quantize"] or not checks["llama_convert"]:
        notes.append("llama.cpp tools missing (needed for quantize): set LLAMA_CPP_DIR to a llama.cpp checkout")
    if not checks["ollama"]:
        notes.append("ollama missing (needed for export/verify): https://ollama.com/download")
    return {
        "ok": not missing_core and checks["python_ok"],
        "system": hw,
        "checks": checks,
        "llama_cpp": llama,
        "free_disk_gb": round(free / 1e9, 2),
        "bf16_fit": fit,
        "bf16_fit_table": hardware.bf16_fit_table(),
        "notes": notes,
    }
