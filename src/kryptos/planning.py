"""Footprint estimation, hardware fit and stage planning."""
from __future__ import annotations

import json
from pathlib import Path

from . import hardware
from .config import run_dir
from .hub import default_dest

# Bytes per parameter for common GGUF quantizations (approximate).
QUANT_BYTES = {
    "F32": 4.0, "F16": 2.0, "BF16": 2.0, "Q8_0": 1.06, "Q6_K": 0.82, "Q5_K_M": 0.71,
    "Q5_K_S": 0.69, "Q4_K_M": 0.61, "Q4_K_S": 0.58, "Q4_0": 0.57, "IQ4_XS": 0.53,
    "IQ4_NL": 0.56, "Q3_K_L": 0.52, "Q3_K_M": 0.49, "Q3_K_S": 0.44, "Q2_K": 0.38,
}

# Known parameter counts (billions) used when the Hub cannot be reached.
KNOWN_PARAMS_B = {
    "Qwen/Qwen3.5-9B": 9.65,
    "Qwen/Qwen2.5-1.5B-Instruct": 1.54,
    "Qwen/Qwen2.5-0.5B-Instruct": 0.49,
    "Qwen/Qwen2.5-3B-Instruct": 3.09,
    "Qwen/Qwen3-4B": 4.02,
}

STAGES = ["doctor", "pull", "abliterate", "quantize", "export-ollama", "verify"]


def _local_weight_bytes(d: Path) -> int:
    total = 0
    for pat in ("*.safetensors", "*.bin"):
        for p in d.glob(pat):
            total += p.stat().st_size
    return total


def estimate_params_b(cfg: dict, offline: bool = False) -> tuple[float | None, str]:
    model = cfg["model"]
    if model.get("params_b"):
        return float(model["params_b"]), "config"
    local = model.get("local_dir")
    candidates = []
    if local:
        candidates.append(Path(local).expanduser())
    if model.get("repo_id"):
        candidates.append(default_dest(model["repo_id"]))
    for d in candidates:
        if d.is_dir():
            idx = d / "model.safetensors.index.json"
            if idx.exists():
                try:
                    meta = json.loads(idx.read_text()).get("metadata", {})
                    if meta.get("total_size"):
                        return round(meta["total_size"] / 2 / 1e9, 2), "local-index"
                except (OSError, ValueError):
                    pass
            b = _local_weight_bytes(d)
            if b:
                return round(b / 2 / 1e9, 2), "local-files"
    repo = model.get("repo_id")
    if repo and not offline:
        try:
            from .hub import estimate
            est = estimate(repo, model.get("revision"))
            if est.get("params_estimate_bf16"):
                return est["params_estimate_bf16"], "hub"
        except Exception:
            pass
    if repo in KNOWN_PARAMS_B:
        return KNOWN_PARAMS_B[repo], "known-table"
    return None, "unknown"


def disk_plan(params_b: float, quants: list[str], outtype: str = "f16") -> dict:
    n = params_b * 1e9
    base = n * 2
    abl = n * 2
    full = n * QUANT_BYTES.get(outtype.upper(), 2.0)
    q = {x: n * QUANT_BYTES.get(x, 0.6) for x in quants}
    total = base + abl + full + sum(q.values())
    return {
        "base_hf_gb": round(base / 1e9, 2),
        "abliterated_hf_gb": round(abl / 1e9, 2),
        "full_precision_gguf_gb": round(full / 1e9, 2),
        "quantized_gguf_gb": {k: round(v / 1e9, 2) for k, v in q.items()},
        "peak_total_gb": round(total / 1e9, 2),
        "recommended_free_gb": round(total * 1.1 / 1e9, 2),
    }


def memory_plan(params_b: float) -> dict:
    weights = params_b * 1e9 * 2
    # activations + residual cache + runtime overhead
    need = weights * 1.12 + 0.8e9
    return {
        "bf16_weights_gb": round(weights / 1e9, 2),
        "estimated_required_gb": round(need / 1e9, 2),
    }


def available_memory(cfg: dict) -> dict:
    hw = hardware.summary()
    device = cfg["hardware"].get("device", "auto")
    gpus = hw["gpus"]
    if device in ("cuda", "rocm", "auto") and gpus:
        best = max(gpus, key=lambda g: g["vram_gb"])
        return {"device": best["backend"], "memory_gb": best["vram_gb"], "name": best["name"], "hw": hw}
    if device == "cpu" or not gpus:
        ram = hw.get("ram_gb") or 0
        # leave room for the OS
        return {"device": "cpu", "memory_gb": round(max(ram - 4, 0), 2), "name": "system RAM", "hw": hw}
    return {"device": device, "memory_gb": 0, "name": "unknown", "hw": hw}


def plan(cfg: dict, offline: bool = False) -> dict:
    params_b, source = estimate_params_b(cfg, offline=offline)
    rd = run_dir(cfg)
    result: dict = {
        "name": cfg["name"],
        "model": cfg["model"].get("repo_id") or cfg["model"].get("local_dir"),
        "run_dir": str(rd),
        "params_b": params_b,
        "params_source": source,
        "stages": [],
    }
    warnings: list[str] = []
    if params_b:
        result["disk"] = disk_plan(params_b, cfg["quantize"]["quants"], cfg["quantize"]["outtype"])
        result["memory"] = memory_plan(params_b)
        free = hardware.free_disk_bytes(rd)
        result["disk"]["free_gb"] = round(free / 1e9, 2)
        result["disk"]["ok"] = free >= result["disk"]["recommended_free_gb"] * 1e9
        if not result["disk"]["ok"]:
            warnings.append("free disk is below the recommended amount for all intermediate artifacts")
    mem = available_memory(cfg)
    result["hardware"] = {"device": mem["device"], "name": mem["name"], "memory_gb": mem["memory_gb"],
                          "max_params_b_bf16": hardware.max_bf16_params_b(mem["memory_gb"] or 0)}
    if params_b and mem["memory_gb"]:
        fits = result["memory"]["estimated_required_gb"] <= mem["memory_gb"]
        result["hardware"]["fits"] = fits
        if not fits:
            warnings.append(
                f"model needs ~{result['memory']['estimated_required_gb']} GB for BF16 abliteration but "
                f"{mem['name']} has {mem['memory_gb']} GB; use a larger GPU, run on CPU with enough RAM, "
                "or abliterate a smaller model")
    elif params_b:
        result["hardware"]["fits"] = None
        warnings.append("could not determine available accelerator memory")
    min_vram = cfg["hardware"].get("min_vram_gb")
    if min_vram and mem["device"] != "cpu" and (mem["memory_gb"] or 0) < float(min_vram):
        warnings.append(f"preset expects at least {min_vram} GB VRAM")
    result["warnings"] = warnings

    abl_dir = rd / "abliterated"
    result["stages"] = [
        {"stage": "doctor", "action": "check environment and tools"},
        {"stage": "pull", "action": f"download {result['model']} (resumable)"},
        {"stage": "abliterate", "action": f"backend={cfg['abliteration']['backend']} "
                                         f"strength={cfg['abliteration']['strength']} -> {abl_dir}"},
        {"stage": "quantize", "action": f"GGUF {cfg['quantize']['outtype']} + {', '.join(cfg['quantize']['quants'])}"},
        {"stage": "export-ollama", "action": f"Modelfile tag={cfg['ollama']['tag']} num_ctx={cfg['ollama']['num_ctx']}"},
        {"stage": "verify", "action": "coherence, refusal-rate, Hermes tool-calling gates"},
    ]
    result["ok"] = True
    return result
