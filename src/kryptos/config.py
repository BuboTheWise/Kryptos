"""Job configuration loading and validation."""
from __future__ import annotations

import copy
import re
from pathlib import Path

import yaml

from .errors import ConfigError
from .hub import normalize_ref

KNOWN_QUANTS = {
    "F16", "BF16", "F32", "Q8_0", "Q6_K", "Q5_K_M", "Q5_K_S", "Q4_K_M", "Q4_K_S",
    "Q4_0", "Q3_K_M", "Q3_K_L", "Q3_K_S", "Q2_K", "IQ4_XS", "IQ4_NL",
}

DEFAULTS: dict = {
    "name": None,
    "model": {"repo_id": None, "revision": "main", "local_dir": None, "params_b": None},
    "output_dir": None,
    "hardware": {"device": "auto", "min_vram_gb": None},
    "abliteration": {
        "backend": "builtin",
        "strength": 0.85,
        "layer_start": 0.25,
        "layer_end": 0.85,
        "norm_preserving": True,
        "projected": True,
        "dtype": "bfloat16",
        "batch_size": 2,
        "max_prompts": 32,
        "harmless_prompts": None,
        "harmful_prompts": None,
        "winsorize": 0.995,
    },
    "quantize": {"quants": ["Q4_K_M"], "outtype": "f16"},
    "ollama": {"tag": None, "num_ctx": 65536, "quant": None, "create": False, "parameters": {}},
    "verify": {
        "coherence": True,
        "refusal": True,
        "tool_calling": True,
        "max_refusal_rate": 0.25,
        "min_tool_pass_rate": 1.0,
        "endpoint": "http://127.0.0.1:11434",
        "timeout_s": 300,
    },
}

MIN_NUM_CTX = 65536


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9._-]+", "-", s.lower()).strip("-")


def load_config(path: str | Path) -> dict:
    p = Path(path).expanduser()
    if not p.exists():
        raise ConfigError(f"config file not found: {p}")
    try:
        raw = yaml.safe_load(p.read_text()) or {}
    except yaml.YAMLError as e:
        raise ConfigError(f"invalid YAML in {p}: {e}") from e
    if not isinstance(raw, dict):
        raise ConfigError(f"config {p} must be a YAML mapping")
    cfg = _merge(DEFAULTS, raw)
    cfg["_config_path"] = str(p.resolve())
    cfg["_config_dir"] = str(p.resolve().parent)
    validate(cfg)
    return cfg


def validate(cfg: dict) -> None:
    errs: list[str] = []
    model = cfg["model"]
    if not model.get("repo_id") and not model.get("local_dir"):
        errs.append("model.repo_id (or model.local_dir) is required")
    if model.get("repo_id"):
        try:
            model["repo_id"] = normalize_ref(str(model["repo_id"]))
        except ConfigError as e:
            errs.append(e.message)
    if not cfg.get("name"):
        stem = model.get("repo_id") or Path(str(model.get("local_dir"))).name
        cfg["name"] = _slug(str(stem).split("/")[-1])
    if not cfg.get("output_dir"):
        cfg["output_dir"] = f"runs/{cfg['name']}"

    ab = cfg["abliteration"]
    if ab["backend"] not in ("builtin", "heretic"):
        errs.append("abliteration.backend must be 'builtin' or 'heretic'")
    try:
        s = float(ab["strength"])
        if not 0.0 <= s <= 1.5:
            errs.append("abliteration.strength must be between 0.0 and 1.5")
        ab["strength"] = s
    except (TypeError, ValueError):
        errs.append("abliteration.strength must be a number")
    try:
        ls, le = float(ab["layer_start"]), float(ab["layer_end"])
        if not (0.0 <= ls < le <= 1.0):
            errs.append("abliteration.layer_start/layer_end must satisfy 0 <= start < end <= 1")
        ab["layer_start"], ab["layer_end"] = ls, le
    except (TypeError, ValueError):
        errs.append("abliteration.layer_start/layer_end must be fractions")
    if ab["dtype"] not in ("bfloat16", "float16", "float32"):
        errs.append("abliteration.dtype must be bfloat16, float16 or float32")

    q = cfg["quantize"]
    quants = q.get("quants") or []
    if isinstance(quants, str):
        quants = [x.strip() for x in quants.split(",") if x.strip()]
    quants = [str(x).upper() for x in quants]
    for x in quants:
        if x not in KNOWN_QUANTS:
            errs.append(f"unknown quant '{x}' (known: {', '.join(sorted(KNOWN_QUANTS))})")
    if not quants:
        errs.append("quantize.quants must list at least one quant")
    q["quants"] = quants
    if str(q.get("outtype", "f16")).lower() not in ("f16", "bf16", "f32"):
        errs.append("quantize.outtype must be f16, bf16 or f32")

    ol = cfg["ollama"]
    try:
        ctx = int(ol["num_ctx"])
        if ctx < MIN_NUM_CTX:
            errs.append(f"ollama.num_ctx must be at least {MIN_NUM_CTX}")
        ol["num_ctx"] = ctx
    except (TypeError, ValueError):
        errs.append("ollama.num_ctx must be an integer")
    if ol.get("quant"):
        ol["quant"] = str(ol["quant"]).upper()
        if ol["quant"] not in quants:
            errs.append("ollama.quant must be one of quantize.quants")
    else:
        ol["quant"] = quants[0] if quants else None
    if not ol.get("tag"):
        ol["tag"] = f"kryptos-{cfg['name']}:{(ol['quant'] or 'q4_k_m').lower()}"
    if ol.get("parameters") is None:
        ol["parameters"] = {}
    if not isinstance(ol["parameters"], dict):
        errs.append("ollama.parameters must be a mapping")

    if cfg["hardware"].get("device") not in ("auto", "cuda", "rocm", "cpu"):
        errs.append("hardware.device must be auto, cuda, rocm or cpu")

    if errs:
        raise ConfigError("invalid config: " + "; ".join(errs))


def public_config(cfg: dict) -> dict:
    return {k: v for k, v in cfg.items() if not k.startswith("_")}


def run_dir(cfg: dict) -> Path:
    return Path(cfg["output_dir"]).expanduser()
