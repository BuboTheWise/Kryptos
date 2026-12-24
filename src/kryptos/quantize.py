"""GGUF conversion and quantization via llama.cpp."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from .config import run_dir
from .errors import DependencyError, KryptosError

INSTALL_HINT = (
    "install llama.cpp (git clone https://github.com/ggml-org/llama.cpp && "
    "cmake -B build && cmake --build build --config Release -j), then put llama-quantize on PATH "
    "or set LLAMA_CPP_DIR to the llama.cpp checkout"
)


def find_llama_cpp() -> dict:
    """Locate convert_hf_to_gguf.py and llama-quantize."""
    roots: list[Path] = []
    if os.environ.get("LLAMA_CPP_DIR"):
        roots.append(Path(os.environ["LLAMA_CPP_DIR"]).expanduser())
    roots += [Path.home() / "llama.cpp", Path("/opt/llama.cpp"), Path("/usr/local/share/llama.cpp")]

    convert = shutil.which("convert_hf_to_gguf.py") or shutil.which("convert-hf-to-gguf")
    quant = shutil.which("llama-quantize") or shutil.which("quantize")
    for r in roots:
        if not convert:
            for c in (r / "convert_hf_to_gguf.py", r / "convert-hf-to-gguf.py"):
                if c.exists():
                    convert = str(c)
                    break
        if not quant:
            for c in (r / "build" / "bin" / "llama-quantize", r / "llama-quantize", r / "bin" / "llama-quantize"):
                if c.exists() and os.access(c, os.X_OK):
                    quant = str(c)
                    break
    return {"convert": convert, "quantize": quant}


def gguf_dir(cfg: dict) -> Path:
    return run_dir(cfg) / "gguf"

def has_vision_tower(src: Path) -> bool:
    """Return True if a Hugging Face checkpoint config declares a vision tower."""
    cfg_path = src / "config.json"
    if not cfg_path.exists():
        return False
    try:
        data = json.loads(cfg_path.read_text())
    except (OSError, ValueError):
        return False
    if data.get("vision_config"):
        return True
    archs = " ".join(data.get("architectures") or [])
    return any(tok in archs for tok in ("ForConditionalGeneration", "VL", "Vision"))


def find_mmproj(cfg: dict) -> Path | None:
    gd = gguf_dir(cfg)
    if not gd.exists():
        return None
    for p in sorted(gd.glob("*mmproj*.gguf")):
        return p
    return None


def plan_commands(cfg: dict, quants: list[str] | None = None) -> dict:
    tools = find_llama_cpp()
    src = run_dir(cfg) / "abliterated"
    gd = gguf_dir(cfg)
    outtype = str(cfg["quantize"].get("outtype", "f16")).lower()
    base = gd / f"{cfg['name']}-{outtype}.gguf"
    qs = quants or cfg["quantize"]["quants"]
    convert_cmd = [tools["convert"] or "convert_hf_to_gguf.py", str(src), "--outfile", str(base),
                   "--outtype", outtype]
    if convert_cmd[0].endswith(".py"):
        convert_cmd = [sys.executable] + convert_cmd
    quant_cmds = []
    for q in qs:
        if q in ("F16", "BF16", "F32") and q.lower() == outtype:
            continue
        quant_cmds.append({"quant": q, "cmd": [tools["quantize"] or "llama-quantize", str(base),
                                               str(gd / f"{cfg['name']}-{q}.gguf"), q]})
    mmproj_path = gd / f"{cfg['name']}-mmproj-f16.gguf"
    mmproj_cmd = None
    if cfg["quantize"].get("mmproj", True) and has_vision_tower(src):
        mmproj_cmd = [tools["convert"] or "convert_hf_to_gguf.py", str(src), "--mmproj",
                      "--outfile", str(mmproj_path), "--outtype", "f16"]
        if mmproj_cmd[0].endswith(".py"):
            mmproj_cmd = [sys.executable] + mmproj_cmd
    return {"tools": tools, "source": str(src), "base_gguf": str(base),
            "convert_cmd": convert_cmd, "quant_cmds": quant_cmds,
            "mmproj_gguf": str(mmproj_path) if mmproj_cmd else None,
            "mmproj_cmd": mmproj_cmd}


def run(cfg: dict, quants: list[str] | None = None, dry_run: bool = False) -> dict:
    p = plan_commands(cfg, quants)
    p["dry_run"] = dry_run
    if dry_run:
        p["status"] = "planned"
        p["tools_available"] = bool(p["tools"]["convert"] and p["tools"]["quantize"])
        return p
    missing = [k for k, v in p["tools"].items() if not v]
    if missing:
        raise DependencyError(f"llama.cpp tool(s) not found: {', '.join(missing)}", hint=INSTALL_HINT)
    src = Path(p["source"])
    if not (src / "config.json").exists():
        raise KryptosError(f"abliterated model not found at {src}; run 'kryptos abliterate' first")
    gd = gguf_dir(cfg)
    gd.mkdir(parents=True, exist_ok=True)
    log = run_dir(cfg) / "quantize.log"
    outputs = {}
    with log.open("a") as lf:
        base = Path(p["base_gguf"])
        if not base.exists():
            r = subprocess.run(p["convert_cmd"], stdout=lf, stderr=subprocess.STDOUT)
            if r.returncode != 0 or not base.exists():
                raise KryptosError(f"GGUF conversion failed (exit {r.returncode}); see {log}")
        outputs["base"] = str(base)
        for qc in p["quant_cmds"]:
            target = Path(qc["cmd"][2])
            if target.exists():
                outputs[qc["quant"]] = str(target)
                continue
            r = subprocess.run(qc["cmd"], stdout=lf, stderr=subprocess.STDOUT)
            if r.returncode != 0 or not target.exists():
                raise KryptosError(f"llama-quantize {qc['quant']} failed (exit {r.returncode}); see {log}")
            outputs[qc["quant"]] = str(target)
        if p.get("mmproj_cmd") and p.get("mmproj_gguf"):
            mm = Path(p["mmproj_gguf"])
            if not mm.exists():
                r = subprocess.run(p["mmproj_cmd"], stdout=lf, stderr=subprocess.STDOUT)
                if r.returncode != 0 or not mm.exists():
                    raise KryptosError(f"mmproj vision projector conversion failed (exit {r.returncode}); see {log}")
            outputs["mmproj"] = str(mm)
    p.update({"status": "done", "outputs": outputs, "log": str(log)})
    return p
