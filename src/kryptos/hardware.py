"""Hardware detection and BF16 fit guidance (stdlib only)."""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
from pathlib import Path

GIB = 1024 ** 3


def _run(cmd: list[str], timeout: float = 10) -> str | None:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    if p.returncode != 0:
        return None
    return p.stdout


def system_ram_bytes() -> int | None:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return None


def available_ram_bytes() -> int | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def free_disk_bytes(path: str | Path) -> int:
    p = Path(path).expanduser()
    while not p.exists() and p != p.parent:
        p = p.parent
    return shutil.disk_usage(p).free


def detect_gpus() -> list[dict]:
    """Return GPUs visible via nvidia-smi or rocm-smi. Empty list if none."""
    gpus: list[dict] = []
    out = _run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"])
    if out:
        for line in out.strip().splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) >= 2:
                try:
                    mib = float(parts[1])
                except ValueError:
                    continue
                gpus.append({"name": parts[0], "vram_gb": round(mib / 1024, 2), "backend": "cuda"})
    if not gpus and shutil.which("rocm-smi"):
        out = _run(["rocm-smi", "--showmeminfo", "vram", "--csv"])
        if out:
            lines = [l for l in out.strip().splitlines() if l.strip()]
            for line in lines[1:]:
                cols = [c.strip() for c in line.split(",")]
                for c in cols[1:]:
                    try:
                        b = int(c)
                    except ValueError:
                        continue
                    if b > 512 * 1024 * 1024:
                        gpus.append({"name": cols[0], "vram_gb": round(b / GIB, 2), "backend": "rocm"})
                        break
    return gpus


def torch_info() -> dict:
    info: dict = {"installed": False}
    try:
        import torch  # type: ignore
    except Exception:
        return info
    info["installed"] = True
    info["version"] = getattr(torch, "__version__", None)
    try:
        info["cuda_available"] = bool(torch.cuda.is_available())
    except Exception:
        info["cuda_available"] = False
    info["cuda_version"] = getattr(getattr(torch, "version", None), "cuda", None)
    info["hip_version"] = getattr(getattr(torch, "version", None), "hip", None)
    if info.get("cuda_available"):
        try:
            props = torch.cuda.get_device_properties(0)
            info["device_name"] = props.name
            info["device_vram_gb"] = round(props.total_memory / GIB, 2)
        except Exception:
            pass
    return info


def bf16_fit_table() -> list[dict]:
    """Approximate largest dense model (billions of params) that fits BF16 weights.

    Weights are ~2 bytes/param; abliteration also needs room for activations and
    the residual cache, so ~85% of memory is treated as usable for weights.
    """
    rows = []
    for mem_gb, label in [(8, "8 GB"), (12, "12 GB"), (16, "16 GB (e.g. unified-memory APU)"),
                          (24, "24 GB (e.g. RTX 3090)"), (32, "32 GB"), (48, "48 GB"),
                          (64, "64 GB system RAM (CPU)")]:
        rows.append({"memory": label, "memory_gb": mem_gb, "max_params_b_bf16": max_bf16_params_b(mem_gb)})
    return rows


def max_bf16_params_b(memory_gb: float) -> float:
    return round(memory_gb * GIB * 0.85 / 2 / 1e9, 1)


def summary() -> dict:
    ram = system_ram_bytes()
    avail = available_ram_bytes()
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "ram_gb": round(ram / GIB, 2) if ram else None,
        "ram_available_gb": round(avail / GIB, 2) if avail else None,
        "gpus": detect_gpus(),
        "torch": torch_info(),
    }
