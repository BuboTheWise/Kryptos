"""Free GPU memory held by Ollama before abliteration (standard library only)."""
from __future__ import annotations

import gc
import json
import sys
import urllib.request

DEFAULT_ENDPOINT = "http://127.0.0.1:11434"


def _request(url: str, payload: dict | None = None, timeout: float = 10.0):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, method="POST" if data is not None else "GET",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = r.read()
    return json.loads(body) if body.strip() else {}


def unload_ollama_models(endpoint: str | None = None, timeout: float = 10.0) -> list[str]:
    """Unload every model Ollama currently holds in memory.

    Queries GET /api/ps and sends POST /api/generate {"model": name, "keep_alive": 0}
    for each loaded model. Returns the unloaded model names. Silently returns []
    if Ollama is not running or unreachable.
    """
    base = (endpoint or DEFAULT_ENDPOINT).rstrip("/")
    try:
        ps = _request(f"{base}/api/ps", timeout=timeout)
    except Exception:
        return []
    names: list[str] = []
    for m in (ps or {}).get("models") or []:
        n = (m.get("name") or m.get("model")) if isinstance(m, dict) else None
        if n and n not in names:
            names.append(n)
    unloaded = []
    for n in names:
        try:
            _request(f"{base}/api/generate", {"model": n, "keep_alive": 0}, timeout=timeout)
            unloaded.append(n)
        except Exception:
            pass
    return unloaded


def free_gpu_memory(endpoint: str | None = None) -> list[str]:
    """Unload Ollama models, then release cached torch CUDA memory if torch is loaded."""
    unloaded = unload_ollama_models(endpoint)
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
    return unloaded
