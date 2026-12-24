"""Hugging Face Hub helpers: ref parsing, search, size estimation, resumable pull.

Ref conventions stay compatible with the Pithos model-install tool:
``[hf.co/]<org>/<repo>`` (an `https://huggingface.co/` URL prefix is also
accepted). A `:<tag>` suffix is accepted and ignored for full-weight pulls.
Downloads default to `~/models/hf/<org>/<repo>` (override with
`$KRYPTOS_MODELS_DIR` or `--dest`).
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import time
from pathlib import Path

from .errors import ConfigError, DependencyError, KryptosError, PreflightError
from .hardware import free_disk_bytes

MANIFEST_NAME = "kryptos-pull-manifest.json"
DEFAULT_MODELS_DIR = "~/models/hf"
# Files never needed to load full weights for abliteration.
SKIP_PATTERNS = ["*.gguf", "*.onnx", "onnx/*", "*.onnx_data", "*.tflite", "*.msgpack", "*.h5",
                 "*.ot", "openvino/*"]


def normalize_ref(ref: str) -> str:
    ref = (ref or "").strip()
    for p in ("hf.co/", "https://huggingface.co/", "http://huggingface.co/", "huggingface.co/"):
        if ref.startswith(p):
            ref = ref[len(p):]
            break
    ref = ref.strip("/")
    if ref.startswith("models/"):
        ref = ref[len("models/"):]
    if ":" in ref:
        ref = ref.split(":", 1)[0]
    parts = ref.split("/")
    if len(parts) != 2 or not all(parts):
        raise ConfigError(f"expected a Hugging Face repo id like <org>/<repo>, got: {ref!r}")
    return ref


def models_root(dest_root: str | None = None) -> Path:
    root = dest_root or os.environ.get("KRYPTOS_MODELS_DIR") or DEFAULT_MODELS_DIR
    return Path(root).expanduser()


def default_dest(repo_id: str, dest_root: str | None = None) -> Path:
    return models_root(dest_root) / repo_id


def _token() -> str | None:
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None


def _api():
    try:
        from huggingface_hub import HfApi
    except ImportError as e:  # pragma: no cover
        raise DependencyError("huggingface_hub is not installed", hint="pip install huggingface_hub") from e
    return HfApi(token=_token())


def _matches_any(name: str, patterns: list[str]) -> bool:
    return any(fnmatch.fnmatch(name, p) for p in patterns)


def repo_files(repo_id: str, revision: str | None = None) -> list[dict]:
    api = _api()
    try:
        items = api.list_repo_tree(repo_id, revision=revision, recursive=True)
        out = []
        for it in items:
            size = getattr(it, "size", None)
            if size is None:
                continue  # directory
            lfs = getattr(it, "lfs", None)
            sha = getattr(lfs, "sha256", None) if lfs is not None else None
            out.append({"path": it.path, "size": int(size), "lfs_sha256": sha})
        return out
    except Exception as e:
        raise KryptosError(f"could not list files for {repo_id}: {e}",
                           hint="check the repo id, network access, and HF_TOKEN for gated repos") from e


def select_files(files: list[dict], include_gguf: bool = False) -> list[dict]:
    skip = [p for p in SKIP_PATTERNS if not (include_gguf and "gguf" in p)]
    has_safetensors = any(f["path"].endswith(".safetensors") for f in files)
    chosen = []
    for f in files:
        if _matches_any(f["path"], skip):
            continue
        if has_safetensors and f["path"].endswith(".bin"):
            continue  # prefer safetensors when both formats are published
        chosen.append(f)
    return chosen


def estimate(repo_id: str, revision: str | None = None, include_gguf: bool = False) -> dict:
    files = repo_files(repo_id, revision)
    chosen = select_files(files, include_gguf)
    weights = sum(f["size"] for f in chosen if f["path"].endswith((".safetensors", ".bin")))
    return {
        "repo_id": repo_id,
        "revision": revision or "main",
        "files": chosen,
        "file_count": len(chosen),
        "download_bytes": sum(f["size"] for f in chosen),
        "weight_bytes": weights,
        "params_estimate_bf16": round(weights / 2 / 1e9, 2) if weights else None,
    }


def search(query: str, limit: int = 20) -> list[dict]:
    api = _api()
    try:
        models = list(api.list_models(search=query, sort="downloads", limit=limit * 2))
    except Exception as e:
        raise KryptosError(f"Hugging Face search failed: {e}") from e
    results = []
    for m in models:
        tags = list(getattr(m, "tags", None) or [])
        pipeline = getattr(m, "pipeline_tag", None)
        if pipeline and pipeline not in ("text-generation", "image-text-to-text", "text2text-generation"):
            continue
        if "gguf" in tags or m.id.lower().endswith("-gguf"):
            continue
        results.append({
            "repo_id": m.id,
            "downloads": getattr(m, "downloads", None),
            "likes": getattr(m, "likes", None),
            "pipeline_tag": pipeline,
            "gated": getattr(m, "gated", None),
        })
        if len(results) >= limit:
            break
    for r in results:
        try:
            info = api.model_info(r["repo_id"], expand=["safetensors"])
            st = getattr(info, "safetensors", None)
            total = getattr(st, "total", None) if st is not None else None
            if total:
                r["params_b"] = round(total / 1e9, 2)
                r["bf16_gb"] = round(total * 2 / 1e9, 1)
        except Exception:
            pass
    return results


def _sha256(path: Path, chunk: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def local_complete(dest: Path) -> bool:
    mf = dest / MANIFEST_NAME
    if not mf.exists():
        return False
    try:
        data = json.loads(mf.read_text())
    except (OSError, ValueError):
        return False
    files = data.get("files") or []
    for f in files:
        p = dest / f["path"]
        if not p.exists() or p.stat().st_size != f["size"]:
            return False
    return bool(files)


def pull(repo_id: str, dest: Path, revision: str | None = None, include_gguf: bool = False,
         dry_run: bool = False) -> dict:
    dest = Path(dest).expanduser()
    result: dict = {"repo_id": repo_id, "revision": revision or "main", "dest": str(dest),
                    "include_gguf": include_gguf, "dry_run": dry_run}
    if local_complete(dest) and not dry_run:
        result.update({"status": "already-present", "manifest": str(dest / MANIFEST_NAME)})
        return result
    est = estimate(repo_id, revision, include_gguf)
    free = free_disk_bytes(dest)
    result.update({
        "file_count": est["file_count"],
        "download_bytes": est["download_bytes"],
        "download_gb": round(est["download_bytes"] / 1e9, 2),
        "weight_bytes": est["weight_bytes"],
        "params_estimate_bf16": est["params_estimate_bf16"],
        "free_disk_gb": round(free / 1e9, 2),
        "disk_ok": free > est["download_bytes"] * 1.05,
    })
    if dry_run:
        result["files"] = [f["path"] for f in est["files"]]
        result["status"] = "planned"
        return result
    if not result["disk_ok"]:
        raise PreflightError(
            f"not enough free disk at {dest}: need ~{est['download_bytes'] / 1e9:.1f} GB, "
            f"have {free / 1e9:.1f} GB")

    try:
        from huggingface_hub import snapshot_download
    except ImportError as e:  # pragma: no cover
        raise DependencyError("huggingface_hub is not installed", hint="pip install huggingface_hub") from e
    dest.mkdir(parents=True, exist_ok=True)
    ignore = [p for p in SKIP_PATTERNS if not (include_gguf and "gguf" in p)]
    if not any(f["path"].endswith(".safetensors") for f in est["files"]):
        pass
    else:
        ignore.append("*.bin")
    try:
        snapshot_download(repo_id=repo_id, revision=revision, local_dir=str(dest),
                          ignore_patterns=ignore, token=_token())
    except Exception as e:
        raise KryptosError(f"download failed for {repo_id}: {e}",
                           hint="downloads are resumable; re-run the same command to continue") from e

    files = []
    for p in sorted(dest.rglob("*")):
        if not p.is_file() or ".cache" in p.parts or p.name == MANIFEST_NAME:
            continue
        rel = str(p.relative_to(dest))
        entry = {"path": rel, "size": p.stat().st_size}
        if rel.endswith((".safetensors", ".bin", ".gguf")):
            entry["sha256"] = _sha256(p)
        files.append(entry)
    manifest = {
        "tool": "kryptos pull",
        "repo_id": repo_id,
        "revision": revision or "main",
        "source": f"hf.co/{repo_id}",
        "include_gguf": include_gguf,
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_bytes": sum(f["size"] for f in files),
        "files": files,
    }
    (dest / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n")
    result.update({"status": "downloaded", "manifest": str(dest / MANIFEST_NAME),
                   "total_bytes": manifest["total_bytes"]})
    return result
