"""Publish a quantized GGUF as a public GitHub Release (split under the 2 GiB asset limit).

`kryptos publish-release <config.yaml> --tag <tag>` stages, in
`<run_dir>/release/<tag>/`:

- the quantized GGUF for `--quant` (default `ollama.quant`) from `<run_dir>/gguf/`,
  plus an `mmproj` projector when one is present,
- a portable `Modelfile` whose `FROM` lines are relative file names,
- `kryptos-release.json`: target file names, original SHA256s, chunk lists and
  chunk SHA256s, `num_ctx`, base model repo id, and an OPSEC-clean summary of the
  abliteration manifest and verification gates,
- `SHA256SUMS` covering every staged asset.

Any file larger than `--chunk-mb` MiB (default 1900, under GitHub's 2 GiB per-asset
limit) is split with pure-Python streaming I/O into `<name>.part00`, `<name>.part01`, ...
No external split tool is needed. `kryptos install-gguf gh:<owner>/<repo>@<tag>`
downloads, verifies and reassembles the release.

Only the Python standard library is used here (plus PyYAML via the config loader).
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import time
from pathlib import Path

from .config import run_dir
from .errors import ConfigError, DependencyError, KryptosError
from .install_gguf import is_mmproj, sha256_file

DEFAULT_REPO = "BuboTheWise/Kryptos"
DEFAULT_CHUNK_MB = 1900
GITHUB_ASSET_LIMIT = 2 * 1024 ** 3  # GitHub Releases: 2 GiB per asset
RELEASE_META = "kryptos-release.json"
MIB = 1024 * 1024
IO_BLOCK = 8 * MIB
TAG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")


# ---------------------------------------------------------------- chunking

def part_name(filename: str, idx: int, width: int = 2) -> str:
    return f"{filename}.part{idx:0{width}d}"


def split_file(src: Path, dest_dir: Path, chunk_bytes: int) -> list[dict]:
    """Split src into dest_dir/<name>.partNN pieces of at most chunk_bytes each.

    Returns [{"name", "sha256", "size"}] in order. Deterministic for a given
    input and chunk size.
    """
    if chunk_bytes <= 0:
        raise ConfigError("chunk size must be positive")
    size = src.stat().st_size
    n = max(1, -(-size // chunk_bytes))
    width = max(2, len(str(n - 1)))
    parts: list[dict] = []
    with open(src, "rb") as f:
        for i in range(n):
            name = part_name(src.name, i, width)
            out = dest_dir / name
            tmp = dest_dir / (name + ".tmp")
            h = hashlib.sha256()
            remaining = chunk_bytes
            written = 0
            with open(tmp, "wb") as o:
                while remaining > 0:
                    b = f.read(min(IO_BLOCK, remaining))
                    if not b:
                        break
                    o.write(b)
                    h.update(b)
                    remaining -= len(b)
                    written += len(b)
            tmp.replace(out)
            parts.append({"name": name, "sha256": h.hexdigest(), "size": written})
    return parts


def reassemble_parts(part_paths: list[Path], dest: Path, expected_sha256: str | None = None,
                     chunk_sha256s: list[str] | None = None) -> str:
    """Concatenate ordered parts into dest (atomically) and verify SHA256s.

    Raises KryptosError if a chunk or the reassembled file does not match.
    Returns the SHA256 of the reassembled file.
    """
    if chunk_sha256s is not None:
        if len(chunk_sha256s) != len(part_paths):
            raise KryptosError(f"expected {len(chunk_sha256s)} chunk(s) for {dest.name}, "
                               f"found {len(part_paths)}")
        for p, want in zip(part_paths, chunk_sha256s):
            if sha256_file(p) != want.lower():
                raise KryptosError(f"chunk {p.name} failed SHA256 check (corrupt or incomplete download)",
                                   hint="delete the chunk and re-run to download it again")
    tmp = dest.with_name(dest.name + ".reassemble-tmp")
    h = hashlib.sha256()
    try:
        with open(tmp, "wb") as o:
            for p in part_paths:
                with open(p, "rb") as f:
                    while True:
                        b = f.read(IO_BLOCK)
                        if not b:
                            break
                        o.write(b)
                        h.update(b)
        digest = h.hexdigest()
        if expected_sha256 and digest != expected_sha256.lower():
            raise KryptosError(f"reassembled {dest.name} SHA256 {digest} does not match expected "
                               f"{expected_sha256.lower()}")
        tmp.replace(dest)
    finally:
        if tmp.exists():
            tmp.unlink()
    return digest


# ---------------------------------------------------------------- metadata

_ABS_PATH_RE = re.compile(r"(^|[\s\"'(=])(/|~[/\\\\]|[A-Za-z]:\\\\)")
_DROP_KEYS = {"report", "endpoint", "log", "output_dir", "layers_path", "path", "local_dir",
              "run_dir", "modelfile", "gguf", "source", "prompt", "response", "excerpt", "cases",
              "failures", "details", "examples"}


def _clean_value(v):
    if isinstance(v, str):
        if _ABS_PATH_RE.search(v):
            return None
        return v
    if isinstance(v, dict):
        return _clean_dict(v)
    if isinstance(v, list):
        return [c for c in (_clean_value(x) for x in v) if c is not None]
    return v


def _clean_dict(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if str(k).lower() in _DROP_KEYS:
            continue
        c = _clean_value(v)
        if c is None and v is not None:
            continue
        out[k] = c
    return out


def _load_json(p: Path) -> dict | None:
    try:
        data = json.loads(p.read_text())
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def abliteration_summary(rd: Path) -> dict | None:
    m = _load_json(rd / "abliterated" / "kryptos-manifest.json")
    if m is None:
        return None
    keep = ("base_model", "base_revision", "method", "backend", "strength", "num_layers",
            "layer_range", "direction_layer", "modified_weights", "dtype", "created_at")
    out = {}
    for k in keep:
        if k in m:
            c = _clean_value(m[k])
            if c is not None:
                out[k] = c
    return out


def verification_summary(rd: Path) -> dict | None:
    r = _load_json(rd / "verify-report.json")
    if r is None:
        return None
    gates = []
    for g in r.get("gates") or []:
        if not isinstance(g, dict):
            continue
        item = {"name": g.get("name"), "passed": bool(g.get("passed"))}
        for k in ("score", "refusal_rate", "max_refusal_rate", "pass_rate", "min_pass_rate",
                  "min_tool_pass_rate"):
            if k in g and isinstance(g[k], (int, float, str)):
                item[k] = g[k]
        gates.append(item)
    model = r.get("model")
    return {"model": model if isinstance(model, str) and _clean_value(model) else None,
            "passed": bool(r.get("passed")), "gates": gates}


def portable_modelfile(text: str, gguf_name: str, mmproj_name: str | None, num_ctx: int) -> str:
    """Rewrite FROM lines to relative file names and make sure num_ctx is set."""
    out: list[str] = []
    from_seen = 0
    for ln in text.splitlines():
        m = re.match(r"^(\s*)FROM\s+(\S+)\s*$", ln, re.IGNORECASE)
        if m:
            target = gguf_name if from_seen == 0 else (mmproj_name or Path(m.group(2)).name)
            out.append(f"FROM ./{Path(target).name}")
            from_seen += 1
            continue
        out.append(ln)
    if from_seen == 0:
        out.insert(0, f"FROM ./{gguf_name}")
        if mmproj_name:
            out.insert(1, f"FROM ./{mmproj_name}")
    elif from_seen == 1 and mmproj_name:
        idx = max(i for i, ln in enumerate(out) if ln.startswith("FROM "))
        out.insert(idx + 1, f"FROM ./{mmproj_name}")
    if not any(re.match(r"^\s*PARAMETER\s+num_ctx\s+", ln, re.IGNORECASE) for ln in out):
        out.append(f"PARAMETER num_ctx {int(num_ctx)}")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------- gh

def check_gh() -> str:
    gh = shutil.which("gh")
    if not gh:
        raise DependencyError("GitHub CLI 'gh' not found on PATH",
                              hint="install it from https://cli.github.com/ and run 'gh auth login', "
                                   "or use --dry-run to only stage the release files")
    r = subprocess.run([gh, "auth", "status"], capture_output=True, text=True)
    if r.returncode != 0:
        raise DependencyError("GitHub CLI 'gh' is not authenticated",
                              hint="run 'gh auth login' (needs repo write access), "
                                   "or use --dry-run to only stage the release files")
    return gh


# ---------------------------------------------------------------- main

def _find_mmproj(gd: Path) -> Path | None:
    if not gd.is_dir():
        return None
    cands = sorted(p for p in gd.glob("*.gguf") if p.is_file() and is_mmproj(p.name))
    return cands[0] if cands else None


def publish_release(cfg: dict, tag: str, *, repo: str = DEFAULT_REPO, quant: str | None = None,
                    chunk_mb: int = DEFAULT_CHUNK_MB, title: str | None = None,
                    notes: str | None = None, dry_run: bool = False) -> dict:
    if not tag or not TAG_RE.match(tag):
        raise ConfigError(f"invalid release tag {tag!r}: use letters, digits, '.', '_' or '-'")
    if not repo or not REPO_RE.match(repo):
        raise ConfigError(f"invalid --repo {repo!r}: expected <owner>/<repo>")
    try:
        chunk_mb = int(chunk_mb)
    except (TypeError, ValueError):
        raise ConfigError("--chunk-mb must be an integer number of MiB")
    if chunk_mb <= 0 or chunk_mb * MIB >= GITHUB_ASSET_LIMIT:
        raise ConfigError("--chunk-mb must be between 1 and 2047 (GitHub Releases allows under 2 GiB per asset)")
    chunk_bytes = chunk_mb * MIB

    q = (quant or cfg["ollama"].get("quant") or (cfg["quantize"]["quants"] or ["Q4_K_M"])[0]).upper()
    rd = run_dir(cfg)
    gd = rd / "gguf"
    gguf = gd / f"{cfg['name']}-{q}.gguf"
    if not gguf.is_file():
        avail = sorted(p.name for p in gd.glob("*.gguf")) if gd.is_dir() else []
        raise KryptosError(f"quantized GGUF not found: {gguf.name} in the run's gguf folder; "
                           "run 'kryptos quantize' first"
                           + (f". Available: {', '.join(avail)}" if avail else ""))
    mmproj = _find_mmproj(gd)
    num_ctx = int(cfg["ollama"].get("num_ctx") or 65536)

    stage = rd / "release" / tag
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)

    files_meta: list[dict] = []
    staged: list[str] = []

    def stage_one(src: Path, role: str) -> None:
        size = src.stat().st_size
        entry = {"name": src.name, "role": role, "sha256": sha256_file(src), "size": size}
        if size > chunk_bytes:
            parts = split_file(src, stage, chunk_bytes)
            entry.update({"split": True, "chunk_bytes": chunk_bytes, "chunks": parts})
            staged.extend(p["name"] for p in parts)
        else:
            shutil.copy2(src, stage / src.name)
            entry.update({"split": False, "chunks": []})
            staged.append(src.name)
        files_meta.append(entry)

    stage_one(gguf, "model")
    if mmproj is not None:
        stage_one(mmproj, "mmproj")

    src_mf = rd / "Modelfile"
    if src_mf.is_file():
        mf_text = src_mf.read_text()
    else:
        mf_text = f"# Generated by kryptos for {cfg['name']}\nFROM ./{gguf.name}\nPARAMETER num_ctx {num_ctx}\n"
        for k, v in (cfg["ollama"].get("parameters") or {}).items():
            if str(k) != "num_ctx":
                mf_text += f"PARAMETER {k} {v}\n"
    mf_text = portable_modelfile(mf_text, gguf.name, mmproj.name if mmproj else None, num_ctx)
    (stage / "Modelfile").write_text(mf_text)
    staged.append("Modelfile")

    primary = files_meta[0]
    abl = abliteration_summary(rd)
    base_model = cfg["model"].get("repo_id") or None
    if base_model is None and abl and isinstance(abl.get("base_model"), str):
        base_model = abl["base_model"]
    meta = {
        "schema": "kryptos-release/1",
        "name": cfg["name"],
        "tag": tag,
        "repo": repo,
        "quant": q,
        "ollama_name": cfg["ollama"].get("tag"),
        "filename": primary["name"],
        "sha256": primary["sha256"],
        "size": primary["size"],
        "split": primary["split"],
        "chunks": primary["chunks"],
        "files": files_meta,
        "mmproj": mmproj.name if mmproj else None,
        "num_ctx": num_ctx,
        "base_model": base_model,
        "base_revision": cfg["model"].get("revision"),
        "abliteration": abl,
        "verification": verification_summary(rd),
        "install": f"kryptos install-gguf gh:{repo}@{tag}",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (stage / RELEASE_META).write_text(json.dumps(meta, indent=2) + "\n")
    staged.append(RELEASE_META)

    sums = {n: sha256_file(stage / n) for n in staged}
    (stage / "SHA256SUMS").write_text("".join(f"{h}  {n}\n" for n, h in sorted(sums.items())))
    staged.append("SHA256SUMS")

    for n in staged:
        if (stage / n).stat().st_size >= GITHUB_ASSET_LIMIT:
            raise KryptosError(f"staged asset {n} is not under GitHub's 2 GiB limit; lower --chunk-mb")

    title = title or f"{cfg['name']} {q} ({tag})"
    if notes is None:
        ver = meta["verification"]
        vtxt = ("verification gates: " + ("passed" if ver["passed"] else "FAILED")) if ver else \
            "verification gates: not recorded"
        notes = (f"Kryptos GGUF release: {cfg['name']} {q}, num_ctx {num_ctx}. {vtxt}.\n\n"
                 f"Install into Ollama:\n\n    kryptos install-gguf gh:{repo}@{tag}\n\n"
                 "Verify downloads with `sha256sum -c SHA256SUMS`. "
                 "Files split as `<name>.partNN` are reassembled automatically by kryptos.")
    for label, txt in (("title", title), ("notes", notes)):
        if _ABS_PATH_RE.search(txt or ""):
            raise ConfigError(f"--{label} contains a local path; keep release text free of local paths")

    assets = [stage / n for n in staged]
    result = {
        "command": "publish-release", "ok": True, "dry_run": dry_run, "tag": tag, "repo": repo,
        "quant": q, "stage_dir": str(stage), "assets": staged,
        "asset_sizes": {n: (stage / n).stat().st_size for n in staged},
        "split": primary["split"], "chunks": [c["name"] for c in primary["chunks"]],
        "sha256": primary["sha256"], "num_ctx": num_ctx, "title": title, "notes": notes,
        "release_metadata": meta, "modelfile_text": mf_text,
        "gh_command": ["gh", "release", "create", tag, *staged, "--repo", repo,
                       "--title", title, "--notes", "<notes>"],
    }
    if dry_run:
        result["status"] = "staged"
        result["next"] = f"kryptos publish-release <config.yaml> --tag {tag} --repo {repo}"
        return result

    gh = check_gh()
    cmd = [gh, "release", "create", tag, *[str(a) for a in assets], "--repo", repo,
           "--title", title, "--notes", notes]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise KryptosError(f"gh release create failed (exit {r.returncode}): "
                           f"{(r.stderr or r.stdout).strip()[-800:]}",
                           hint=f"if the release already exists, delete it with 'gh release delete {tag} "
                                f"--repo {repo}' or pick a new --tag")
    url = (r.stdout or "").strip().splitlines()
    result.update({"status": "published",
                   "url": url[-1] if url else f"https://github.com/{repo}/releases/tag/{tag}",
                   "next": f"kryptos install-gguf gh:{repo}@{tag}"})
    return result
