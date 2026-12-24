"""Portable model bundles: export a finished run as one .tar / .tar.gz and import it elsewhere.

`kryptos bundle <config.yaml>` packs the quantized GGUF (plus an `mmproj` projector
when present), a portable `Modelfile` with relative `FROM` lines, OPSEC-sanitized
`kryptos-manifest.json` and `verify-report.json` (when present), a
`kryptos-bundle.json` descriptor and `SHA256SUMS` into one archive.

`kryptos import-bundle <bundle>` checks every member for unsafe paths, links or
special files, extracts it, verifies `SHA256SUMS`, restores the run layout
(`gguf/`, `Modelfile`, `abliterated/kryptos-manifest.json`, `verify-report.json`)
so `kryptos publish-release` works right away, and optionally runs `ollama create`.

Quantized GGUFs barely compress, so the default is an uncompressed `.tar` (fast);
`.tar.gz` is written when `--compress` is set or `--out` ends in `.tar.gz`/`.tgz`.

Only the Python standard library is used here (plus PyYAML via the config loader).
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path, PurePosixPath

from .config import run_dir
from .errors import ConfigError, DependencyError, KryptosError
from .install_gguf import DEFAULT_NUM_CTX, archive_root, is_mmproj, sha256_file
from .release import _clean_dict, _clean_value, _load_json, portable_modelfile

BUNDLE_META = "kryptos-bundle.json"
BUNDLE_SCHEMA = "kryptos-bundle/1"
SUMS = "SHA256SUMS"
MANIFEST = "kryptos-manifest.json"
VERIFY_REPORT = "verify-report.json"
BUNDLE_SUFFIXES = (".tar", ".tar.gz", ".tgz")
IO_BLOCK = 8 << 20


def is_bundle_path(p: str | Path) -> bool:
    return str(p).lower().endswith(BUNDLE_SUFFIXES)


def bundle_stem(p: str | Path) -> str:
    name = Path(p).name
    low = name.lower()
    for suf in (".tar.gz", ".tgz", ".tar"):
        if low.endswith(suf):
            return name[: -len(suf)]
    return Path(name).stem


def default_bundle_dest(bundle_path: str | Path, archive_dir: str | None = None) -> Path:
    return archive_root(archive_dir) / "bundles" / bundle_stem(bundle_path)


# ---------------------------------------------------------------- helpers

def _find_mmproj(gd: Path) -> Path | None:
    if not gd.is_dir():
        return None
    cands = sorted(p for p in gd.glob("*.gguf") if p.is_file() and not p.is_symlink() and is_mmproj(p.name))
    return cands[0] if cands else None


def _parse_sums(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.splitlines():
        line = line.rstrip("\r")
        if not line.strip():
            continue
        n = line.find("  ")
        if n <= 0:
            n = line.find(" *")
        if n <= 0:
            raise KryptosError(f"malformed {SUMS} line: {line!r}")
        out[line[n + 2:]] = line[:n].strip().lower()
    return out


def _neutral_tarinfo(ti: tarfile.TarInfo) -> tarfile.TarInfo:
    """Drop owner names/ids and normalize modes so archives carry no host identity."""
    ti.uid = ti.gid = 0
    ti.uname = ti.gname = ""
    ti.mode = 0o755 if ti.isdir() else 0o644
    return ti


# ---------------------------------------------------------------- export

def export_bundle(cfg: dict, quant: str | None = None, out: str | None = None,
                  compress: bool = False) -> dict:
    q = (quant or cfg["ollama"].get("quant") or (cfg["quantize"]["quants"] or ["Q4_K_M"])[0]).upper()
    rd = run_dir(cfg)
    gd = rd / "gguf"
    gguf = gd / f"{cfg['name']}-{q}.gguf"
    if not gguf.is_file():
        avail = sorted(p.name for p in gd.glob("*.gguf") if not is_mmproj(p.name)) if gd.is_dir() else []
        raise KryptosError(f"quantized GGUF not found: {gguf.name} in the run's gguf folder; "
                           "run 'kryptos quantize' first"
                           + (f". Available: {', '.join(avail)}" if avail else ""))
    mmproj = _find_mmproj(gd)
    num_ctx = int(cfg["ollama"].get("num_ctx") or DEFAULT_NUM_CTX)
    tag = cfg["ollama"].get("tag") or f"kryptos-{cfg['name']}:{q.lower()}"
    if quant:
        tag = tag.split(":")[0] + ":" + q.lower()

    if out:
        out_path = Path(out).expanduser()
        if out_path.is_dir():
            out_path = out_path / f"{cfg['name']}-{q}"
            out_path = out_path.with_name(out_path.name + (".tar.gz" if compress else ".tar"))
    else:
        out_path = rd / f"{cfg['name']}-{q}.tar"
    low = out_path.name.lower()
    if compress and not low.endswith((".tar.gz", ".tgz")):
        out_path = out_path.with_name(out_path.name + ".gz") if low.endswith(".tar") \
            else out_path.with_name(out_path.name + ".tar.gz")
        low = out_path.name.lower()
    use_gz = compress or low.endswith((".tar.gz", ".tgz"))
    if not low.endswith(BUNDLE_SUFFIXES):
        out_path = out_path.with_name(out_path.name + (".tar.gz" if use_gz else ".tar"))

    # payload: archive name -> source path or bytes
    payload: list[tuple[str, Path | bytes]] = [(f"gguf/{gguf.name}", gguf)]
    if mmproj is not None:
        payload.append((f"gguf/{mmproj.name}", mmproj))

    src_mf = rd / "Modelfile"
    if src_mf.is_file():
        mf_text = src_mf.read_text()
    else:
        mf_text = f"# Generated by kryptos for {cfg['name']}\nFROM ./gguf/{gguf.name}\nPARAMETER num_ctx {num_ctx}\n"
        for k, v in (cfg["ollama"].get("parameters") or {}).items():
            if str(k) != "num_ctx":
                mf_text += f"PARAMETER {k} {v}\n"
    mf_text = portable_modelfile(mf_text, gguf.name, mmproj.name if mmproj else None, num_ctx)
    # Keep FROM lines pointing into gguf/ so the restored run dir works as-is.
    mf_lines = []
    for ln in mf_text.splitlines():
        m = re.match(r"^FROM\s+\./(\S+)\s*$", ln)
        mf_lines.append(f"FROM ./gguf/{m.group(1)}" if m else ln)
    mf_text = "\n".join(mf_lines) + "\n"
    if re.search(r"(^|\s)(/|~[/\\])", "\n".join(l for l in mf_lines if l.startswith("FROM "))):
        raise KryptosError("could not make the Modelfile portable (absolute FROM path remains)")
    payload.append(("Modelfile", mf_text.encode()))

    manifest = _load_json(rd / "abliterated" / MANIFEST)
    if manifest is not None:
        payload.append((MANIFEST, (json.dumps(_clean_dict(manifest), indent=2) + "\n").encode()))
    report = _load_json(rd / VERIFY_REPORT)
    if report is not None:
        payload.append((VERIFY_REPORT, (json.dumps(_clean_dict(report), indent=2) + "\n").encode()))

    files_meta = []
    for arc, src in payload:
        if isinstance(src, Path):
            digest, size = sha256_file(src), src.stat().st_size
        else:
            digest, size = hashlib.sha256(src).hexdigest(), len(src)
        role = ("model" if arc == f"gguf/{gguf.name}" else "mmproj" if arc.startswith("gguf/")
                else arc)
        files_meta.append({"name": arc, "role": role, "sha256": digest, "size": size})

    base_model = cfg["model"].get("repo_id")
    if not base_model and manifest and isinstance(manifest.get("base_model"), str):
        base_model = _clean_value(manifest["base_model"])
    meta = {
        "schema": BUNDLE_SCHEMA,
        "name": cfg["name"],
        "quant": q,
        "ollama_tag": tag,
        "num_ctx": num_ctx,
        "gguf": f"gguf/{gguf.name}",
        "mmproj": f"gguf/{mmproj.name}" if mmproj else None,
        "base_model": _clean_value(base_model) if isinstance(base_model, str) else None,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "files": files_meta,
    }
    meta_bytes = (json.dumps(meta, indent=2) + "\n").encode()
    payload.append((BUNDLE_META, meta_bytes))
    sums_entries = {m["name"]: m["sha256"] for m in files_meta}
    sums_entries[BUNDLE_META] = hashlib.sha256(meta_bytes).hexdigest()
    sums_text = "".join(f"{h}  {n}\n" for n, h in sorted(sums_entries.items()))
    payload.append((SUMS, sums_text.encode()))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    try:
        raw = open(tmp, "wb")
        # gzip without an embedded original filename (no ".tmp" name or host info in the header)
        gz = gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) if use_gz else None
        with tarfile.open(fileobj=gz or raw, mode="w", format=tarfile.PAX_FORMAT) as tf:
            dirs = sorted({str(PurePosixPath(a).parent) for a, _ in payload} - {"."})
            for d in dirs:
                ti = tarfile.TarInfo(d)
                ti.type = tarfile.DIRTYPE
                ti.mtime = int(time.time())
                tf.addfile(_neutral_tarinfo(ti))
            for arc, src in payload:
                if isinstance(src, Path):
                    ti = tf.gettarinfo(str(src), arcname=arc)
                    ti.type = tarfile.REGTYPE
                    with open(src, "rb") as f:
                        tf.addfile(_neutral_tarinfo(ti), f)
                else:
                    ti = tarfile.TarInfo(arc)
                    ti.size = len(src)
                    ti.mtime = int(time.time())
                    tf.addfile(_neutral_tarinfo(ti), io.BytesIO(src))
        if gz is not None:
            gz.close()
        raw.close()
        tmp.replace(out_path)
    finally:
        for fh in (locals().get("gz"), locals().get("raw")):
            try:
                if fh is not None:
                    fh.close()
            except Exception:
                pass
        if tmp.exists():
            tmp.unlink()

    return {
        "command": "bundle", "ok": True, "status": "bundled",
        "bundle": str(out_path), "compressed": use_gz, "size": out_path.stat().st_size,
        "name": cfg["name"], "quant": q, "ollama_tag": tag, "num_ctx": num_ctx,
        "files": [a for a, _ in payload], "sha256": sha256_file(out_path),
        "next": f"copy {out_path.name} to the target machine, then: "
                f"kryptos import-bundle {out_path.name} --config <config.yaml> --install",
    }


# ---------------------------------------------------------------- safe extraction

def _check_member(m: tarfile.TarInfo) -> str:
    """Validate one tar member; return its normalized relative path or raise."""
    name = m.name
    if not name or "\x00" in name or "\\" in name:
        raise KryptosError(f"unsafe bundle member name: {name!r}")
    if name.startswith("/") or PurePosixPath(name).is_absolute() or re.match(r"^[A-Za-z]:", name):
        raise KryptosError(f"bundle member has an absolute path: {name!r}")
    parts = [p for p in PurePosixPath(name).parts if p != "."]
    if any(p == ".." for p in parts):
        raise KryptosError(f"bundle member escapes the destination ('..'): {name!r}")
    if m.issym() or m.islnk():
        raise KryptosError(f"bundle member is a link (not allowed): {name!r}")
    if not (m.isfile() or m.isdir()):
        raise KryptosError(f"bundle member is a special file (not allowed): {name!r}")
    return "/".join(parts)


def safe_members(tf: tarfile.TarFile) -> list[tuple[tarfile.TarInfo, str]]:
    out = []
    seen = set()
    for m in tf.getmembers():
        rel = _check_member(m)
        if not rel:
            continue
        if rel in seen and m.isfile():
            raise KryptosError(f"bundle contains duplicate member: {rel!r}")
        seen.add(rel)
        out.append((m, rel))
    return out


def _strip_common_root(members: list[tuple[tarfile.TarInfo, str]]) -> list[tuple[tarfile.TarInfo, str]]:
    """Allow archives wrapped in a single top-level folder."""
    tops = {rel.split("/", 1)[0] for _, rel in members}
    if len(tops) == 1 and not any(rel == next(iter(tops)) and m.isfile() for m, rel in members):
        stripped = []
        for m, rel in members:
            sub = rel.split("/", 1)[1] if "/" in rel else ""
            if sub:
                stripped.append((m, sub))
        if any(rel == BUNDLE_META or rel == SUMS for _, rel in stripped):
            return stripped
    return members


def inspect_bundle(bundle_path: str | Path) -> dict:
    p = Path(bundle_path).expanduser()
    if not p.is_file():
        raise ConfigError(f"bundle not found: {bundle_path}")
    try:
        with tarfile.open(p, "r:*") as tf:
            members = _strip_common_root(safe_members(tf))
            names = [rel for m, rel in members if m.isfile()]
            meta = {}
            for m, rel in members:
                if rel == BUNDLE_META and m.isfile():
                    f = tf.extractfile(m)
                    try:
                        meta = json.loads(f.read().decode()) if f else {}
                    except (ValueError, UnicodeDecodeError):
                        meta = {}
    except tarfile.TarError as e:
        raise KryptosError(f"not a readable tar archive: {p.name} ({e})")
    return {"members": names, "meta": meta if isinstance(meta, dict) else {}}


# ---------------------------------------------------------------- import

def _restore_layout(stage: Path, dest: Path) -> list[str]:
    restored: list[str] = []
    for src in sorted(stage.rglob("*")):
        if not src.is_file():
            continue
        rel = src.relative_to(stage).as_posix()
        targets = [dest / rel]
        if rel == MANIFEST:
            targets.append(dest / "abliterated" / MANIFEST)
        for t in targets:
            t.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, t)
            restored.append(t.relative_to(dest).as_posix())
    return restored


def _runnable_modelfile(dest: Path, gguf_rel: str, mmproj_rel: str | None, num_ctx: int) -> str:
    mf = dest / "Modelfile"
    text = mf.read_text() if mf.is_file() else f"FROM ./gguf/{Path(gguf_rel).name}\n"
    lines = []
    seen = 0
    for ln in text.splitlines():
        if re.match(r"^\s*FROM\s+", ln, re.IGNORECASE):
            target = gguf_rel if seen == 0 else (mmproj_rel or None)
            seen += 1
            if target is None:
                continue
            lines.append(f"FROM {(dest / target).resolve()}")
            continue
        if re.match(r"^\s*PARAMETER\s+num_ctx\s+", ln, re.IGNORECASE):
            lines.append(f"PARAMETER num_ctx {int(num_ctx)}")
            continue
        lines.append(ln)
    if seen == 0:
        lines.insert(0, f"FROM {(dest / gguf_rel).resolve()}")
        if mmproj_rel:
            lines.insert(1, f"FROM {(dest / mmproj_rel).resolve()}")
    elif seen == 1 and mmproj_rel:
        idx = max(i for i, ln in enumerate(lines) if ln.startswith("FROM "))
        lines.insert(idx + 1, f"FROM {(dest / mmproj_rel).resolve()}")
    if not any(re.match(r"^\s*PARAMETER\s+num_ctx\s+", ln, re.IGNORECASE) for ln in lines):
        lines.append(f"PARAMETER num_ctx {int(num_ctx)}")
    return "\n".join(lines) + "\n"


def import_bundle(bundle_path: str, dest: str | None = None, cfg: dict | None = None,
                  install: bool = False, tag: str | None = None, num_ctx: int | None = None,
                  no_create: bool = False, archive_dir: str | None = None,
                  dry_run: bool = False) -> dict:
    bp = Path(bundle_path).expanduser()
    if not bp.is_file():
        raise ConfigError(f"bundle not found: {bundle_path}")
    if num_ctx is not None and int(num_ctx) <= 0:
        raise ConfigError("--num-ctx must be a positive integer")

    if cfg is not None:
        dest_dir = run_dir(cfg)
    elif dest:
        dest_dir = Path(dest).expanduser()
    else:
        dest_dir = default_bundle_dest(bp, archive_dir)

    try:
        tf = tarfile.open(bp, "r:*")
    except tarfile.TarError as e:
        raise KryptosError(f"not a readable tar archive: {bp.name} ({e})")
    with tf:
        members = _strip_common_root(safe_members(tf))
        files = [(m, rel) for m, rel in members if m.isfile()]
        names = [rel for _, rel in files]
        if SUMS not in names:
            raise KryptosError(f"bundle has no {SUMS}; refusing to import an unverifiable bundle")

        result: dict = {"command": "import-bundle", "ok": True, "bundle": str(bp),
                        "dest": str(dest_dir), "members": names, "dry_run": dry_run}
        if dry_run:
            info = {}
            for m, rel in files:
                if rel == BUNDLE_META:
                    f = tf.extractfile(m)
                    try:
                        info = json.loads(f.read().decode()) if f else {}
                    except (ValueError, UnicodeDecodeError):
                        info = {}
            result.update({"status": "planned", "bundle_metadata": info})
            return result

        dest_dir.parent.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix=".kryptos-bundle-", dir=dest_dir.parent))
        try:
            root = stage.resolve()
            for m, rel in members:
                target = (stage / rel).resolve()
                if target != root and root not in target.parents:
                    raise KryptosError(f"bundle member escapes the destination: {m.name!r}")
                if m.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                f = tf.extractfile(m)
                if f is None:
                    raise KryptosError(f"cannot read bundle member: {rel}")
                with open(target, "wb") as o:
                    shutil.copyfileobj(f, o, IO_BLOCK)

            recorded = _parse_sums((stage / SUMS).read_text(errors="replace"))
            if not recorded:
                raise KryptosError(f"{SUMS} in the bundle is empty")
            failed, missing = [], []
            for rel, want in sorted(recorded.items()):
                chk = _check_member(tarfile.TarInfo(rel))
                p = stage / chk
                if not p.is_file():
                    missing.append(rel)
                elif sha256_file(p) != want:
                    failed.append(rel)
            unrecorded = sorted(set(names) - set(recorded) - {SUMS})
            if failed or missing or unrecorded:
                raise KryptosError(
                    f"bundle {SUMS} verification failed"
                    + (f"; mismatched: {', '.join(failed)}" if failed else "")
                    + (f"; missing: {', '.join(missing)}" if missing else "")
                    + (f"; not listed in {SUMS}: {', '.join(unrecorded)}" if unrecorded else ""),
                    hint="the bundle is corrupt or was modified; copy it again from the source machine")

            meta = _load_json(stage / BUNDLE_META) or {}
            ggufs = sorted(rel for rel in names if rel.lower().endswith(".gguf") and not is_mmproj(rel))
            gguf_rel = meta.get("gguf") if meta.get("gguf") in names else (ggufs[0] if ggufs else None)
            if gguf_rel is None:
                raise KryptosError("bundle contains no model .gguf")
            mm_rel = meta.get("mmproj") if meta.get("mmproj") in names else None
            if mm_rel is None:
                mm_rel = next((rel for rel in names if rel.lower().endswith(".gguf") and is_mmproj(rel)), None)

            dest_dir.mkdir(parents=True, exist_ok=True)
            restored = _restore_layout(stage, dest_dir)
            # Re-verify restored payload at the destination.
            for rel, want in recorded.items():
                if sha256_file(dest_dir / rel) != want:
                    raise KryptosError(f"restored file failed {SUMS} check: {rel}")
        finally:
            shutil.rmtree(stage, ignore_errors=True)

    name = meta.get("name") or (cfg["name"] if cfg else None) or bundle_stem(bp)
    quant = meta.get("quant")
    model_tag = tag or meta.get("ollama_tag") or (f"kryptos-{name}:{str(quant).lower()}" if quant else f"{name}:latest")
    ctx = int(num_ctx) if num_ctx is not None else int(meta.get("num_ctx") or DEFAULT_NUM_CTX)
    result.update({
        "status": "imported", "name": name, "quant": quant, "ollama_tag": model_tag, "num_ctx": ctx,
        "gguf": str(dest_dir / gguf_rel), "mmproj": str(dest_dir / mm_rel) if mm_rel else None,
        "restored": restored, "sha256_verified": True, "created": False,
        "bundle_metadata": meta,
    })

    if install and not no_create:
        if not shutil.which("ollama"):
            raise DependencyError("ollama not found on PATH; the bundle was imported and verified",
                                  hint=f"install Ollama, or re-run with --no-create; then create the model from "
                                       f"{dest_dir}/Modelfile")
        runnable = _runnable_modelfile(dest_dir, gguf_rel, mm_rel, ctx)
        mf_run = dest_dir / "Modelfile.ollama"
        mf_run.write_text(runnable)
        r = subprocess.run(["ollama", "create", model_tag, "-f", mf_run.name], cwd=dest_dir,
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise KryptosError(f"ollama create failed: {(r.stderr or r.stdout).strip()[-800:]}")
        result.update({"status": "created", "created": True, "ollama_modelfile": str(mf_run),
                       "next": f"ollama run {model_tag}"})
    else:
        result["next"] = (f"kryptos publish-release <config.yaml> --tag <tag>" if cfg is not None
                          else f"ollama create {model_tag} -f Modelfile (in {dest_dir})")
        if cfg is not None:
            result["publish_hint"] = "kryptos publish-release <config.yaml> --tag <tag>"
    return result


def format_import(r: dict) -> str:
    lines = [f"{r.get('command', 'import-bundle')}: {r['status']}"]
    if r.get("name"):
        lines[0] += f" {r['name']}" + (f" ({r['quant']})" if r.get("quant") else "")
    lines.append(f"  dest: {r['dest']}")
    if r.get("members"):
        lines.append("  members: " + ", ".join(r["members"]))
    if r.get("sha256_verified"):
        lines.append(f"  {SUMS}: verified")
    if r.get("ollama_tag"):
        lines.append(f"  ollama tag: {r['ollama_tag']} (num_ctx {r.get('num_ctx')})")
    if r.get("next"):
        lines.append(f"  next: {r['next']}")
    return "\n".join(lines)
