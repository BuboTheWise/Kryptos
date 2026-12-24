"""Base (zero-ML) GGUF archive + Ollama install, matching Pithos model-install conventions.

`kryptos install-gguf` takes a Hugging Face GGUF reference
(`[hf.co/]<org>/<repo>:<quant>` or a `https://huggingface.co/` URL) or a
local `.gguf` file / directory of split shards, and:

1. archives the published files under `<archive-root>/<org>/<repo>/`
   (archive root: `--archive-dir`, `$PITHOS_MODEL_ARCHIVE`, `~/models/archive`),
2. writes/updates `SHA256SUMS` (standard `sha256sum` format, verifiable with
   `sha256sum -c`),
3. merges split shards with `llama-gguf-split --merge` when available,
4. writes `Modelfile` (+ `Modelfile.<quant>`) with `PARAMETER num_ctx 65536`,
5. runs `ollama create <name> -f Modelfile` unless `--no-create` / `--dry-run`.

Only the Python standard library and (for Hub references) `huggingface_hub`
are used. No torch / transformers.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

from .errors import ConfigError, DependencyError, KryptosError

DEFAULT_ARCHIVE_ROOT = "~/models/archive"
DEFAULT_NUM_CTX = 65536
SPLIT_RE = re.compile(r"^(?P<base>.+)-(?P<idx>\d{5})-of-(?P<n>\d{5})\.gguf$", re.IGNORECASE)
HF_PREFIXES = ("hf.co/", "https://huggingface.co/", "http://huggingface.co/", "huggingface.co/")
QWEN4_DEFAULTS = [("temperature", "1.0"), ("top_p", "0.95"), ("top_k", "20"),
                  ("min_p", "0.01"), ("presence_penalty", "1.5")]


def sha256_file(path: Path, chunk: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def archive_root(arg: str | None = None) -> Path:
    root = arg or os.environ.get("PITHOS_MODEL_ARCHIVE") or DEFAULT_ARCHIVE_ROOT
    return Path(root).expanduser()


def tag_slug(tag: str) -> str:
    return re.sub(r"[^a-z0-9._-]", "-", tag.lower())


def _is_qwen4(blob: str) -> bool:
    return "qwen4" in blob.lower()


def is_mmproj(path: str) -> bool:
    return "mmproj" in Path(path).name.lower()


def split_info(path: str) -> tuple[str, int, int] | None:
    m = SPLIT_RE.match(Path(path).name)
    if not m:
        return None
    return m.group("base"), int(m.group("idx")), int(m.group("n"))


def merged_name(first_shard: str) -> str:
    return re.sub(r"-00001-of-\d{5}\.gguf$", ".gguf", first_shard, flags=re.IGNORECASE)


def parse_source(source: str) -> dict:
    """Classify the source argument.

    Returns {"kind": "local", "path": Path} or
    {"kind": "hf", "repo_id": "org/repo", "tag": str | None}.
    """
    s = (source or "").strip()
    if not s:
        raise ConfigError("no source given")
    remote = parse_remote_source(s)
    if remote is not None:
        return remote
    p = Path(s).expanduser()
    if p.exists():
        return {"kind": "local", "path": p}
    looks_local = (s.startswith(("/", "./", "../", "~")) or
                   (s.lower().endswith(".gguf") and "/" in s and not s.startswith(HF_PREFIXES)))
    if looks_local:
        raise ConfigError(f"local path not found: {s}")

    ref = s
    for pre in HF_PREFIXES:
        if ref.startswith(pre):
            ref = ref[len(pre):]
            break
    ref = ref.strip("/")
    if ref.startswith("models/"):
        ref = ref[len("models/"):]
    tag = None
    if ":" in ref:
        ref, tag = ref.split(":", 1)
        tag = tag.strip() or None
    parts = ref.split("/")
    if len(parts) > 3 and parts[2] in ("resolve", "blob", "tree"):
        file_path = "/".join(parts[4:]) if len(parts) > 4 else ""
        ref = "/".join(parts[:2])
        if file_path and tag is None:
            tag = file_path
    parts = ref.split("/")
    if len(parts) != 2 or not all(parts):
        raise ConfigError(
            f"expected [hf.co/]<org>/<repo>:<quant>, a huggingface.co URL, or a local .gguf path; got: {source!r}")
    return {"kind": "hf", "repo_id": ref, "tag": tag}


def resolve_quant(files: list[str], tag: str) -> list[str]:
    """Pick the GGUF file(s) for a quant tag, using the Pithos model-install matching order."""
    ggufs = [f for f in files if f.lower().endswith(".gguf") and not is_mmproj(f)]
    tl = tag.strip().strip("/").lower()

    def units_of(matches: list[str]) -> list[list[str]]:
        units: dict[str, list[str]] = {}
        for f in matches:
            si = split_info(f)
            key = str(Path(f).parent / si[0]).lower() if si else f.lower()
            units.setdefault(key, []).append(f)
        out = []
        for members in units.values():
            members = sorted(members)
            si = split_info(members[0])
            if si:
                total = si[2]
                idx = sorted(split_info(m)[1] for m in members)
                if idx != list(range(1, total + 1)):
                    missing = sorted(set(range(1, total + 1)) - set(idx))
                    raise KryptosError(
                        f"split GGUF set for {tag!r} is incomplete; missing shard(s) {missing} of {total}")
            out.append(members)
        return out

    def pick(matches: list[str]) -> list[str] | None:
        if not matches:
            return None
        units = units_of(matches)
        if len(units) > 1:
            cands = sorted(u[0] for u in units)
            raise ConfigError(f"tag {tag!r} matches more than one quant; pass an exact file. Candidates: "
                              + ", ".join(cands))
        return units[0]

    if tl:
        # 1. exact file name or path ending in .gguf (a shard names its whole split set)
        exact = [f for f in ggufs if f.lower() == tl or f.lower().endswith("/" + tl)]
        if exact and split_info(exact[0]):
            si0 = split_info(exact[0])
            d0 = Path(exact[0]).parent
            exact = [f for f in ggufs if Path(f).parent == d0 and split_info(f)
                     and split_info(f)[0].lower() == si0[0].lower()]
        r = pick(exact)
        if r:
            return r
        # 2. quant subfolder named like the tag
        r = pick([f for f in ggufs if any(part.lower() == tl for part in Path(f).parts[:-1])])
        if r:
            return r

        # 3. <stem>-<tag>.gguf or <tag>.gguf
        def stem_match(f: str, tl3: str) -> bool:
            name = Path(f).name.lower()
            si = split_info(name)
            base = (si[0] + ".gguf") if si else name
            return base == tl3 + ".gguf" or base.endswith("-" + tl3 + ".gguf")
        tl3 = _strip_gguf(tl)
        r = pick([f for f in ggufs if stem_match(f, tl3)])
        if r:
            return r
        # 4. single loose match
        r = pick([f for f in ggufs if tl in Path(f).name.lower()])
        if r:
            return r
    else:
        r = pick(ggufs)
        if r:
            return r
    avail = sorted({(str(Path(f).parent / split_info(f)[0]) if split_info(f) else f) for f in ggufs})
    raise ConfigError(f"no GGUF matches tag {tag!r}. Available: " + (", ".join(avail) or "none"))


def find_mmproj(files: list[str], quant_files: list[str]) -> str | None:
    """Pick the vision projector: prefer one in the quant's folder, then F16/BF16."""
    projs = sorted(f for f in files if f.lower().endswith(".gguf") and is_mmproj(f))
    if not projs:
        return None
    qdir = Path(quant_files[0]).parent
    same = [f for f in projs if Path(f).parent == qdir]
    pool = same or projs
    for pref in ("f16", "bf16"):
        for f in pool:
            n = Path(f).name.lower().replace("bf16", "")
            if pref in n:
                return f
    return pool[0]


def resolve_local(path: Path, tag: str | None = None) -> tuple[Path, list[str], str | None]:
    """Return (base_dir, quant files relative to base_dir, mmproj relative path or None)."""
    if path.is_file():
        if not path.name.lower().endswith(".gguf"):
            raise ConfigError(f"not a .gguf file: {path}")
        d = path.parent
        names_all = sorted(x.name for x in d.iterdir() if x.is_file())
        si = split_info(path.name)
        if si:
            rels = resolve_quant(names_all, si[0] + ".gguf")
        elif tag:
            rels = resolve_quant(names_all, tag)
        else:
            rels = [path.name]
        return d, rels, find_mmproj(names_all, rels)
    if path.is_dir():
        files = sorted({str(x.relative_to(path)) for x in path.rglob("*")
                        if x.is_file() and x.name.lower().endswith(".gguf")})
        if not files:
            raise ConfigError(f"no .gguf files in directory: {path}")
        non_proj = [f for f in files if not is_mmproj(f)]
        if not non_proj:
            raise ConfigError(f"directory holds only projector files: {path}")
        merged = {merged_name(g).lower() for g in non_proj if split_info(g)}
        if tag:
            rels = resolve_quant(files, tag)
        else:
            units = set()
            for f in non_proj:
                si = split_info(f)
                if not si and f.lower() in merged:
                    continue  # merged convenience copy of a split set
                units.add(str(Path(f).parent / si[0]).lower() if si else f.lower())
            if len(units) > 1:
                raise ConfigError("directory holds more than one quant; pass --quant. Candidates: "
                                  + ", ".join(sorted(units)))
            u = next(iter(units))
            first = next(f for f in non_proj if (str(Path(f).parent / split_info(f)[0]).lower()
                                                 if split_info(f) else f.lower()) == u)
            si = split_info(first)
            rels = resolve_quant(files, si[0] + ".gguf" if si else first)
        return path, rels, find_mmproj(files, rels)
    raise ConfigError(f"local path not found: {path}")


# ---------------------------------------------------------------- SHA256SUMS

def read_sums(model_dir: Path) -> dict[str, str]:
    sums = model_dir / "SHA256SUMS"
    out: dict[str, str] = {}
    if not sums.is_file():
        return out
    for line in sums.read_text().splitlines():
        n = line.find("  ")
        if n <= 0:
            n = line.find(" *")
            if n <= 0:
                continue
        out[line[n + 2:]] = line[:n].strip().lower()
    return out


def write_sums(model_dir: Path, entries: dict[str, str]) -> None:
    cur = read_sums(model_dir)
    cur.update(entries)
    text = "".join(f"{h}  {rel}\n" for rel, h in sorted(cur.items()))
    tmp = model_dir / "SHA256SUMS.tmp"
    tmp.write_text(text)
    tmp.replace(model_dir / "SHA256SUMS")


def verify_sums(model_dir: Path, rels: list[str] | None = None) -> dict:
    recorded = read_sums(model_dir)
    targets = rels if rels is not None else sorted(recorded)
    checked, failed, missing, unrecorded = [], [], [], []
    for rel in targets:
        p = model_dir / rel
        if rel not in recorded:
            unrecorded.append(rel)
            continue
        if not p.is_file():
            missing.append(rel)
            continue
        (checked if sha256_file(p) == recorded[rel] else failed).append(rel)
    return {"ok": not failed and not missing and not unrecorded and bool(checked),
            "checked": checked, "failed": failed, "missing": missing, "unrecorded": unrecorded}


# ---------------------------------------------------------------- Modelfile

def build_modelfile(*, name: str, source_comment: str | None, from_rel: str | None,
                    shards: list[str] | None, num_ctx: int, mmproj_rel: str | None = None,
                    adapter: str | None = None, system: str | None = None,
                    template: str | None = None, kv_cache: str | None = None,
                    profile: str | None = None, renderer: str | None = None,
                    parser: str | None = None, params: list[str] | None = None,
                    family_blob: str = "") -> str:
    lines = [f"# ollama name: {name}"]
    if source_comment:
        lines.append(f"# source: {source_comment}")
    if from_rel:
        lines.append(f"FROM ./{from_rel}")
    else:
        first = shards[0] if shards else "<first-shard>"
        merged = merged_name(first)
        lines.append("# Split GGUF. Merge the shards, then uncomment FROM:")
        lines.append(f"#   llama-gguf-split --merge {first} {merged}")
        lines.append(f"# FROM ./{merged}")
    if mmproj_rel:
        # Ollama takes an extra GGUF (vision projector) as a second FROM line.
        lines.append(f"FROM ./{mmproj_rel}")
    if adapter:
        lines.append(f"ADAPTER {adapter}")
    lines.append(f"PARAMETER num_ctx {int(num_ctx)}")
    if profile == "headless":
        lines.append("# profile: headless")
    elif profile == "gui":
        lines.append("# profile: gui")
        lines.append("# shares memory with the desktop")
    if kv_cache:
        lines.append(f"# kv cache: {kv_cache} (runtime setting, not a Modelfile instruction; "
                     f"e.g. OLLAMA_KV_CACHE_TYPE={kv_cache} with flash attention)")
    over: dict[str, str] = {}
    for kv in params or []:
        if "=" not in kv:
            raise ConfigError(f"--param expects key=value, got: {kv!r}")
        k, v = kv.split("=", 1)
        over[k.strip()] = v.strip()
    q4 = _is_qwen4(family_blob)
    if q4:
        renderer = renderer or "qwen4"
        parser = parser or "qwen4"
    if renderer:
        lines.append(f"RENDERER {renderer}")
    if parser:
        lines.append(f"PARSER {parser}")
    if q4:
        for k, v in QWEN4_DEFAULTS:
            if k not in over:
                lines.append(f"PARAMETER {k} {v}")
    for k, v in over.items():
        if k == "num_ctx" or not v:
            continue
        lines.append(f"PARAMETER {k} {v}")
    if template is not None:
        lines.append('TEMPLATE """' + template.rstrip("\n") + '"""')
    if system is not None:
        lines.append('SYSTEM """' + system.rstrip("\n") + '"""')
    if over.get("num_ctx"):
        lines = [f"PARAMETER num_ctx {over['num_ctx']}" if ln.startswith("PARAMETER num_ctx ") else ln
                 for ln in lines]
    return "\n".join(lines) + "\n"


def _strip_gguf(s: str) -> str:
    return s[:-5] if s.lower().endswith(".gguf") else s


def default_name(repo: str, tag: str | None) -> str:
    """Pithos default: repo name without -GGUF plus quant, lowercased."""
    base = Path(repo).name
    for suf in ("-GGUF", "-gguf"):
        if base.endswith(suf):
            base = base[: -len(suf)]
    base = _strip_gguf(base)
    if not tag:
        return tag_slug(base) + ":latest"
    stem = _strip_gguf(Path(tag).name)
    si = split_info(stem + ".gguf")
    if si:
        stem = si[0]
    if stem.lower().startswith(base.lower() + "-"):
        stem = stem[len(base) + 1:]
    return f"{tag_slug(base)}:{tag_slug(stem)}"


# ---------------------------------------------------------------- hub / merge

def _hub_files(repo_id: str, revision: str | None) -> list[str]:
    from . import hub
    return [f["path"] for f in hub.repo_files(repo_id, revision)]


def _hub_download(repo_id: str, filename: str, model_dir: Path, revision: str | None) -> Path:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as e:  # pragma: no cover
        raise DependencyError("huggingface_hub is not installed", hint="pip install huggingface_hub") from e
    from .hub import _token
    try:
        out = hf_hub_download(repo_id=repo_id, filename=filename, revision=revision,
                              local_dir=str(model_dir), token=_token())
    except Exception as e:
        raise KryptosError(f"download failed for {repo_id}/{filename}: {e}",
                           hint="downloads are resumable; re-run the same command to continue") from e
    return Path(out)


def _hub_fetch_optional(repo_id: str, files: list[str], model_dir: Path, revision: str | None) -> None:
    for cand in ("README.md", "LICENSE", "LICENSE.md"):
        if cand in files and not (model_dir / cand).exists():
            try:
                _hub_download(repo_id, cand, model_dir, revision)
            except KryptosError:
                pass


def find_gguf_split(explicit: str | None = None) -> str | None:
    if explicit and not (os.path.isfile(explicit) and os.access(explicit, os.X_OK)):
        raise ConfigError(f"--gguf-split is not an executable file: {explicit}")
    cands = [explicit, os.environ.get("LLAMA_GGUF_SPLIT"), shutil.which("llama-gguf-split"),
             "/usr/bin/llama-gguf-split", "/usr/local/bin/llama-gguf-split",
             "/opt/llama.cpp/bin/llama-gguf-split"]
    for c in cands:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return None


def merge_shards(model_dir: Path, shards: list[str], tool: str) -> str:
    first = shards[0]
    out_rel = merged_name(first)
    out = model_dir / out_rel
    tmp = out.with_name(out.name + ".merge-tmp")
    if tmp.exists():
        tmp.unlink()
    r = subprocess.run([tool, "--merge", str(model_dir / first), str(tmp)], capture_output=True, text=True)
    if r.returncode != 0 or not tmp.is_file():
        if tmp.exists():
            tmp.unlink()
        raise KryptosError(f"llama-gguf-split --merge failed (exit {r.returncode}): "
                           f"{(r.stderr or r.stdout).strip()[-500:]}. The shards were kept.")
    shard_total = sum((model_dir / s).stat().st_size for s in shards)
    if abs(tmp.stat().st_size - shard_total) > 0.01 * shard_total:
        tmp.unlink()
        raise KryptosError("merged GGUF size is not within 1% of the shard sizes; partial merge deleted")
    tmp.replace(out)
    return out_rel


def _under_archive(base: Path, root: Path) -> tuple[Path, str, str] | None:
    """If base is inside <root>/<org>/<repo>[/...], return (model_dir, org, repo)."""
    try:
        rel = base.resolve().relative_to(root.resolve())
    except ValueError:
        return None
    if len(rel.parts) >= 2:
        return root / rel.parts[0] / rel.parts[1], rel.parts[0], rel.parts[1]
    return None


# ---------------------------------------------------------------- main

def install_gguf(source: str, *, name: str | None = None, archive_dir: str | None = None,
                 num_ctx: int = DEFAULT_NUM_CTX, quant: str | None = None,
                 mmproj: str | None = None, no_mmproj: bool = False, adapter: str | None = None,
                 system: str | None = None, system_file: str | None = None,
                 template: str | None = None, template_file: str | None = None,
                 kv_cache: str | None = None, profile: str | None = None,
                 renderer: str | None = None, parser: str | None = None,
                 params: list[str] | None = None, revision: str | None = None,
                 gguf_split: str | None = None, no_create: bool = False, dry_run: bool = False,
                 verify_only: bool = False, sha256: str | None = None) -> dict:
    if num_ctx <= 0:
        raise ConfigError("--num-ctx must be a positive integer")
    if profile and profile not in ("headless", "gui"):
        raise ConfigError("--profile must be headless or gui")
    if system_file:
        system = Path(system_file).expanduser().read_text()
    if template_file:
        template = Path(template_file).expanduser().read_text()
    if adapter and not Path(adapter).expanduser().exists():
        raise ConfigError(f"adapter not found: {adapter}")

    # Portable bundles made by 'kryptos bundle': delegate to import-bundle.
    local_candidate = Path(source.strip()).expanduser() if source else None
    if local_candidate is not None and local_candidate.is_file() and \
            local_candidate.name.lower().endswith((".tar", ".tar.gz", ".tgz")):
        from . import bundle as _bundle
        unsupported = [k for k, v in (("quant", quant), ("mmproj", mmproj), ("adapter", adapter),
                                      ("system", system or system_file), ("template", template or template_file))
                       if v]
        r = _bundle.import_bundle(str(local_candidate), dest=None, cfg=None, install=not (no_create or dry_run),
                                  tag=name,
                                  num_ctx=int(num_ctx) if int(num_ctx) != DEFAULT_NUM_CTX else None,
                                  no_create=no_create, archive_dir=archive_dir, dry_run=dry_run)
        r["command"] = "install-gguf"
        r["via"] = "import-bundle"
        r["source"] = source
        r["model_dir"] = r["dest"]
        if unsupported:
            r.setdefault("warnings", []).append(
                "ignored for bundles (the bundled Modelfile is used): " + ", ".join(unsupported))
        return r

    src = parse_source(source)
    root = archive_root(archive_dir)
    if src["kind"] in ("gh", "url"):
        if system_file:
            system = Path(system_file).expanduser().read_text()
        if template_file:
            template = Path(template_file).expanduser().read_text()
        mf_extra = {"adapter": adapter, "system": system, "template": template, "kv_cache": kv_cache,
                    "profile": profile, "renderer": renderer, "parser": parser, "params": params}
        result = {"command": "install-gguf", "source": source, "dry_run": dry_run,
                  "num_ctx": int(num_ctx), "archive_root": str(root)}
        if src["kind"] == "gh":
            return install_github_release(src, root=root, name=name, num_ctx=int(num_ctx),
                                          no_mmproj=no_mmproj, no_create=no_create or dry_run,
                                          dry_run=dry_run, verify_only=verify_only, quant=quant,
                                          result=result, mf_extra=mf_extra,
                                          num_ctx_explicit=int(num_ctx) != DEFAULT_NUM_CTX)
        return install_url(src, root=root, name=name, num_ctx=int(num_ctx), no_create=no_create,
                           dry_run=dry_run, verify_only=verify_only, sha256=sha256,
                           result=result, mf_extra=mf_extra)
    result: dict = {"command": "install-gguf", "source": source, "dry_run": dry_run,
                    "num_ctx": int(num_ctx), "archive_root": str(root)}
    warnings: list[str] = []
    listing: list[str] = []
    in_place = False
    mm_abs: Path | None = None

    if src["kind"] == "hf":
        repo_id = src["repo_id"]
        tag = quant or src["tag"]
        org, repo = repo_id.split("/")
        model_dir = root / org / repo
        local_names = sorted(str(x.relative_to(model_dir)) for x in model_dir.rglob("*")
                             if x.is_file()) if model_dir.is_dir() else []
        rels = None
        if tag and local_names and not dry_run:
            try:
                cand = resolve_quant(local_names, tag)
                mm_c = None if no_mmproj else (mmproj or find_mmproj(local_names, cand))
                if verify_sums(model_dir, cand + ([mm_c] if mm_c and (model_dir / mm_c).is_file() else []))["ok"]:
                    rels, listing = cand, local_names
                    result["network"] = "skipped (archived files pass SHA256SUMS)"
            except (ConfigError, KryptosError):
                rels = None
        if rels is None:
            listing = _hub_files(repo_id, revision)
            if not tag:
                try:
                    rels = resolve_quant(listing, "")
                except (ConfigError, KryptosError):
                    raise ConfigError(f"add a quant tag: hf.co/{repo_id}:<quant>")
            else:
                rels = resolve_quant(listing, tag)
        mm = None if no_mmproj else (mmproj or find_mmproj(listing, rels))
        if mm and mm not in listing and not (model_dir / mm).is_file():
            raise ConfigError(f"mmproj not found in repo listing: {mm}")
        source_comment = f"hf.co/{repo_id}:{tag}" if tag else f"hf.co/{repo_id}"
        model_name = name or default_name(repo, tag or Path(rels[0]).name)
        result.update({"repo_id": repo_id, "tag": tag})
    else:
        path: Path = src["path"]
        base, rels, auto_mm = resolve_local(path, quant)
        mm = None if no_mmproj else (mmproj or auto_mm)
        if mm:
            mp = Path(mm).expanduser()
            if mp.is_file() and (mp.is_absolute() or mp.parent != base):
                mm_abs = mp.resolve()
            elif not (base / mm).is_file():
                raise ConfigError(f"mmproj not found: {mm}")
        under = _under_archive(base, root)
        si = split_info(rels[0])
        stem = si[0] if si else Path(rels[0]).stem
        if under:
            model_dir, org, repo = under
            in_place = True
            model_name = name or default_name(repo, quant or stem)
        elif path.is_dir():
            repo = base.name
            parent = base.resolve().parent.name
            org = parent if parent and parent.lower() not in ("models", "archive", "local", "") else "local"
            model_dir = root / org / repo
            model_name = name or default_name(repo, quant or stem)
        else:
            # loose local file: archive under local/<stem>/ and name it after the file
            org, repo = "local", stem
            model_dir = root / org / repo
            model_name = name or (tag_slug(stem) + ":latest")
        source_comment = None
        result.update({"local_path": str(path), "tag": quant})

    result["model_dir"] = str(model_dir)
    result["name"] = model_name
    is_split = bool(split_info(rels[0]))
    first_shard = rels[0]
    merged_rel = merged_name(first_shard) if is_split else None
    result.update({"files": list(rels), "split": is_split})
    mm_display = mm_abs.name if mm_abs is not None else mm

    if verify_only:
        extra = [merged_rel] if merged_rel and (model_dir / merged_rel).exists() else []
        mmrel = [mm_display] if mm_display and (model_dir / mm_display).exists() else []
        v = verify_sums(model_dir, list(rels) + mmrel + extra)
        result.update({"verify": v, "status": "verified" if v["ok"] else "verify-failed", "ok": v["ok"],
                       "mmproj": mm_display})
        return result

    if dry_run:
        from_rel = rels[0] if not is_split else (
            merged_rel if (merged_rel and (model_dir / merged_rel).exists()) or find_gguf_split(gguf_split)
            else None)
        mf = build_modelfile(name=model_name, source_comment=source_comment, from_rel=from_rel,
                             shards=rels if is_split else None, num_ctx=num_ctx,
                             mmproj_rel=mm_display, adapter=adapter, system=system, template=template,
                             kv_cache=kv_cache, profile=profile, renderer=renderer, parser=parser,
                             params=params, family_blob=" ".join([model_dir.name, *rels]))
        result.update({"status": "planned", "ok": True, "mmproj": mm_display,
                       "would_archive": list(rels) + ([mm_display] if mm_display else []),
                       "sha256sums": str(model_dir / "SHA256SUMS"),
                       "modelfile": str(model_dir / "Modelfile"), "modelfile_text": mf,
                       "create": not no_create})
        return result

    model_dir.mkdir(parents=True, exist_ok=True)
    recorded = read_sums(model_dir)
    archived: list[str] = []

    if src["kind"] == "hf":
        for rel in list(rels) + ([mm] if mm else []):
            dst = model_dir / rel
            if dst.is_file() and rel in recorded and sha256_file(dst) == recorded[rel]:
                archived.append(rel)
                continue
            if dst.is_file() and rel in recorded:
                warnings.append(f"{rel} failed SHA256SUMS; re-downloading")
            _hub_download(repo_id, rel, model_dir, revision)
            if not dst.is_file():
                raise KryptosError(f"download did not produce {dst}")
            archived.append(rel)
        _hub_fetch_optional(repo_id, listing, model_dir, revision)
    else:
        for rel in rels:
            s = base / rel
            d = model_dir / rel
            d.parent.mkdir(parents=True, exist_ok=True)
            if s.resolve() != d.resolve():
                if not (d.is_file() and d.stat().st_size == s.stat().st_size
                        and sha256_file(d) == sha256_file(s)):
                    shutil.copy2(s, d)
            archived.append(rel)
        if mm:
            if mm_abs is not None:
                ms, mrel = mm_abs, mm_abs.name
            else:
                ms, mrel = base / mm, mm
            md = model_dir / mrel
            md.parent.mkdir(parents=True, exist_ok=True)
            if ms.resolve() != md.resolve():
                shutil.copy2(ms, md)
            mm = mrel
            archived.append(mrel)

    write_sums(model_dir, {rel: sha256_file(model_dir / rel) for rel in archived})
    v = verify_sums(model_dir, archived)
    if not v["ok"]:
        raise KryptosError(f"SHA256SUMS verification failed: {v}")

    from_rel: str | None = rels[0]
    merge_status = "not-split"
    if is_split:
        shard_total = sum((model_dir / s).stat().st_size for s in rels)
        merged_path = model_dir / merged_rel
        if merged_path.is_file() and abs(merged_path.stat().st_size - shard_total) <= 0.01 * shard_total \
                and (merged_rel not in read_sums(model_dir) or verify_sums(model_dir, [merged_rel])["ok"]):
            from_rel, merge_status = merged_rel, "already-merged"
            if merged_rel not in read_sums(model_dir):
                write_sums(model_dir, {merged_rel: sha256_file(merged_path)})
        else:
            if merged_path.is_file():
                merged_path.unlink()  # partial or corrupt merge
            tool = find_gguf_split(gguf_split)
            if tool:
                from_rel = merge_shards(model_dir, rels, tool)
                write_sums(model_dir, {from_rel: sha256_file(model_dir / from_rel)})
                merge_status = "merged"
            else:
                from_rel = None
                merge_status = "needs-merge (llama-gguf-split not found)"
                warnings.append("split GGUF: llama-gguf-split not found; Modelfile FROM stays commented "
                                f"until merged: llama-gguf-split --merge {first_shard} {merged_rel}")
    result["merge"] = merge_status

    mf_text = build_modelfile(name=model_name, source_comment=source_comment, from_rel=from_rel,
                              shards=rels if is_split else None, num_ctx=num_ctx, mmproj_rel=mm,
                              adapter=adapter, system=system, template=template, kv_cache=kv_cache,
                              profile=profile, renderer=renderer, parser=parser, params=params,
                              family_blob=" ".join([model_dir.name, *rels]))
    mf = model_dir / "Modelfile"
    mf.write_text(mf_text)
    slug_src = _strip_gguf(Path(str(result.get("tag") or Path(rels[0]).name)).name)
    si_ = split_info(slug_src + ".gguf")
    if si_:
        slug_src = si_[0]
    elif is_split and split_info(rels[0]):
        slug_src = split_info(rels[0])[0]
    (model_dir / f"Modelfile.{tag_slug(slug_src)}").write_text(mf_text)
    result.update({"modelfile": str(mf), "modelfile_text": mf_text, "mmproj": mm,
                   "sha256sums": str(model_dir / "SHA256SUMS"), "archived": archived,
                   "sha256_verified": True, "in_place": in_place})

    if no_create:
        result.update({"status": "archived", "created": False,
                       "next": f"cd {model_dir} && sha256sum -c SHA256SUMS && "
                               f"ollama create {model_name} -f Modelfile"})
    elif from_rel is None:
        raise DependencyError("split GGUF needs llama-gguf-split to merge before 'ollama create'",
                              hint=f"install llama.cpp, then run: llama-gguf-split --merge "
                                   f"{model_dir / first_shard} {model_dir / merged_rel}; "
                                   "or re-run with --no-create to only archive")
    else:
        if not shutil.which("ollama"):
            raise DependencyError("ollama not found on PATH; files are archived and the Modelfile is written",
                                  hint=f"install Ollama, or re-run with --no-create; then: cd {model_dir} && "
                                       f"ollama create {model_name} -f Modelfile")
        r = subprocess.run(["ollama", "create", model_name, "-f", "Modelfile"], cwd=model_dir,
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise KryptosError(f"ollama create failed: {(r.stderr or r.stdout).strip()[-800:]}")
        result.update({"status": "created", "created": True, "next": f"ollama run {model_name}"})
    result["warnings"] = warnings
    result["ok"] = True
    return result


# ---------------------------------------------------------------- GitHub releases / direct URLs

GH_RE = re.compile(r"^gh:(?P<owner>[A-Za-z0-9_.-]+)/(?P<repo>[A-Za-z0-9_.-]+)@(?P<tag>[^@/\\]+)$", re.IGNORECASE)
GH_URL_RE = re.compile(
    r"^https?://(?:www\.)?github\.com/(?P<owner>[A-Za-z0-9_.-]+)/(?P<repo>[A-Za-z0-9_.-]+)/releases/tag/(?P<tag>[^/?#]+)/?$",
    re.IGNORECASE)
PART_RE = re.compile(r"^(?P<base>.+)\.part(?P<idx>\d+)$")
GITHUB_API = "https://api.github.com"
USER_AGENT = "kryptos-install-gguf"
RELEASE_META = "kryptos-release.json"


def parse_remote_source(source: str) -> dict | None:
    """Return a gh/url source dict, or None if the source is not remote-release style."""
    s = (source or "").strip()
    m = GH_RE.match(s) or GH_URL_RE.match(s)
    if m:
        return {"kind": "gh", "owner": m.group("owner"), "repo": m.group("repo"), "tag": m.group("tag")}
    if s.lower().startswith("gh:"):
        raise ConfigError(f"expected gh:<owner>/<repo>@<tag>, got: {source!r}")
    if re.match(r"^https?://", s, re.IGNORECASE) and not s.lower().startswith(
            ("http://huggingface.co/", "https://huggingface.co/")):
        from urllib.parse import unquote, urlparse
        u = urlparse(s)
        fname = unquote(Path(u.path).name)
        if not u.netloc or not fname:
            raise ConfigError(f"URL does not name a file: {source!r}")
        if not (fname.lower().endswith(".gguf") or PART_RE.match(fname)):
            raise ConfigError(
                f"direct URL must point to a .gguf file (or use gh:<owner>/<repo>@<tag> for a GitHub release); "
                f"got: {source!r}")
        return {"kind": "url", "url": s, "host": u.netloc.lower(), "filename": fname}
    return None


class _StripAuthRedirect(__import__("urllib.request", fromlist=["x"]).HTTPRedirectHandler):
    """Drop the Authorization header when a download redirects to another host (e.g. a CDN)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None:
            from urllib.parse import urlparse
            if urlparse(newurl).netloc != urlparse(req.full_url).netloc:
                new.remove_header("Authorization")
        return new


def _open(url: str, headers: dict, timeout: float = 60):
    import urllib.error
    import urllib.request
    req = urllib.request.Request(url, headers=headers)
    opener = urllib.request.build_opener(_StripAuthRedirect)
    try:
        return opener.open(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        hint = None
        if e.code in (403, 429) and "api.github.com" in url:
            hint = "GitHub API rate limit may be exhausted; set GITHUB_TOKEN to raise it"
        if e.code == 404:
            hint = "check the owner, repo and release tag (the release must be public)"
        raise KryptosError(f"HTTP {e.code} fetching {url}", hint=hint) from e
    except urllib.error.URLError as e:
        raise KryptosError(f"network error fetching {url}: {e.reason}") from e


def _gh_headers(binary: bool = False) -> dict:
    h = {"Accept": "application/octet-stream" if binary else "application/vnd.github+json",
         "User-Agent": USER_AGENT, "X-GitHub-Api-Version": "2022-11-28"}
    tok = os.environ.get("GITHUB_TOKEN")
    if tok:
        h["Authorization"] = f"Bearer {tok}"
    return h


def github_release(owner: str, repo: str, tag: str) -> dict:
    from urllib.parse import quote
    url = f"{GITHUB_API}/repos/{owner}/{repo}/releases/tags/{quote(tag, safe='')}"
    with _open(url, _gh_headers()) as r:
        data = json.loads(r.read().decode("utf-8"))
    if not isinstance(data, dict):
        raise KryptosError(f"unexpected GitHub API response for {owner}/{repo}@{tag}")
    return data


def download_to(url: str, dest: Path, headers: dict | None = None) -> None:
    """Stream url into dest (via a .download temp file, then atomic rename)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".download")
    try:
        with _open(url, headers or {"User-Agent": USER_AGENT}, timeout=120) as r, open(tmp, "wb") as o:
            shutil.copyfileobj(r, o, 8 << 20)
        tmp.replace(dest)
    finally:
        if tmp.exists():
            tmp.unlink()


def _safe_asset_name(name: str) -> bool:
    return bool(name) and "/" not in name and "\\" not in name and name not in (".", "..")


def _wanted_asset(name: str) -> bool:
    n = name.lower()
    return (n.endswith(".gguf") or bool(PART_RE.match(name)) and ".gguf.part" in n
            or n in ("sha256sums", RELEASE_META, "modelfile") or n.startswith("modelfile."))


def _part_groups(names: list[str]) -> dict[str, list[str]]:
    groups: dict[str, list[tuple[int, str]]] = {}
    for n in names:
        m = PART_RE.match(n)
        if m and m.group("base").lower().endswith(".gguf"):
            groups.setdefault(m.group("base"), []).append((int(m.group("idx")), n))
    return {b: [n for _, n in sorted(v)] for b, v in groups.items()}


def _modelfile_kwargs(kw: dict) -> dict:
    return {k: kw.get(k) for k in ("adapter", "system", "template", "kv_cache", "profile",
                                  "renderer", "parser", "params")}


def _finish_install(model_dir: Path, model_name: str, from_rel: str, mm: str | None,
                    source_comment: str, num_ctx: int, no_create: bool, result: dict,
                    mf_extra: dict, slug: str) -> dict:
    mf_text = build_modelfile(name=model_name, source_comment=source_comment, from_rel=from_rel,
                              shards=None, num_ctx=num_ctx, mmproj_rel=mm,
                              family_blob=" ".join([model_name, from_rel]), **mf_extra)
    # Carry over extra PARAMETER lines from a published Modelfile (sampling defaults etc.).
    published = model_dir / "Modelfile.release"
    if published.is_file():
        have = {ln.split()[1] for ln in mf_text.splitlines() if ln.startswith("PARAMETER ") and len(ln.split()) > 2}
        extra = [ln for ln in published.read_text().splitlines()
                 if ln.startswith("PARAMETER ") and len(ln.split()) >= 3 and ln.split()[1] not in have]
        if extra:
            mf_text = mf_text.rstrip("\n") + "\n" + "\n".join(extra) + "\n"
    (model_dir / "Modelfile").write_text(mf_text)
    (model_dir / f"Modelfile.{tag_slug(slug)}").write_text(mf_text)
    # The local Modelfile differs from the published one; record the local files' hashes.
    local = ["Modelfile", f"Modelfile.{tag_slug(slug)}"]
    if (model_dir / "Modelfile.release").is_file():
        local.append("Modelfile.release")
    write_sums(model_dir, {n: sha256_file(model_dir / n) for n in local})
    result.update({"modelfile": str(model_dir / "Modelfile"), "modelfile_text": mf_text, "mmproj": mm})
    if no_create:
        result.update({"status": "archived", "created": False,
                       "next": f"cd {model_dir} && sha256sum -c SHA256SUMS && "
                               f"ollama create {model_name} -f Modelfile"})
    else:
        if not shutil.which("ollama"):
            raise DependencyError("ollama not found on PATH; files are archived and the Modelfile is written",
                                  hint=f"install Ollama, or re-run with --no-create; then: cd {model_dir} && "
                                       f"ollama create {model_name} -f Modelfile")
        r = subprocess.run(["ollama", "create", model_name, "-f", "Modelfile"], cwd=model_dir,
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise KryptosError(f"ollama create failed: {(r.stderr or r.stdout).strip()[-800:]}")
        result.update({"status": "created", "created": True, "next": f"ollama run {model_name}"})
    result["ok"] = True
    return result


def install_github_release(src: dict, *, root: Path, name: str | None, num_ctx: int,
                           no_mmproj: bool, no_create: bool, dry_run: bool, verify_only: bool,
                           quant: str | None, result: dict, mf_extra: dict,
                           num_ctx_explicit: bool = False) -> dict:
    from .release import reassemble_parts
    owner, repo, tag = src["owner"], src["repo"], src["tag"]
    if not _safe_asset_name(tag):
        raise ConfigError(f"invalid release tag: {tag!r}")
    model_dir = root / owner / repo / tag
    label = f"gh:{owner}/{repo}@{tag}"
    result.update({"source_kind": "github-release", "repo_id": f"{owner}/{repo}", "tag": tag,
                   "model_dir": str(model_dir), "warnings": []})
    warnings: list[str] = result["warnings"]

    rel = None
    assets: dict[str, dict] = {}
    if not verify_only:
        rel = github_release(owner, repo, tag)
        assets = {a["name"]: a for a in rel.get("assets") or [] if _safe_asset_name(a.get("name", ""))
                  and _wanted_asset(a["name"])}
        if not assets:
            raise KryptosError(f"release {label} has no GGUF assets")
    names = sorted(assets)

    if dry_run:
        groups = _part_groups(names)
        plain = [n for n in names if n.lower().endswith(".gguf") and not is_mmproj(n)]
        model_name = name or f"{tag_slug(repo)}:{tag_slug(tag)}"
        result.update({"status": "planned", "ok": True, "name": model_name,
                       "would_download": names, "split": bool(groups),
                       "would_reassemble": sorted(groups), "plain_gguf": plain,
                       "create": not no_create})
        return result

    model_dir.mkdir(parents=True, exist_ok=True)
    recorded = read_sums(model_dir)
    downloaded, skipped = [], []
    if not verify_only:
        for n in sorted(assets):
            dst = model_dir / n
            if n == "Modelfile" and (model_dir / "Modelfile.release").is_file() and n in recorded \
                    and sha256_file(model_dir / "Modelfile.release") == recorded[n]:
                skipped.append(n)  # published copy kept as Modelfile.release; local Modelfile is regenerated
                continue
            if dst.is_file() and n != "SHA256SUMS" and n in recorded and sha256_file(dst) == recorded[n]:
                skipped.append(n)
                continue
            if dst.is_file() and n != "SHA256SUMS" and n in recorded:
                warnings.append(f"{n} failed SHA256SUMS; re-downloading")
            url = assets[n].get("url") or assets[n].get("browser_download_url")
            download_to(url, dst, _gh_headers(binary=True) if assets[n].get("url") else
                        {"User-Agent": USER_AGENT})
            downloaded.append(n)
    if (model_dir / "SHA256SUMS").is_file():
        recorded = read_sums(model_dir)
        present = [n for n in recorded if (model_dir / n).is_file()]
        v = verify_sums(model_dir, present)
        rel_mf = model_dir / "Modelfile.release"
        if "Modelfile" in v["failed"] and rel_mf.is_file() \
                and sha256_file(rel_mf) == recorded.get("Modelfile"):
            v["failed"].remove("Modelfile")
            v["checked"].append("Modelfile")
        if v["failed"]:
            raise KryptosError(f"SHA256SUMS verification failed for: {', '.join(v['failed'])}",
                               hint="delete the failed file(s) and re-run to download them again")
        result["sha256_verified"] = not v["failed"] and bool(v["checked"])
    else:
        warnings.append("release has no SHA256SUMS; relying on kryptos-release.json checks")
        result["sha256_verified"] = False

    meta = {}
    mp = model_dir / RELEASE_META
    if mp.is_file():
        try:
            meta = json.loads(mp.read_text())
        except ValueError as e:
            raise KryptosError(f"{RELEASE_META} is not valid JSON: {e}")
    present = sorted(p.name for p in model_dir.iterdir() if p.is_file())
    groups = _part_groups(present)

    file_meta = {f.get("name"): f for f in meta.get("files") or [] if isinstance(f, dict)}
    reassembled = []
    for base, parts in sorted(groups.items()):
        fm = file_meta.get(base) or (meta if meta.get("filename") == base else {})
        chunks = fm.get("chunks") or []
        if chunks:
            want_names = [c["name"] for c in chunks]
            if want_names != parts:
                missing = sorted(set(want_names) - set(parts))
                raise KryptosError(f"chunk set for {base} is incomplete or unexpected; missing: "
                                   f"{', '.join(missing) or 'none'}; have: {', '.join(parts)}")
        idx = [int(PART_RE.match(p).group("idx")) for p in parts]
        if idx != list(range(len(parts))):
            raise KryptosError(f"chunk set for {base} has gaps: {parts}")
        out = model_dir / base
        exp = fm.get("sha256")
        if out.is_file() and exp and sha256_file(out) == exp:
            reassembled.append(base)
            continue
        reassemble_parts([model_dir / p for p in parts], out, exp,
                         [c["sha256"] for c in chunks] if chunks else None)
        reassembled.append(base)
    if reassembled:
        write_sums(model_dir, {b: sha256_file(model_dir / b) for b in reassembled})
    result["reassembled"] = reassembled

    present = sorted(p.name for p in model_dir.iterdir() if p.is_file())
    ggufs = [n for n in present if n.lower().endswith(".gguf")]
    models = [n for n in ggufs if not is_mmproj(n)]
    if meta.get("filename") in models:
        chosen = meta["filename"]
    elif quant:
        chosen = resolve_quant(models, quant)[0]
    elif len(models) == 1:
        chosen = models[0]
    elif not models:
        raise KryptosError(f"no .gguf model found in release {label}")
    else:
        raise ConfigError(f"release {label} holds more than one GGUF; pass --quant. Candidates: "
                          + ", ".join(models))
    if split_info(chosen):
        raise KryptosError("release contains llama.cpp split shards; install them as a local directory instead")
    mm = None
    if not no_mmproj:
        if meta.get("mmproj") and (model_dir / meta["mmproj"]).is_file():
            mm = meta["mmproj"]
        else:
            mm = find_mmproj(ggufs + [n for n in present if n.lower().endswith(".gguf")], [chosen])
            if mm and not (model_dir / mm).is_file():
                mm = None

    if meta.get("sha256") and meta.get("filename") == chosen and sha256_file(model_dir / chosen) != meta["sha256"]:
        raise KryptosError(f"{chosen} does not match the SHA256 recorded in {RELEASE_META}")

    if num_ctx == DEFAULT_NUM_CTX and not num_ctx_explicit and isinstance(meta.get("num_ctx"), int):
        num_ctx = max(meta["num_ctx"], 1)
    model_name = name or meta.get("ollama_name") or f"{tag_slug(repo)}:{tag_slug(meta.get('quant') or tag)}"
    result.update({"name": model_name, "files": [chosen] + groups.get(chosen, []),
                   "model_file": chosen, "num_ctx": int(num_ctx),
                   "downloaded": downloaded, "already_present": skipped,
                   "sha256sums": str(model_dir / "SHA256SUMS"),
                   "release_metadata": {k: meta.get(k) for k in ("base_model", "quant", "verification")
                                        if k in meta}})

    if verify_only:
        v = verify_sums(model_dir)
        result.update({"verify": v, "status": "verified" if v["ok"] else "verify-failed",
                       "ok": v["ok"], "mmproj": mm})
        return result
    if (model_dir / "Modelfile").is_file() and not (model_dir / "Modelfile.release").exists():
        (model_dir / "Modelfile").replace(model_dir / "Modelfile.release")
    return _finish_install(model_dir, model_name, chosen, mm, label, int(num_ctx), no_create, result,
                           mf_extra, meta.get("quant") or tag)


def install_url(src: dict, *, root: Path, name: str | None, num_ctx: int, no_create: bool,
                dry_run: bool, verify_only: bool, sha256: str | None, result: dict,
                mf_extra: dict) -> dict:
    host, fname = src["host"], src["filename"]
    if PART_RE.match(fname):
        raise ConfigError("a direct URL to a single .partNN chunk is not supported; "
                          "use gh:<owner>/<repo>@<tag> for split releases")
    host_dir = re.sub(r"[^a-z0-9._-]", "-", host)
    model_dir = root / "url" / host_dir
    dst = model_dir / fname
    stem = _strip_gguf(fname)
    model_name = name or (tag_slug(stem) + ":latest")
    if sha256:
        sha256 = sha256.strip().lower()
        if not re.fullmatch(r"[0-9a-f]{64}", sha256):
            raise ConfigError("--sha256 must be a 64-character hex SHA256")
    result.update({"source_kind": "url", "model_dir": str(model_dir), "name": model_name,
                   "files": [fname], "warnings": []})
    if dry_run:
        result.update({"status": "planned", "ok": True, "would_download": [src["url"]],
                       "sha256sums": str(model_dir / "SHA256SUMS"),
                       "modelfile": str(model_dir / "Modelfile"),
                       "modelfile_text": build_modelfile(
                           name=model_name, source_comment=src["url"], from_rel=fname, shards=None,
                           num_ctx=num_ctx, family_blob=fname, **mf_extra),
                       "create": not no_create})
        return result
    model_dir.mkdir(parents=True, exist_ok=True)
    recorded = read_sums(model_dir)
    if verify_only:
        v = verify_sums(model_dir, [fname])
        result.update({"verify": v, "status": "verified" if v["ok"] else "verify-failed", "ok": v["ok"]})
        return result
    if dst.is_file() and ((sha256 and sha256_file(dst) == sha256) or
                          (not sha256 and fname in recorded and sha256_file(dst) == recorded[fname])):
        result["network"] = "skipped (archived file already verified)"
    else:
        download_to(src["url"], dst)
    got = sha256_file(dst)
    if sha256 and got != sha256:
        dst.unlink()
        raise KryptosError(f"SHA256 mismatch for {fname}: got {got}, expected {sha256}; download deleted")
    if not sha256 and fname in recorded and recorded[fname] != got:
        raise KryptosError(f"{fname} does not match the archived SHA256SUMS entry")
    write_sums(model_dir, {fname: got})
    v = verify_sums(model_dir, [fname])
    if not v["ok"]:
        raise KryptosError(f"SHA256SUMS verification failed: {v}")
    result.update({"sha256": got, "sha256_verified": True, "sha256sums": str(model_dir / "SHA256SUMS")})
    return _finish_install(model_dir, model_name, fname, None, src["url"], int(num_ctx), no_create,
                           result, mf_extra, stem)
