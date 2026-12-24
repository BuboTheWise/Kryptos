"""Kryptos command-line interface (human-friendly and agent-friendly)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .errors import EXIT_OK, EXIT_USAGE, EXIT_VERIFY, KryptosError


def _add_json(p: argparse.ArgumentParser) -> None:
    p.add_argument("--json", action="store_true", help="machine-readable JSON output")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="kryptos",
        description="Local LLM abliteration, quantization, verification and Ollama export.")
    ap.add_argument("--version", action="version", version=f"kryptos {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("doctor", help="check the environment, tools and BF16 model fit")
    _add_json(p)

    p = sub.add_parser("search", help="search Hugging Face Hub for candidate models")
    p.add_argument("query")
    p.add_argument("--limit", type=int, default=15)
    p.add_argument("--interactive", action="store_true", help="pick a result to print its pull command")
    _add_json(p)

    p = sub.add_parser("pull", help="resumable download of full model weights from Hugging Face")
    p.add_argument("repo_id", help="[hf.co/]<org>/<repo> or a huggingface.co URL")
    p.add_argument("--dest", help="destination directory (default ~/models/hf/<org>/<repo>)")
    p.add_argument("--revision")
    p.add_argument("--include-gguf", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    _add_json(p)

    p = sub.add_parser("install-gguf",
                       help="archive a GGUF (HF ref, GitHub release, HTTPS URL or local file) with SHA256SUMS, write a Modelfile, "
                            "and create the Ollama model (base install, no ML deps)")
    p.add_argument("source", help="[hf.co/]<org>/<repo>:<quant>, a huggingface.co URL, "
                                 "gh:<owner>/<repo>@<tag> or a GitHub release URL, a direct https://.../model.gguf URL, "
                                 "a local .gguf file, a local .tar/.tar.gz bundle made by 'kryptos bundle', or a directory of split .gguf shards")
    p.add_argument("--name", help="Ollama model name (default: repo name without -GGUF plus quant, lowercased)")
    p.add_argument("--archive-dir", help="archive root (default $PITHOS_MODEL_ARCHIVE or ~/models/archive); "
                                        "files go to <root>/<org>/<repo>/")
    p.add_argument("--num-ctx", type=int, default=65536, help="PARAMETER num_ctx (default 65536)")
    p.add_argument("--quant", help="quant tag when the source is a local directory or a ref without a tag")
    p.add_argument("--mmproj", help="vision projector GGUF (repo path or local path); default: auto-detect mmproj")
    p.add_argument("--no-mmproj", action="store_true", help="do not add a vision projector")
    p.add_argument("--adapter", help="LoRA adapter file for an ADAPTER line")
    p.add_argument("--system", help="SYSTEM prompt text")
    p.add_argument("--system-file", help="read the SYSTEM prompt from a file")
    p.add_argument("--template", help="TEMPLATE text")
    p.add_argument("--template-file", help="read the TEMPLATE from a file")
    p.add_argument("--kv-cache", help="record a KV cache type note in the Modelfile, e.g. q8_0")
    p.add_argument("--profile", choices=["headless", "gui"], help="write the Pithos profile comment lines")
    p.add_argument("--renderer", help="Modelfile RENDERER line")
    p.add_argument("--parser", help="Modelfile PARSER line")
    p.add_argument("--param", action="append", default=[], metavar="KEY=VALUE",
                   help="extra Modelfile PARAMETER (repeatable)")
    p.add_argument("--revision", help="Hub revision")
    p.add_argument("--gguf-split", help="path to llama-gguf-split (or $LLAMA_GGUF_SPLIT)")
    p.add_argument("--no-create", action="store_true", help="archive and write the Modelfile, do not run ollama create")
    p.add_argument("--dry-run", action="store_true", help="print the plan and write nothing")
    p.add_argument("--verify", action="store_true", help="only check the archived files against SHA256SUMS")
    p.add_argument("--sha256", help="expected SHA256 for a direct HTTPS .gguf URL")
    _add_json(p)

    p = sub.add_parser("publish-release",
                       help="stage a quantized GGUF (split under GitHub's 2 GiB asset limit) and publish it "
                            "as a public GitHub Release")
    p.add_argument("config")
    p.add_argument("--tag", required=True, help="release tag, e.g. qwen35-9b-v1")
    p.add_argument("--repo", default="BuboTheWise/Kryptos", help="target <owner>/<repo> (default BuboTheWise/Kryptos)")
    p.add_argument("--quant", help="quant to publish (default: ollama.quant)")
    p.add_argument("--chunk-mb", type=int, default=1900, help="split files larger than this many MiB (default 1900)")
    p.add_argument("--title", help="release title")
    p.add_argument("--notes", help="release notes")
    p.add_argument("--dry-run", action="store_true", help="stage the release files but do not upload")
    _add_json(p)

    p = sub.add_parser("bundle",
                       help="export a finished run as one portable .tar (default, fast) or .tar.gz bundle "
                            "(GGUF, Modelfile, manifest, verify report, SHA256SUMS; no ML deps)")
    p.add_argument("config")
    p.add_argument("--quant", help="quant to bundle (default: ollama.quant)")
    p.add_argument("--out", help="output archive path (default <run_dir>/<name>-<quant>.tar; a directory gets the default name)")
    p.add_argument("--compress", action="store_true",
                   help="gzip-compress (.tar.gz); quantized GGUFs barely compress, so plain .tar is much faster")
    _add_json(p)

    p = sub.add_parser("import-bundle",
                       help="safely extract and verify a .tar/.tar.gz bundle, restore the run layout, optionally ollama create")
    p.add_argument("bundle", help="bundle archive (.tar, .tar.gz or .tgz)")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--config", help="restore into this config's run dir (ready for 'kryptos publish-release')")
    g.add_argument("--dest", help="restore into this directory (default ~/models/archive/bundles/<bundle-stem>)")
    p.add_argument("--install", action="store_true", help="run 'ollama create' after import")
    p.add_argument("--tag", help="Ollama model tag (default: the bundle's tag)")
    p.add_argument("--num-ctx", type=int, help="PARAMETER num_ctx for the created model (default: the bundle's value or 65536)")
    p.add_argument("--no-create", action="store_true", help="import and verify only, do not run ollama create")
    p.add_argument("--dry-run", action="store_true", help="list and safety-check the bundle contents, write nothing")
    _add_json(p)

    for name, help_ in (("plan", "validate a config and show footprint, fit and stage plan"),
                        ("abliterate", "abliterate the base model"),
                        ("quantize", "convert to GGUF and quantize"),
                        ("verify", "run coherence, refusal and tool-calling gates"),
                        ("export-ollama", "write an Ollama Modelfile (optionally create the model)"),
                        ("run", "run the full resumable pipeline"),
                        ("tune", "closed-loop sweep of abliteration strength until all verify gates pass")):
        p = sub.add_parser(name, help=help_)
        p.add_argument("config")
        _add_json(p)
        if name in ("plan",):
            p.add_argument("--offline", action="store_true", help="do not query the Hub for model size")
        if name == "abliterate":
            p.add_argument("--backend", choices=["builtin", "heretic"])
            p.add_argument("--dry-run", action="store_true")
        if name == "quantize":
            p.add_argument("--quant", help="comma-separated quants, e.g. Q4_K_M,Q6_K")
            p.add_argument("--dry-run", action="store_true")
        if name == "verify":
            p.add_argument("--ollama-model")
            p.add_argument("--polygraph", action="store_true", help="include Polygraph handoff instructions")
        if name == "export-ollama":
            p.add_argument("--create", action="store_true", help="run 'ollama create'")
            p.add_argument("--quant", help="quant to export (default: ollama.quant)")
            p.add_argument("--dry-run", action="store_true")
        if name == "run":
            p.add_argument("--from-stage", choices=None)
            p.add_argument("--to-stage")
            p.add_argument("--dry-run", action="store_true")
            p.add_argument("--force", action="store_true", help="re-run stages already marked done")
            p.add_argument("--no-create", action="store_true", help="write the Modelfile but do not run ollama create")
        if name == "tune":
            p.add_argument("--strengths", help="comma-separated strengths to try, high to low "
                                              "(default 0.85,0.70,0.55,0.45,0.35)")
            p.add_argument("--max-trials", type=int, help="stop after this many trials")
            p.add_argument("--skip-pull", action="store_true", help="do not download the base model first")
            p.add_argument("--dry-run", action="store_true", help="print the trial plan and write nothing")
    return ap


def emit(data: dict, as_json: bool, text: str | None = None) -> None:
    if as_json:
        print(json.dumps(data, indent=2, default=str))
    else:
        print(text if text is not None else json.dumps(data, indent=2, default=str))


def _fmt_doctor(d: dict) -> str:
    lines = ["Kryptos doctor", f"  Python {d['system']['python']}  RAM {d['system'].get('ram_gb')} GB  "
             f"free disk {d['free_disk_gb']} GB"]
    for g in d["system"]["gpus"]:
        lines.append(f"  GPU: {g['name']} ({g['vram_gb']} GB, {g['backend']})")
    for k, v in d["checks"].items():
        mark = "ok " if v else "-- "
        lines.append(f"  [{mark}] {k}" + (f": {v}" if isinstance(v, str) else ""))
    lines.append(f"  BF16 fit: {d['bf16_fit']}")
    lines.append("  Reference: 24 GB VRAM -> up to ~9B-10B BF16; 16 GB unified -> up to ~4B BF16")
    for n in d["notes"]:
        lines.append(f"  note: {n}")
    return "\n".join(lines)


def _fmt_plan(p: dict) -> str:
    lines = [f"Plan for {p['name']} ({p['model']})", f"  run dir: {p['run_dir']}",
             f"  params: {p['params_b']}B ({p['params_source']})"]
    if "memory" in p:
        lines.append(f"  BF16 weights: {p['memory']['bf16_weights_gb']} GB; estimated needed: "
                     f"{p['memory']['estimated_required_gb']} GB")
        dk = p["disk"]
        lines.append(f"  disk peak: {dk['peak_total_gb']} GB (recommended free {dk['recommended_free_gb']} GB, "
                     f"free {dk['free_gb']} GB)")
    hw = p["hardware"]
    lines.append(f"  hardware: {hw['name']} {hw['memory_gb']} GB ({hw['device']}), fits: {hw.get('fits')}")
    for s in p["stages"]:
        lines.append(f"   - {s['stage']}: {s['action']}")
    for w in p["warnings"]:
        lines.append(f"  WARNING: {w}")
    return "\n".join(lines)


def _fmt_verify(r: dict) -> str:
    from . import verify
    lines = [f"verify {r['model']}: {'PASS' if r['passed'] else 'FAIL'}"]
    for g in r["gates"]:
        lines.append(f"  {'PASS' if g['passed'] else 'FAIL'} {g['name']} {g.get('score', g.get('refusal_rate', ''))}")
    if not r["passed"]:
        lines.append("")
        lines.append(verify.format_failure(r))
    if "polygraph" in r:
        lines.append("  " + r["polygraph"])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as e:
        return int(e.code) if e.code is not None else EXIT_USAGE
    as_json = getattr(args, "json", False)
    try:
        return dispatch(args, as_json)
    except KryptosError as e:
        payload = {"ok": False, "command": args.command, "error": e.message}
        if e.hint:
            payload["hint"] = e.hint
        if getattr(e, "stage", None):
            payload["failed_stage"] = e.stage
        if as_json:
            print(json.dumps(payload, indent=2))
        else:
            print(f"error: {e.message}", file=sys.stderr)
            if e.hint:
                print(f"hint: {e.hint}", file=sys.stderr)
        return e.exit_code
    except KeyboardInterrupt:
        return 130


def dispatch(args, as_json: bool) -> int:
    cmd = args.command
    if cmd == "doctor":
        from . import doctor
        d = doctor.run()
        d["command"] = "doctor"
        emit(d, as_json, _fmt_doctor(d))
        return EXIT_OK if d["ok"] else 3

    if cmd == "search":
        from . import hub
        res = hub.search(args.query, args.limit)
        if args.interactive and not as_json and res and sys.stdin.isatty():
            for i, r in enumerate(res, 1):
                print(_search_line(i, r))
            try:
                choice = input("Pick a number to get its pull command (Enter to skip): ").strip()
            except EOFError:
                choice = ""
            if choice.isdigit() and 1 <= int(choice) <= len(res):
                print(f"kryptos pull {res[int(choice) - 1]['repo_id']}")
            return EXIT_OK
        text = "\n".join(_search_line(i, r) for i, r in enumerate(res, 1)) or "no results"
        emit({"ok": True, "command": "search", "query": args.query, "results": res}, as_json, text)
        return EXIT_OK

    if cmd == "pull":
        from . import hub
        repo = hub.normalize_ref(args.repo_id)
        dest = Path(args.dest).expanduser() if args.dest else hub.default_dest(repo)
        r = hub.pull(repo, dest, args.revision, args.include_gguf, args.dry_run)
        r.update({"ok": True, "command": "pull"})
        text = (f"{r['status']}: {repo} -> {dest}\n"
                f"  download ~{r.get('download_gb', '?')} GB, free disk {r.get('free_disk_gb', '?')} GB")
        emit(r, as_json, text)
        return EXIT_OK

    if cmd == "install-gguf":
        from . import install_gguf as ig
        r = ig.install_gguf(
            args.source, name=args.name, archive_dir=args.archive_dir, num_ctx=args.num_ctx,
            quant=args.quant, mmproj=args.mmproj, no_mmproj=args.no_mmproj, adapter=args.adapter,
            system=args.system, system_file=args.system_file, template=args.template,
            template_file=args.template_file, kv_cache=args.kv_cache, profile=args.profile,
            renderer=args.renderer, parser=args.parser, params=args.param, revision=args.revision,
            gguf_split=args.gguf_split, no_create=args.no_create, dry_run=args.dry_run,
            verify_only=args.verify, sha256=args.sha256)
        lines = [f"install-gguf: {r['status']} ({r['name']})", f"  archive: {r['model_dir']}"]
        if r.get("files"):
            lines.append("  files: " + ", ".join(r["files"]) + (f" + {r['mmproj']}" if r.get("mmproj") else ""))
        if r.get("merge") and r["merge"] != "not-split":
            lines.append(f"  merge: {r['merge']}")
        if "verify" in r:
            v = r["verify"]
            lines.append(f"  sha256: {len(v['checked'])} ok, {len(v['failed'])} failed, "
                         f"{len(v['missing'])} missing, {len(v['unrecorded'])} unrecorded")
        if r.get("modelfile_text"):
            lines.append("  Modelfile:")
            lines += ["    " + ln for ln in r["modelfile_text"].rstrip("\n").splitlines()]
        if r.get("next"):
            lines.append(f"  next: {r['next']}")
        for w in r.get("warnings", []):
            lines.append(f"  WARNING: {w}")
        emit(r, as_json, "\n".join(lines))
        return EXIT_OK if r.get("ok") else 1

    if cmd == "bundle":
        from .config import load_config
        from . import bundle
        cfg = load_config(args.config)
        r = bundle.export_bundle(cfg, quant=args.quant.upper() if args.quant else None, out=args.out,
                                 compress=args.compress)
        lines = [f"bundle: {r['status']} {r['name']} ({r['quant']})",
                 f"  archive: {r['bundle']} ({r['size']} bytes, {'gzip' if r['compressed'] else 'uncompressed tar'})",
                 "  files: " + ", ".join(r["files"]),
                 f"  next: {r['next']}"]
        emit(r, as_json, "\n".join(lines))
        return EXIT_OK

    if cmd == "import-bundle":
        from . import bundle
        cfg = None
        if args.config:
            from .config import load_config
            cfg = load_config(args.config)
        r = bundle.import_bundle(args.bundle, dest=args.dest, cfg=cfg, install=args.install, tag=args.tag,
                                 num_ctx=args.num_ctx, no_create=args.no_create, dry_run=args.dry_run)
        emit(r, as_json, bundle.format_import(r))
        return EXIT_OK

    if cmd == "publish-release":
        from .config import load_config
        from . import release
        cfg = load_config(args.config)
        r = release.publish_release(cfg, args.tag, repo=args.repo, quant=args.quant,
                                    chunk_mb=args.chunk_mb, title=args.title, notes=args.notes,
                                    dry_run=args.dry_run)
        lines = [f"publish-release: {r['status']} {r['repo']}@{r['tag']} ({r['quant']})",
                 f"  staged in: {r['stage_dir']}",
                 "  assets: " + ", ".join(r["assets"])]
        if r.get("url"):
            lines.append(f"  url: {r['url']}")
        lines.append(f"  install: kryptos install-gguf gh:{r['repo']}@{r['tag']}")
        emit(r, as_json, "\n".join(lines))
        return EXIT_OK

    from .config import load_config
    cfg = load_config(args.config)

    if cmd == "plan":
        from .planning import plan
        p = plan(cfg, offline=args.offline)
        p["command"] = "plan"
        emit(p, as_json, _fmt_plan(p))
        return EXIT_OK

    if cmd == "abliterate":
        from . import abliterate
        r = abliterate.run(cfg, args.backend, args.dry_run)
        r.update({"ok": True, "command": "abliterate"})
        emit(r, as_json, f"abliterate [{r['backend']}]: {r['status']} -> {r['output_dir']}")
        return EXIT_OK

    if cmd == "quantize":
        from . import quantize
        qs = [q.strip().upper() for q in args.quant.split(",")] if args.quant else None
        r = quantize.run(cfg, qs, args.dry_run)
        r.update({"ok": True, "command": "quantize"})
        emit(r, as_json, f"quantize: {r['status']}\n  convert: {' '.join(r['convert_cmd'])}")
        return EXIT_OK

    if cmd == "export-ollama":
        from . import export
        r = export.run(cfg, create=args.create, dry_run=args.dry_run,
                       quant=args.quant.upper() if args.quant else None)
        r.update({"ok": True, "command": "export-ollama"})
        emit(r, as_json, f"export-ollama: {r['status']} ({r['tag']})\n{r['modelfile_text']}")
        return EXIT_OK

    if cmd == "verify":
        from . import verify
        r = verify.run(cfg, args.ollama_model, polygraph=args.polygraph, progress=(None if as_json else lambda m: print(m, file=sys.stderr, flush=True)))
        r["command"] = "verify"
        r["ok"] = r["passed"]
        emit(r, as_json, _fmt_verify(r))
        return EXIT_OK if r["passed"] else EXIT_VERIFY

    if cmd == "tune":
        from . import tune
        prog = None if (as_json or args.dry_run) else (lambda m: print(m, file=sys.stderr, flush=True))
        r = tune.run(cfg, strengths=args.strengths, max_trials=args.max_trials,
                     skip_pull=args.skip_pull, dry_run=args.dry_run, progress=prog)
        emit(r, as_json, tune.format_result(r))
        return EXIT_OK if r["ok"] else EXIT_VERIFY

    if cmd == "run":
        from .pipeline import run
        r = run(cfg, args.from_stage, args.to_stage, args.dry_run, args.force, create=not args.no_create)
        r["command"] = "run"
        text = "\n".join(f"  {s['stage']}: {s['status']}" for s in r["stages"])
        emit(r, as_json, f"run {r['name']}:\n{text}")
        return EXIT_OK

    return EXIT_USAGE


def _search_line(i: int, r: dict) -> str:
    size = f"{r['params_b']}B params, ~{r['bf16_gb']} GB BF16" if r.get("params_b") else "size n/a"
    return (f"{i:2d}. {r['repo_id']}  downloads={r.get('downloads')}  likes={r.get('likes')}  "
            f"{size}  {r.get('pipeline_tag') or ''}")


if __name__ == "__main__":
    sys.exit(main())
