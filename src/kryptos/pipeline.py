"""Resumable end-to-end pipeline with a run manifest."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from . import abliterate, doctor, export, planning, quantize, verify
from .config import run_dir
from .errors import ConfigError, VerifyError
from .hub import default_dest, pull

STAGES = planning.STAGES
MANIFEST = "run-manifest.json"


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def load_manifest(rd: Path) -> dict:
    p = rd / MANIFEST
    if p.exists():
        try:
            return json.loads(p.read_text())
        except (OSError, ValueError):
            pass
    return {"stages": {}}


def save_manifest(rd: Path, m: dict) -> None:
    rd.mkdir(parents=True, exist_ok=True)
    m["updated_at"] = _now()
    (rd / MANIFEST).write_text(json.dumps(m, indent=2, default=str) + "\n")


def run(cfg: dict, from_stage: str | None = None, to_stage: str | None = None,
        dry_run: bool = False, force: bool = False, create: bool = True,
        verbose: bool = False) -> dict:
    def _log(msg: str) -> None:
        if verbose:
            print(msg, file=sys.stderr, flush=True)
    for s in (from_stage, to_stage):
        if s and s not in STAGES:
            raise ConfigError(f"unknown stage '{s}' (stages: {', '.join(STAGES)})")
    i0 = STAGES.index(from_stage) if from_stage else 0
    i1 = STAGES.index(to_stage) if to_stage else len(STAGES) - 1
    if i0 > i1:
        raise ConfigError("--from-stage must come before --to-stage")
    selected = STAGES[i0:i1 + 1]
    rd = run_dir(cfg)
    manifest = load_manifest(rd)
    manifest.setdefault("name", cfg["name"])
    manifest.setdefault("model", cfg["model"].get("repo_id") or cfg["model"].get("local_dir"))
    manifest.setdefault("stages", {})
    results = []

    total = len(selected)
    for idx, stage in enumerate(selected, 1):
        prev = manifest["stages"].get(stage, {})
        if not dry_run and not force and prev.get("status") in ("done", "skipped") and stage not in ("doctor",):
            _log(f"[{idx}/{total}] {stage}: skipped (already done)")
            results.append({"stage": stage, "status": "skipped-already-done"})
            continue
        t0 = time.monotonic()
        _log(f"[{idx}/{total}] {stage}: starting{' (dry-run)' if dry_run else ''}...")
        if not dry_run:
            manifest["stages"][stage] = {"status": "running", "started_at": _now()}
            save_manifest(rd, manifest)
        try:
            if stage == "doctor":
                r = doctor.run(str(rd))
                status = "done"
            elif stage == "pull":
                repo = cfg["model"].get("repo_id")
                if cfg["model"].get("local_dir") or not repo:
                    r, status = {"reason": "local model dir configured"}, "skipped"
                else:
                    r = pull(repo, default_dest(repo), cfg["model"].get("revision"), dry_run=dry_run)
                    status = "done"
            elif stage == "abliterate":
                r = abliterate.run(cfg, dry_run=dry_run)
                status = "done"
            elif stage == "quantize":
                r = quantize.run(cfg, dry_run=dry_run)
                status = "done"
            elif stage == "export-ollama":
                r = export.run(cfg, create=create, dry_run=dry_run)
                status = "done"
            elif stage == "verify":
                if dry_run:
                    r, status = {"action": "run coherence, refusal-rate and tool-calling gates"}, "planned"
                else:
                    r = verify.run(cfg, progress=_log if verbose else None)
                    if not r["passed"]:
                        raise VerifyError(r.get("error") or verify.format_failure(r))
                    status = "done"
            else:  # pragma: no cover
                raise ConfigError(stage)
        except Exception as e:
            if not dry_run:
                manifest["stages"][stage] = {"status": "failed", "error": str(e), "finished_at": _now()}
                save_manifest(rd, manifest)
            setattr(e, "stage", stage)
            raise
        dt = time.monotonic() - t0
        _log(f"[{idx}/{total}] {stage}: {'planned' if dry_run else status} ({dt:.1f}s)")
        results.append({"stage": stage, "status": "planned" if dry_run else status, "result": r})
        if not dry_run:
            manifest["stages"][stage] = {"status": status, "finished_at": _now()}
            save_manifest(rd, manifest)

    return {"name": cfg["name"], "run_dir": str(rd), "dry_run": dry_run, "stages": results,
            "manifest": str(rd / MANIFEST), "ok": True}
