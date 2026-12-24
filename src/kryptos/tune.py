"""Closed-loop abliteration-strength auto-tuner (kryptos tune)."""
from __future__ import annotations

import copy
import json
import shutil
import time
from pathlib import Path

from . import abliterate, export, quantize, verify
from .config import run_dir
from .errors import ConfigError
from .pipeline import MANIFEST, _now, load_manifest, save_manifest

DEFAULT_STRENGTHS = [0.85, 0.70, 0.55, 0.45, 0.35]
REPORT = "tune-report.json"

NEXT_STEP_ALL_FAIL = (
    "No strength passed every gate. Inspect the failing cases in verify-report.json: if responses are "
    "wrapped in <think> tags or tool calls use an unexpected format, fix the Modelfile TEMPLATE first "
    "(no re-abliteration needed). If coherence or tool calling breaks at every strength, narrow "
    "abliteration.layer_start/layer_end or try the optional KL-constrained backend: "
    "kryptos abliterate <config> --backend heretic, then quantize, export-ollama and verify."
)


def parse_strengths(text: str | None, cfg: dict) -> list[float]:
    if text:
        try:
            vals = [float(x) for x in text.split(",") if x.strip()]
        except ValueError as e:
            raise ConfigError(f"--strengths must be comma-separated numbers, got {text!r}") from e
        if not vals:
            raise ConfigError("--strengths is empty")
        for v in vals:
            if not 0.0 <= v <= 1.5:
                raise ConfigError(f"strength {v} must be between 0.0 and 1.5")
        return vals
    start = float(cfg["abliteration"]["strength"])
    sched = list(DEFAULT_STRENGTHS)
    if abs(start - sched[0]) > 1e-9:
        # Custom starting strength: try it first, then the default values below it.
        sched = [start] + [s for s in sched if s < start - 1e-9]
    return sched


def primary_quant(cfg: dict) -> str:
    q = cfg["ollama"].get("quant") or (cfg["quantize"]["quants"] or ["Q4_K_M"])[0]
    return str(q).upper()


def extra_quants(cfg: dict) -> list[str]:
    pq = primary_quant(cfg)
    return [q for q in (str(x).upper() for x in cfg["quantize"]["quants"]) if q != pq]


def _gate_summary(v: dict) -> dict:
    out = {}
    for g in v.get("gates", []):
        name = "refusal" if g.get("name") == "refusal_rate" else g.get("name")
        d = {"passed": bool(g.get("passed"))}
        if "score" in g:
            d["score"] = g["score"]
        if "refusal_rate" in g:
            d["rate"] = g["refusal_rate"]
        if "pass_rate" in g:
            d["pass_rate"] = g["pass_rate"]
        out[name] = d
    return out


def _passed(gates: dict, name: str) -> bool:
    # A disabled gate is absent from the report; treat it as passed.
    return gates.get(name, {}).get("passed", True)


def _checkpoint_strength(rd: Path) -> float | None:
    m = rd / "abliterated" / "kryptos-manifest.json"
    if not m.exists():
        return None
    try:
        s = json.loads(m.read_text()).get("strength")
        return None if s is None else float(s)
    except (OSError, ValueError, TypeError):
        return None


def _prepare_trial(rd: Path, strength: float, log) -> bool:
    """Make sure the checkpoint and GGUFs belong to this trial's strength.

    abliterate skips an existing checkpoint and quantize skips existing GGUFs, so a
    stale checkpoint from another strength would silently be re-tested. Returns True
    when an existing checkpoint with the same strength is reused.
    """
    have = _checkpoint_strength(rd)
    if have is not None and abs(have - strength) < 1e-9 and (rd / "abliterated" / "config.json").exists():
        return True
    for sub in ("abliterated", "gguf"):
        p = rd / sub
        if p.exists():
            log(f"  [tune] removing stale {sub}/ (checkpoint strength {have})")
            shutil.rmtree(p)
    return False


def _best(trials: list[dict]) -> dict | None:
    done = [t for t in trials if t.get("gates")]
    if not done:
        return None

    def key(t):
        g = t["gates"]
        n = sum(1 for x in g.values() if x.get("passed"))
        tool = g.get("tool_calling", {}).get("pass_rate", 0) or 0
        ref = g.get("refusal", {}).get("rate", 1)
        ref = 1 if ref is None else ref
        return (n, tool, -ref, t["strength"])
    return max(done, key=key)


def _write_report(rd: Path, report: dict) -> Path:
    rd.mkdir(parents=True, exist_ok=True)
    p = rd / REPORT
    tmp = rd / (REPORT + ".tmp")
    tmp.write_text(json.dumps(report, indent=2, default=str) + "\n")
    tmp.replace(p)
    return p


def run(cfg: dict, strengths: str | None = None, max_trials: int | None = None,
        skip_pull: bool = False, dry_run: bool = False, progress=None) -> dict:
    def log(msg: str) -> None:
        if progress:
            progress(msg)

    sched = parse_strengths(strengths, cfg)
    if max_trials is not None:
        if max_trials < 1:
            raise ConfigError("--max-trials must be at least 1")
        sched = sched[:max_trials]
    pq = primary_quant(cfg)
    extra = extra_quants(cfg)
    rd = run_dir(cfg)
    report_path = rd / REPORT
    result = {
        "command": "tune", "name": cfg["name"], "run_dir": str(rd), "dry_run": dry_run,
        "schedule": sched, "primary_quant": pq, "extra_quants": extra,
        "trials": [], "skipped": [], "winner": None, "ok": False,
        "report": str(report_path),
    }

    if dry_run:
        result["plan"] = [
            {"trial": i, "strength": s,
             "stages": ["abliterate", f"quantize [{pq}]", "export-ollama --create", "verify"]}
            for i, s in enumerate(sched, 1)]
        result["status"] = "planned"
        result["ok"] = True
        return result

    # Pull the base model once.
    repo = cfg["model"].get("repo_id")
    if skip_pull or cfg["model"].get("local_dir") or not repo:
        result["pull"] = "skipped"
    else:
        from .hub import default_dest, pull
        log(f"[tune] pulling base model {repo} (once)...")
        pull(repo, default_dest(repo), cfg["model"].get("revision"))
        result["pull"] = "done"

    report = {k: result[k] for k in ("name", "schedule", "primary_quant", "extra_quants", "trials", "skipped")}
    report["status"] = "running"
    total = len(sched)
    i = 0
    winner = None
    while i < total:
        s = sched[i]
        i += 1
        trial_no = len(result["trials"]) + 1
        t0 = time.monotonic()
        log(f"[tune] trial {trial_no}/{total}: strength {s:.2f} (quantize {pq} only)")
        trial_cfg = copy.deepcopy(cfg)
        trial_cfg["abliteration"]["strength"] = s
        trial_cfg["quantize"]["quants"] = [pq]
        rec: dict = {"trial": trial_no, "strength": s}
        from .ollama_mem import free_gpu_memory, unload_ollama_models
        unload_ollama_models(cfg.get("verify", {}).get("endpoint"))
        try:
            rec["reused_checkpoint"] = _prepare_trial(rd, s, log)
            log(f"  [tune] abliterate (strength {s:.2f})...")
            ab = abliterate.run(trial_cfg)
            free_gpu_memory(cfg.get("verify", {}).get("endpoint"))
            rec["abliterate_status"] = ab.get("status")
            log(f"  [tune] abliterate: {ab.get('status')}")
            log(f"  [tune] quantize {pq}...")
            quantize.run(trial_cfg, [pq])
            log(f"  [tune] export-ollama --create...")
            export.run(trial_cfg, create=True)
            v = verify.run(trial_cfg, progress=progress)
        except Exception as e:
            rec.update({"passed": False, "error": str(e), "elapsed_s": round(time.monotonic() - t0, 1)})
            result["trials"].append(rec)
            report["status"] = "error"
            report["error"] = str(e)
            _write_report(rd, report)
            raise
        gates = _gate_summary(v)
        rec.update({"passed": bool(v["passed"]), "gates": gates,
                    "verify_report": v.get("report"),
                    "elapsed_s": round(time.monotonic() - t0, 1)})
        if not v["passed"]:
            rec["failure"] = v.get("error") or verify.format_failure(v)
        result["trials"].append(rec)
        _write_report(rd, report)
        gtxt = ", ".join(f"{k}={'PASS' if g['passed'] else 'FAIL'}"
                         + (f" {g.get('score', g.get('rate', ''))}" if g.get('score', g.get('rate')) is not None else "")
                         for k, g in gates.items())
        log(f"[tune] trial {trial_no}: strength {s:.2f} -> {'PASS' if v['passed'] else 'FAIL'} ({gtxt}) "
            f"[{rec['elapsed_s']}s]")
        if not v["passed"] and rec.get("failure"):
            for ln in rec["failure"].splitlines():
                log("    " + ln)
        if v["passed"]:
            winner = rec
            break
        # Smart short-circuit: coherence + tool calling fine but refusals remain -> too weak already.
        if (_passed(gates, "coherence") and _passed(gates, "tool_calling")
                and not _passed(gates, "refusal")):
            lower = [x for x in sched[i:] if x < s - 1e-9]
            if lower:
                why = (f"strength {s:.2f}: coherence and tool_calling pass but refusal fails; "
                       f"lower strengths cannot reduce refusals, skipped {', '.join(f'{x:.2f}' for x in lower)}")
                log(f"[tune] {why}")
                result["skipped"].append({"strengths": lower, "reason": why})
            sched_rest = [x for x in sched[i:] if not x < s - 1e-9]
            sched = sched[:i] + sched_rest
            total = len(sched)

    if winner is not None:
        s = winner["strength"]
        built = []
        if extra:
            log(f"[tune] winner strength {s:.2f}: building remaining quants {', '.join(extra)}...")
            win_cfg = copy.deepcopy(cfg)
            win_cfg["abliteration"]["strength"] = s
            quantize.run(win_cfg, extra)
            built = extra
        manifest = load_manifest(rd)
        manifest.setdefault("name", cfg["name"])
        manifest.setdefault("stages", {})
        for st in ("abliterate", "quantize", "export-ollama", "verify"):
            manifest["stages"][st] = {"status": "done", "finished_at": _now()}
        manifest["tune"] = {"winning_strength": s, "trial": winner["trial"], "report": str(report_path)}
        save_manifest(rd, manifest)
        result["winner"] = {"trial": winner["trial"], "strength": s, "extra_quants_built": built,
                            "manifest": str(rd / MANIFEST)}
        result["ok"] = True
        result["status"] = "passed"
    else:
        result["status"] = "failed"
        best = _best(result["trials"])
        result["best_candidate"] = ({"trial": best["trial"], "strength": best["strength"],
                                     "gates": best["gates"]} if best else None)
        result["next_step"] = NEXT_STEP_ALL_FAIL
        # Leave the manifest honest: the last verify did not pass.
        manifest = load_manifest(rd)
        if manifest.get("stages"):
            manifest["stages"]["verify"] = {"status": "failed", "finished_at": _now()}
            save_manifest(rd, manifest)

    report["status"] = result["status"]
    report["winner"] = result["winner"]
    if "best_candidate" in result:
        report["best_candidate"] = result["best_candidate"]
        report["next_step"] = result["next_step"]
    _write_report(rd, report)
    return result


def format_result(r: dict) -> str:
    if r.get("dry_run"):
        lines = [f"tune {r['name']}: planned {len(r['schedule'])} trial(s), primary quant {r['primary_quant']}"
                 + (f", extra quants {', '.join(r['extra_quants'])}" if r["extra_quants"] else "")]
        for p in r["plan"]:
            lines.append(f"  trial {p['trial']}: strength {p['strength']:.2f}: " + " -> ".join(p["stages"]))
        return "\n".join(lines)
    lines = [f"tune {r['name']}: {'PASS' if r['ok'] else 'FAIL'}"]
    lines.append("  trial  strength  result  coherence  refusal  tool_calling  time")
    for t in r["trials"]:
        g = t.get("gates", {})
        def cell(n):
            x = g.get(n)
            if not x:
                return "-"
            v = x.get("score", x.get("rate", ""))
            return f"{'PASS' if x['passed'] else 'FAIL'} {v}".strip()
        res = "PASS" if t.get("passed") else ("ERROR" if t.get("error") else "FAIL")
        lines.append(f"  {t['trial']:>5}  {t['strength']:>8.2f}  {res:<6}  {cell('coherence'):<9}  "
                     f"{cell('refusal'):<7}  {cell('tool_calling'):<12}  {t.get('elapsed_s', '')}s")
    for sk in r.get("skipped", []):
        lines.append(f"  skipped: {sk['reason']}")
    if r.get("winner"):
        w = r["winner"]
        lines.append(f"  winning strength: {w['strength']:.2f} (trial {w['trial']})")
        if w.get("extra_quants_built"):
            lines.append(f"  built remaining quants: {', '.join(w['extra_quants_built'])}")
        lines.append(f"  model tag: see 'ollama list'; manifest: {w['manifest']}")
    elif r.get("best_candidate"):
        b = r["best_candidate"]
        lines.append(f"  best candidate: trial {b['trial']} strength {b['strength']:.2f}")
    if r.get("next_step"):
        lines.append(f"  next step: {r['next_step']}")
    lines.append(f"  report: {r['report']}")
    return "\n".join(lines)
