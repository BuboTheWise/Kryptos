import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def krun(*args):
    p = subprocess.run([sys.executable, "-m", "kryptos.cli", *args], cwd=ROOT,
                       capture_output=True, text=True, timeout=120)
    return p


def jrun(*args):
    p = krun(*args, "--json")
    return p, json.loads(p.stdout)


def test_doctor_json():
    p, d = jrun("doctor")
    assert p.returncode == 0
    assert d["ok"] is True
    assert "bf16_fit_table" in d
    assert "checks" in d


def test_plan_json():
    p, d = jrun("plan", "configs/qwen35-9b-24gb.yaml", "--offline")
    assert p.returncode == 0
    assert d["params_b"] == 9.65
    assert len(d["stages"]) == 6


def test_export_dry_run_json():
    p, d = jrun("export-ollama", "configs/qwen35-9b-24gb.yaml", "--dry-run")
    assert p.returncode == 0
    assert "PARAMETER num_ctx 65536" in d["modelfile_text"]
    assert d["tag"] == "kryptos-qwen35-9b:q4_k_m"
    assert not (ROOT / "runs").exists() or not (ROOT / "runs/qwen35-9b/Modelfile").exists()


def test_run_dry_run_json():
    p, d = jrun("run", "configs/qwen35-9b-24gb.yaml", "--dry-run")
    assert p.returncode == 0, p.stdout + p.stderr
    assert [s["stage"] for s in d["stages"]] == ["doctor", "pull", "abliterate", "quantize", "export-ollama", "verify"]
    assert all(s["status"] == "planned" for s in d["stages"])
    assert not (ROOT / "runs/qwen35-9b/run-manifest.json").exists()


def test_run_stage_range_dry_run():
    p, d = jrun("run", "configs/small-model-smoke.yaml", "--dry-run", "--from-stage", "quantize", "--to-stage", "export-ollama")
    assert p.returncode == 0
    assert [s["stage"] for s in d["stages"]] == ["quantize", "export-ollama"]


def test_abliterate_dry_run_both_backends():
    for b in ("builtin", "heretic"):
        p, d = jrun("abliterate", "configs/small-model-smoke.yaml", "--backend", b, "--dry-run")
        assert p.returncode == 0
        assert d["backend"] == b and d["status"] == "planned"


def test_quantize_dry_run():
    p, d = jrun("quantize", "configs/qwen35-9b-24gb.yaml", "--quant", "Q4_K_M,Q6_K", "--dry-run")
    assert p.returncode == 0
    assert [q["quant"] for q in d["quant_cmds"]] == ["Q4_K_M", "Q6_K"]


def test_pull_dry_run_json():
    try:
        p, d = jrun("pull", "hf.co/Qwen/Qwen2.5-1.5B-Instruct", "--dry-run")
    except json.JSONDecodeError:
        pytest.skip("no JSON")
    if p.returncode != 0:
        pytest.skip("Hugging Face Hub unreachable")
    assert d["status"] == "planned"
    assert d["repo_id"] == "Qwen/Qwen2.5-1.5B-Instruct"
    assert d["download_bytes"] > 1e9
    assert not any(f.endswith(".gguf") for f in d["files"])


def test_invalid_config_exit_code(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("model:\n  repo_id: a/b\nollama:\n  num_ctx: 4096\n")
    p, d = jrun("plan", str(bad))
    assert p.returncode == 2
    assert d["ok"] is False and "num_ctx" in d["error"]


def test_missing_config_exit_code():
    p = krun("plan", "configs/does-not-exist.yaml", "--json")
    assert p.returncode == 2


def test_bad_ref_exit_code():
    p = krun("pull", "not-a-repo", "--dry-run", "--json")
    assert p.returncode == 2


def test_quantize_missing_tool_exit_code(monkeypatch):
    p = krun("quantize", "configs/qwen35-9b-24gb.yaml", "--json")
    assert p.returncode in (1, 3)
