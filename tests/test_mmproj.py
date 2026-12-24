"""Tests for multimodal vision projector (mmproj) GGUF export and Modelfile wiring."""
import json
from pathlib import Path

from kryptos import export, quantize
from kryptos.config import load_config, run_dir


def _cfg(tmp_path: Path):
    p = tmp_path / "job.yaml"
    p.write_text(
        "name: vision-test\n"
        f"output_dir: {tmp_path / 'runs'}\n"
        "model:\n"
        "  repo_id: Qwen/Qwen3.5-9B\n"
        "quantize:\n"
        "  quants: [Q4_K_M]\n"
        "ollama:\n"
        "  tag: kryptos-vision-test:q4_k_m\n"
        "  quant: Q4_K_M\n"
        "  num_ctx: 65536\n"
    )
    return load_config(str(p))


def test_mmproj_planned_when_vision_config_present(tmp_path):
    cfg = _cfg(tmp_path)
    src = run_dir(cfg) / "abliterated"
    src.mkdir(parents=True)
    (src / "config.json").write_text(json.dumps({"vision_config": {"depth": 24}}))

    plan = quantize.plan_commands(cfg)
    assert plan["mmproj_gguf"].endswith("vision-test-mmproj-f16.gguf")
    assert "--mmproj" in plan["mmproj_cmd"]


def test_mmproj_skipped_for_text_only_model(tmp_path):
    cfg = _cfg(tmp_path)
    src = run_dir(cfg) / "abliterated"
    src.mkdir(parents=True)
    (src / "config.json").write_text(json.dumps({"architectures": ["LlamaForCausalLM"]}))

    plan = quantize.plan_commands(cfg)
    assert plan["mmproj_gguf"] is None
    assert plan["mmproj_cmd"] is None


def test_export_includes_relative_mmproj_from_line(tmp_path):
    cfg = _cfg(tmp_path)
    gd = quantize.gguf_dir(cfg)
    gd.mkdir(parents=True)
    (gd / "vision-test-Q4_K_M.gguf").write_bytes(b"GGUF-main")
    (gd / "vision-test-mmproj-f16.gguf").write_bytes(b"GGUF-mmproj")

    res = export.run(cfg, create=False)
    mf = (run_dir(cfg) / "Modelfile").read_text()
    assert "FROM ./gguf/vision-test-Q4_K_M.gguf" in mf
    assert "FROM ./gguf/vision-test-mmproj-f16.gguf" in mf
    assert res["mmproj"].endswith("vision-test-mmproj-f16.gguf")
