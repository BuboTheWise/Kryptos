import pytest

from kryptos.config import load_config, validate, DEFAULTS, _merge
from kryptos.errors import ConfigError
from kryptos.planning import plan, disk_plan, memory_plan
from kryptos import ablate_math as M


def test_preset_loads():
    cfg = load_config("configs/qwen35-9b-24gb.yaml")
    assert cfg["model"]["repo_id"] == "Qwen/Qwen3.5-9B"
    assert cfg["ollama"]["num_ctx"] == 65536
    assert cfg["quantize"]["quants"] == ["Q4_K_M", "Q6_K"]
    assert cfg["abliteration"]["strength"] == 0.85
    assert cfg["ollama"]["tag"] == "kryptos-qwen35-9b:q4_k_m"
    assert cfg["verify"]["tool_calling"] is True


def test_small_preset_loads():
    cfg = load_config("configs/small-model-smoke.yaml")
    assert cfg["model"]["repo_id"] == "Qwen/Qwen2.5-1.5B-Instruct"


def _cfg(**over):
    cfg = _merge(DEFAULTS, {"model": {"repo_id": "org/model"}})
    cfg = _merge(cfg, over)
    validate(cfg)
    return cfg


@pytest.mark.parametrize("over,msg", [
    ({"ollama": {"num_ctx": 8192}}, "num_ctx"),
    ({"abliteration": {"strength": 2.0}}, "strength"),
    ({"abliteration": {"layer_start": 0.9, "layer_end": 0.5}}, "layer_start"),
    ({"quantize": {"quants": ["Q9_X"]}}, "unknown quant"),
    ({"abliteration": {"backend": "magic"}}, "backend"),
])
def test_invalid_configs(over, msg):
    with pytest.raises(ConfigError) as e:
        _cfg(**over)
    assert msg in e.value.message


def test_missing_model():
    with pytest.raises(ConfigError):
        cfg = _merge(DEFAULTS, {})
        validate(cfg)


def test_hf_prefix_accepted():
    cfg = _cfg(model={"repo_id": "hf.co/Qwen/Qwen3.5-9B"})
    assert cfg["model"]["repo_id"] == "Qwen/Qwen3.5-9B"


def test_disk_and_memory_plan():
    d = disk_plan(9.65, ["Q4_K_M", "Q6_K"])
    assert 19 < d["base_hf_gb"] < 20
    assert set(d["quantized_gguf_gb"]) == {"Q4_K_M", "Q6_K"}
    assert d["peak_total_gb"] > 3 * d["base_hf_gb"]
    m = memory_plan(9.65)
    assert 19 < m["bf16_weights_gb"] < 20
    assert 21 < m["estimated_required_gb"] < 24  # fits a 24 GB GPU


def test_plan_offline():
    cfg = load_config("configs/qwen35-9b-24gb.yaml")
    p = plan(cfg, offline=True)
    assert p["params_b"] == 9.65
    assert [s["stage"] for s in p["stages"]] == ["doctor", "pull", "abliterate", "quantize", "export-ollama", "verify"]
    assert "hardware" in p and "disk" in p


def test_layer_range():
    assert M.layer_range(32, 0.25, 0.85) == (8, 26)
    lo, hi = M.layer_range(4, 0.25, 0.85)
    assert 0 <= lo <= hi <= 3
