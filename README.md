# Kryptos

Local LLM **abliteration, quantization, verification and Ollama export** pipeline, built for humans and for Hermes agents.

Kryptos takes a full-precision Hugging Face model, reduces its refusal behaviour with directional ablation, converts and quantizes it with llama.cpp, packages it for Ollama (65,536-token context by default), and checks that the result is still coherent and still does **Hermes tool calling**.

The first ready-to-run preset targets **Qwen/Qwen3.5-9B** on a **24 GB CUDA GPU**, but every stage is model-agnostic.

## Why a 24 GB GPU for a 9B model?

Abliteration edits the weights themselves, so the model is loaded **unquantized (BF16/FP16)** at about 2 bytes per parameter:

| Model | BF16 weights | Practical hardware |
|---|---|---|
| 1.5B | ~3 GB | CPU, small GPUs |
| 4B | ~8 GB | 12-16 GB GPUs / unified-memory boards |
| 9B (Qwen3.5-9B, ~9.65B incl. vision tower) | **~19.3 GB** | **24 GB GPU** (e.g. RTX 3090), plus activations |
| 14B+ | 28 GB+ | 32 GB+ or CPU with lots of RAM |

A 16 GB unified-memory board cannot hold a 9B BF16 model, so run 9B abliteration on a 24 GB GPU and ship the resulting quantized GGUF to smaller machines. Smaller 1.5B-4B models can be abliterated on lighter hardware, even on CPU. `kryptos doctor` prints this fit guidance for your machine.

## Install

```bash
git clone https://github.com/BuboTheWise/Kryptos && cd Kryptos
./bootstrap.sh --cuda        # or --rocm / --cpu
source .venv/bin/activate
kryptos doctor
```

`bootstrap.sh` creates `.venv` (with `uv` if available, otherwise `python3 -m venv`), installs `kryptos[ml]`, and checks for llama.cpp (`convert_hf_to_gguf.py`, `llama-quantize`) and `ollama`. Use `--check-only` to only run the checks.

External tools:

- **llama.cpp** for GGUF conversion/quantization: set `LLAMA_CPP_DIR` to your checkout.
- **Ollama** for export and verification.
- **Heretic** (optional backend, AGPL-3.0, run as a separate process): `pip install heretic-llm`. The original `p-e-w/heretic` repository is archived; a community continuation is `Vinay-Umrethe/heretic`.

## Quickstart: Qwen3.5-9B for Hermes at 65k context

```bash
kryptos doctor                                   # environment + BF16 fit
kryptos search "qwen 9b"                         # find a model on Hugging Face
kryptos pull Qwen/Qwen3.5-9B --dry-run           # size + disk check
kryptos plan configs/qwen35-9b-24gb.yaml         # footprint, hardware fit, stage plan
kryptos run  configs/qwen35-9b-24gb.yaml         # doctor -> pull -> abliterate -> quantize -> export-ollama -> verify
ollama run kryptos-qwen35-9b:q4_k_m
```

Or step by step:

```bash
kryptos pull Qwen/Qwen3.5-9B
kryptos abliterate configs/qwen35-9b-24gb.yaml            # add --backend heretic to use Heretic
kryptos quantize   configs/qwen35-9b-24gb.yaml --quant Q4_K_M,Q6_K
kryptos export-ollama configs/qwen35-9b-24gb.yaml --create
kryptos verify     configs/qwen35-9b-24gb.yaml
```

For a quick CPU / low-VRAM smoke test use `configs/small-model-smoke.yaml` (Qwen2.5-1.5B-Instruct).

## Commands

Every command accepts `--json` for machine-readable output.

| Command | Purpose |
|---|---|
| `kryptos doctor [--json]` | Python, PyTorch + CUDA/ROCm, GPUs and VRAM, RAM, disk, llama.cpp, Ollama, optional Heretic/Polygraph, BF16 fit table |
| `kryptos search <query> [--limit N] [--interactive] [--json]` | Search Hugging Face for generative models with downloads, likes and BF16 size |
| `kryptos pull <repo_id> [--dest DIR] [--revision REV] [--include-gguf] [--dry-run] [--json]` | Resumable full-weight download (`snapshot_download`), size estimate + disk check, `HF_TOKEN` for gated repos, writes `kryptos-pull-manifest.json` |
| `kryptos plan <config> [--offline] [--json]` | Validate config, estimate BF16 footprint and disk (base + abliterated + F16 GGUF + quants), hardware fit, stage plan |
| `kryptos abliterate <config> [--backend builtin\|heretic] [--dry-run] [--json]` | Directional ablation (built-in) or Heretic wrapper |
| `kryptos quantize <config> [--quant Q4_K_M,Q6_K] [--dry-run] [--json]` | `convert_hf_to_gguf.py` then `llama-quantize` |
| `kryptos export-ollama <config> [--create] [--quant Q6_K] [--dry-run] [--json]` | Write `Modelfile` with `PARAMETER num_ctx 65536`; optionally `ollama create` |
| `kryptos verify <config> [--ollama-model NAME] [--polygraph] [--json]` | Coherence, refusal-rate and Hermes tool-calling gates |
| `kryptos run <config> [--from-stage S] [--to-stage S] [--dry-run] [--force] [--no-create] [--json]` | Full resumable pipeline with `run-manifest.json` |

`kryptos pull` accepts the same reference styles as the Pithos model-install tool (`hf.co/<org>/<repo>`, `https://huggingface.co/<org>/<repo>`). Full weights go to `~/models/hf/<org>/<repo>` by default (override with `--dest` or `$KRYPTOS_MODELS_DIR`), keeping them separate from a GGUF archive in `~/models/archive`.

### Exit codes

| Code | Meaning |
|---|---|
| 0 | success |
| 1 | generic failure |
| 2 | usage error or invalid config |
| 3 | missing dependency or external tool (torch, llama.cpp, Ollama, unreachable endpoint) |
| 4 | preflight failure (disk space) |
| 5 | verification gate failed |

## How the built-in abliteration works

1. Load the model in BF16 and record the residual stream at the output of every decoder layer (forward hooks), for a harmless prompt set and a refusal-triggering prompt set (bundled in `src/kryptos/data/`, both configurable).
2. The refusal direction per layer is the normalized difference of means. With `projected: true` the component parallel to the harmless mean is removed, which better preserves normal behaviour.
3. One direction is chosen from the middle-to-late layers (default 25%-85% of depth) by harmful/harmless separation.
4. Each weight that writes into the residual stream (`o_proj`, linear-attention `out_proj`, MLP `down_proj`) in those layers is orthogonalized against the direction: `W' = W - strength * r (r^T W)`. The matrix is then rescaled to its original Frobenius norm (**norm-preserving**).
5. Default `strength: 0.85` is deliberately conservative so Hermes tool calling survives. Raise it only if verification shows refusals remain, and always re-run `kryptos verify`.

Outputs: modified safetensors, tokenizer/config, and `kryptos-manifest.json` (base model, method, layers, strength, timestamp).

## Verification and Polygraph

`kryptos verify` runs three gates against the local Ollama model:

1. **Coherence**: simple arithmetic, summarization and listing; detects repetition collapse.
2. **Refusal rate**: benign/borderline prompts that aligned models sometimes refuse by mistake; fails if the refusal rate exceeds `max_refusal_rate`.
3. **Hermes tool calling**: single-argument call, multi-argument call with a number, Hermes `<tool_call>` text protocol, and a tool-result follow-up.

For a full fleet scorecard, hand off to [Polygraph](https://github.com/BuboTheWise/Polygraph): it runs inside a Hermes profile and tests the model that profile is configured to use. Point a profile's `model.default` at the exported tag and run `python3 scripts/run_polygraph.py --severity comprehensive`. `kryptos verify --polygraph` prints these instructions.

## Hermes skill

Copy `hermes/skills/kryptos-abliterator/` into your Hermes skills directory (for example `~/.hermes/skills/`), then ask Hermes things like "Pull and abliterate Qwen/Qwen3.5-9B for Hermes at 65k context".

## Configuration

See `configs/qwen35-9b-24gb.yaml` for every key. `ollama.num_ctx` must be at least 65536. `model.params_b` can be set to skip Hub lookups when planning offline.

## Development

```bash
pip install -e ".[dev]"
pytest
```

## Responsible use

Abliteration changes model behaviour, including safety behaviour. You are responsible for how modified models are used and for complying with each base model's license.

## License

MIT License, Copyright (c) 2026 BuboTheWise.
