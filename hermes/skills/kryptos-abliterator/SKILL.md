---
name: kryptos-abliterator
description: Find, download, install GGUFs into Ollama, abliterate, quantize, export and verify local LLMs with the Kryptos CLI, preserving Hermes tool calling at 65,536 context.
version: 0.1.0
metadata:
  hermes:
    tags: [abliteration, models, ollama, quantization, huggingface]
---

# Kryptos Abliterator

Use this skill when asked to search for a Hugging Face model, pull it, abliterate it, quantize it, export it to Ollama, or verify that an abliterated model still works and still does tool calling.

Repository: https://github.com/BuboTheWise/Kryptos

## Setup check

```bash
cd <kryptos-checkout>
source .venv/bin/activate 2>/dev/null || ./bootstrap.sh --cuda
kryptos doctor --json
```

Always pass `--json` and read the JSON. Check exit codes: 0 ok, 2 bad config, 3 missing dependency/tool, 4 disk preflight, 5 verification failed.

## Workflow

1. **Find a model** (optional):
   ```bash
   kryptos search "qwen 9b" --limit 10 --json
   ```
   Prefer ungated repos with safetensors weights. Note `params_b` and `bf16_gb`.

2. **Preflight (always)**:
   ```bash
   kryptos doctor --json
   kryptos plan configs/qwen35-9b-24gb.yaml --json
   ```
   - If `hardware.fits` is false, or available VRAM is less than `memory.estimated_required_gb`, stop and report it. Do not start abliteration.
   - BF16 needs about 2 bytes per parameter: a 9B model (~19.3 GB BF16) needs a 24 GB GPU. 16 GB unified-memory boards fit roughly up to 4B. 1.5B-4B models can run on CPU.
   - If `disk.ok` is false, free space or choose another output disk.

3. **Download**:
   ```bash
   kryptos pull Qwen/Qwen3.5-9B --dry-run --json
   kryptos pull Qwen/Qwen3.5-9B --json
   ```
   Downloads are resumable; re-run the same command if interrupted.

4. **Run the pipeline** (or individual stages):
   ```bash
   kryptos run configs/qwen35-9b-24gb.yaml --json
   # resume after a failure:
   kryptos run configs/qwen35-9b-24gb.yaml --from-stage quantize --json
   ```
   Stages: `doctor`, `pull`, `abliterate`, `quantize`, `export-ollama`, `verify`. Status is recorded in `runs/<name>/run-manifest.json`.

   Individual stages:
   ```bash
   kryptos abliterate configs/qwen35-9b-24gb.yaml --json                  # built-in engine
   kryptos abliterate configs/qwen35-9b-24gb.yaml --backend heretic --json # optional external Heretic
   kryptos quantize configs/qwen35-9b-24gb.yaml --quant Q4_K_M,Q6_K --json
   kryptos export-ollama configs/qwen35-9b-24gb.yaml --create --json
   ```

5. **Tool-calling verification gate (required before handing the model to Hermes)**:
   ```bash
   kryptos verify configs/qwen35-9b-24gb.yaml --json
   ```
   The gate checks coherence, refusal rate on benign/borderline prompts, and Hermes tool calling (single-argument, multi-argument, `<tool_call>` text protocol, tool-result follow-up). Exit code 5 means a gate failed.
   If tool calling fails: lower `abliteration.strength` (for example 0.85 -> 0.7), narrow the layer range, keep `norm_preserving: true`, re-run from `abliterate`, and verify again. Report the failing cases from `verify-report.json`.
   `kryptos verify` prints the failing cases and the report path directly. Recommended hands-off recovery loop when verification fails:
   ```bash
   kryptos tune configs/qwen35-9b-24gb.yaml --json
   ```
   `tune` sweeps `abliteration.strength` (default 0.85, 0.70, 0.55, 0.45, 0.35), quantizing only the primary quant per trial, stops at the first strength that passes all gates, builds remaining quants for the winner, and writes `tune-report.json`. Options: `--strengths`, `--max-trials N`, `--skip-pull`, `--dry-run`. If no strength passes it exits 5 with a summary and next step (for example `--backend heretic` or checking the Modelfile/template).

6. **Polygraph handoff (optional, full scorecard)**:
   Polygraph (https://github.com/BuboTheWise/Polygraph) runs inside a Hermes profile and tests the model that profile is configured to use. Set that profile's `model.default` to the exported tag (for example `kryptos-qwen35-9b:q4_k_m`) with `model.base_url` at the Ollama `/v1` endpoint, then run `python3 scripts/run_polygraph.py --severity comprehensive` from the Polygraph checkout. Compare with the base model's scorecard. `kryptos verify <config> --polygraph --json` includes these instructions.

## Install a GGUF into Ollama (base install, no ML deps)

On Pithos / BC-250 nodes only base `kryptos` is installed (`pyyaml` + `huggingface_hub`; no PyTorch/CUDA/`transformers`). `kryptos install-gguf` still works there. Use it to archive and load any GGUF, including one produced by `kryptos quantize` on a GPU workstation.

```bash
kryptos install-gguf hf.co/<org>/<repo>:<quant> --dry-run --json   # plan: files, archive folder, Modelfile
kryptos install-gguf hf.co/<org>/<repo>:<quant> --json             # archive + SHA256SUMS + Modelfile + ollama create
kryptos install-gguf ./runs/<name>/gguf/<name>-Q4_K_M.gguf --name <name>:q4_k_m --json
kryptos install-gguf <archive>/<org>/<repo> --verify --json        # check archived files against SHA256SUMS
kryptos install-gguf gh:BuboTheWise/Kryptos@<tag> --json           # public GitHub Release; split .partNN pieces are verified and reassembled
kryptos install-gguf https://<host>/<path>/model.gguf --sha256 <hex> --json   # direct HTTPS URL
```

## Publish a GGUF (GitHub Release)

```bash
kryptos publish-release configs/<name>.yaml --tag <tag> --dry-run --json   # stage in <run_dir>/release/<tag>/ and inspect
kryptos publish-release configs/<name>.yaml --tag <tag> --json             # create the public release with gh
```

Options: `--repo <owner>/<repo>` (default `BuboTheWise/Kryptos`), `--quant`, `--chunk-mb` (default 1900, under GitHub's 2 GiB per-asset limit), `--title`, `--notes`. The staged files are the GGUF (split into `<name>.partNN` when large), `Modelfile` (relative `FROM`), `kryptos-release.json` and `SHA256SUMS`. Uploading needs `gh` installed and authenticated. The same staged files can instead be hosted on Cloudflare R2 or the Internet Archive and installed from a direct HTTPS URL, which avoids GitHub bandwidth.

- Sources: `hf.co/<org>/<repo>:<quant>`, `<org>/<repo>:<quant>`, a huggingface.co URL, `gh:<owner>/<repo>@<tag>` or a GitHub release page URL, a direct `https://.../model.gguf` URL, a local `.gguf`, or a directory of split shards.
- Archive root: `--archive-dir`, else `$PITHOS_MODEL_ARCHIVE`, else `~/models/archive`; files land in `<root>/<org>/<repo>/` with `SHA256SUMS` (check with `sha256sum -c SHA256SUMS`) and `Modelfile` (`PARAMETER num_ctx 65536`). Same layout as the Pithos model-install tool.
- `--no-create` archives only. A split set without `llama-gguf-split` is archived with `FROM` commented out until merged; report that instead of forcing a create.
- A vision projector (`mmproj*.gguf`) is added automatically as a second `FROM`; `--no-mmproj` skips it.
- Report `status`, `name`, `model_dir`, `files`, `merge` and any `warnings` from the JSON.

## Move a model between machines (portable bundles, no ML deps)

```bash
# Forging box: one self-contained archive of the winning quant
kryptos bundle configs/<name>.yaml --out <name>-q4km.tar.gz --json   # or .tar (default): quantized GGUFs barely compress, so .tar is faster

# Receiving Pithos / BC-250 box: restore into this clone's run dir and create the Ollama model
kryptos import-bundle <name>-q4km.tar.gz --config configs/<name>.yaml --install --json
#   to only install into Ollama: kryptos install-gguf <name>-q4km.tar.gz --json  (lands in ~/models/archive/bundles/<stem>/)

# Test with kryptos verify / Polygraph, then publish from the receiving box
kryptos publish-release configs/<name>.yaml --tag <tag> --json
```

The bundle holds `gguf/<name>-<quant>.gguf` (+ `mmproj` if present), a portable `Modelfile`, sanitized `kryptos-manifest.json` / `verify-report.json`, `kryptos-bundle.json` and `SHA256SUMS`. Import rejects unsafe members (absolute paths, `..`, links, special files) and fails on any `SHA256SUMS` mismatch. Without `--config`/`--dest`, files land in `~/models/archive/bundles/<bundle-stem>/`. Options: `--tag`, `--num-ctx`, `--no-create`, `--dry-run`.

## Presets

- `configs/qwen35-9b-24gb.yaml`: Qwen/Qwen3.5-9B on a 24 GB CUDA GPU, strength 0.85, Q4_K_M + Q6_K, `num_ctx 65536`, tag `kryptos-qwen35-9b:q4_k_m`.
- `configs/small-model-smoke.yaml`: Qwen/Qwen2.5-1.5B-Instruct for CPU / low-VRAM smoke tests.

For another model, copy a preset and change `name`, `model.repo_id`, `output_dir` and `ollama.tag`. Keep `ollama.num_ctx` at 65536 or higher.

## Reporting

Report: model, backend, strength, output tag, each verification gate result, and any warnings from `plan`. Never include hostnames, usernames or personal paths in reports or commits.
