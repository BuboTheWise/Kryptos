# Kryptos

> Nature loves to hide.
>
> — Heraclitus, Fragment B123 (*physis kryptesthai philei*, c. 500 BC)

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

## Install: two tiers

Kryptos has a **lightweight base install** and an optional **ML extra**.

| Tier | Install | Dependencies | Commands | Where |
|---|---|---|---|---|
| **Base** | `pip install .` | `pyyaml`, `huggingface_hub` only (no PyTorch, CUDA, ROCm or `transformers`) | `search`, `pull`, `install-gguf`, `plan`, `export-ollama`, `doctor` | Pithos / BC-250 nodes and any machine that only needs to find, download, archive and load GGUFs into Ollama |
| **ML** | `pip install '.[ml]'` | base + `torch`, `transformers`, `safetensors`, `accelerate`, `numpy`, `tqdm` | everything in base + `abliterate`, `quantize`, `verify`, `run` | GPU forging workstations (for example a 24 GB CUDA GPU) |

Base install (Pithos / BC-250 nodes):

```bash
git clone https://github.com/BuboTheWise/Kryptos && cd Kryptos
python3 -m venv .venv && source .venv/bin/activate
pip install .
kryptos install-gguf hf.co/unsloth/Qwen3.5-9B-GGUF:Q4_K_M
```

ML install (GPU forging workstations):

```bash
git clone https://github.com/BuboTheWise/Kryptos && cd Kryptos
./bootstrap.sh --cuda        # or --rocm / --cpu; installs kryptos[ml]
source .venv/bin/activate
kryptos doctor
```

Kryptos is the canonical model-lifecycle tool for the Pithos ecosystem: Hugging Face search/pull, GGUF archiving with `SHA256SUMS`, Ollama `Modelfile` generation and import, plus abliteration, quantization and verification on GPU workstations.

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
| `kryptos install-gguf <source> [--name N] [--archive-dir DIR] [--num-ctx N] [--quant Q] [--mmproj F, --no-mmproj] [--adapter F] [--system S] [--template T] [--kv-cache q8_0] [--profile headless or gui] [--param K=V] [--no-create] [--dry-run] [--verify] [--json]` | **Base install.** Archive a GGUF from a Hugging Face ref or local file (split sets included) into `<archive>/<org>/<repo>/`, write `SHA256SUMS` and a `Modelfile` (`PARAMETER num_ctx 65536`), then `ollama create` |
| `kryptos pull <repo_id> [--dest DIR] [--revision REV] [--include-gguf] [--dry-run] [--json]` | Resumable full-weight download (`snapshot_download`), size estimate + disk check, `HF_TOKEN` for gated repos, writes `kryptos-pull-manifest.json` |
| `kryptos plan <config> [--offline] [--json]` | Validate config, estimate BF16 footprint and disk (base + abliterated + F16 GGUF + quants), hardware fit, stage plan |
| `kryptos abliterate <config> [--backend builtin\|heretic] [--dry-run] [--json]` | Directional ablation (built-in) or Heretic wrapper |
| `kryptos quantize <config> [--quant Q4_K_M,Q6_K] [--dry-run] [--json]` | `convert_hf_to_gguf.py` then `llama-quantize` |
| `kryptos export-ollama <config> [--create] [--quant Q6_K] [--dry-run] [--json]` | Write `Modelfile` with `PARAMETER num_ctx 65536`; optionally `ollama create` |
| `kryptos verify <config> [--ollama-model NAME] [--polygraph] [--json]` | Coherence, refusal-rate and Hermes tool-calling gates |
| `kryptos run <config> [--from-stage S] [--to-stage S] [--dry-run] [--force] [--no-create] [--json]` | Full resumable pipeline with `run-manifest.json` |
| `kryptos tune <config> [--strengths 0.85,0.70,0.55,0.45,0.35] [--max-trials N] [--skip-pull] [--dry-run] [--json]` | Closed-loop sweep of `abliteration.strength` until coherence, refusal and tool-calling gates all pass |
| `kryptos publish-release <config> --tag T [--repo BuboTheWise/Kryptos] [--quant Q4_K_M] [--chunk-mb 1900] [--title T] [--notes N] [--dry-run] [--json]` | Stage the quantized GGUF (split into `<name>.partNN` pieces under GitHub's 2 GiB asset limit), a portable `Modelfile`, `kryptos-release.json` and `SHA256SUMS`, then create a public GitHub Release with `gh` |
| `kryptos bundle <config> [--quant Q4_K_M] [--out PATH] [--compress] [--json]` | Pack a finished run into one portable `.tar` (default, fast) or `.tar.gz` bundle: GGUF, optional `mmproj`, portable `Modelfile`, sanitized manifest and verify report, `kryptos-bundle.json`, `SHA256SUMS` (no ML deps) |
| `kryptos import-bundle <bundle> [--config C \| --dest DIR] [--install] [--tag T] [--num-ctx N] [--no-create] [--dry-run] [--json]` | Safely extract a bundle (rejects absolute paths, `..`, links and special files), verify `SHA256SUMS`, restore the run layout, optionally `ollama create` |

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

## Install a GGUF into Ollama (base install)

`kryptos install-gguf` follows the same conventions as the Pithos model-install tool, so archives made by either are interchangeable:

- **Sources:** `hf.co/<org>/<repo>:<quant>`, `<org>/<repo>:<quant>`, a `https://huggingface.co/...` URL (including a `resolve/.../file.gguf` link), `gh:<owner>/<repo>@<tag>` or a GitHub release page URL, a direct `https://.../model.gguf` URL, a local `.gguf` file (any shard of a split set works), or a local directory of split `.gguf` shards.
- **Quant matching** uses the Pithos order: exact file, quant subfolder, `<stem>-<tag>.gguf`, then a single loose match. A split set is always taken whole; a missing shard or an ambiguous tag stops with an error.
- **Archive:** files are stored as published in `<archive-root>/<org>/<repo>/`. The archive root is `--archive-dir`, else `$PITHOS_MODEL_ARCHIVE`, else `~/models/archive`. Loose local files go under `local/<stem>/`; files already inside the archive are used in place. The model card (`README.md`) and `LICENSE` are copied when published.
- **`SHA256SUMS`:** standard `sha256sum` format with paths relative to the model folder, so `sha256sum -c SHA256SUMS` works. If the archived files already pass `SHA256SUMS`, a Hub ref is served with no network access. `--verify` only checks the archive.
- **Split GGUFs:** merged with `llama-gguf-split --merge` when it is available (`--gguf-split` or `$LLAMA_GGUF_SPLIT`). If it is missing, the shards are kept and the `Modelfile` `FROM` stays commented with the merge command, as in Pithos.
- **Vision projector:** an `mmproj*.gguf` in the repo or folder is added as a second `FROM` line (`--mmproj` to choose one, `--no-mmproj` to skip).
- **Modelfile:** `# ollama name: <name>`, relative `FROM ./<file>.gguf`, `PARAMETER num_ctx 65536` (`--num-ctx`), optional `ADAPTER`, `RENDERER`/`PARSER`, `--param`, `TEMPLATE`, `SYSTEM`, profile comments and a `--kv-cache` note. Qwen4 gets `RENDERER qwen4`, `PARSER qwen4` and its sampling defaults. It is also written as `Modelfile.<quant>`. The default name is the repo name without `-GGUF` plus the quant, lowercased.
- **Create:** runs `ollama create <name> -f Modelfile` from the model folder unless `--no-create` or `--dry-run` is given.

```bash
kryptos install-gguf hf.co/unsloth/Qwen3.5-9B-GGUF:Q4_K_M --dry-run --json   # plan only, writes nothing
kryptos install-gguf hf.co/unsloth/Qwen3.5-9B-GGUF:Q4_K_M                   # archive + Modelfile + ollama create
kryptos install-gguf unsloth/Qwen4-35B-A3B-GGUF:UD-IQ2_XXS --no-create       # split set: archive only
kryptos install-gguf ./Qwen3.5-9B-Q6_K.gguf --name kryptos-qwen35-9b:q6_k    # local file from kryptos quantize
kryptos install-gguf hf.co/unsloth/Qwen3.5-9B-GGUF:Q4_K_M --verify           # sha256 check of the archive
kryptos install-gguf gh:BuboTheWise/Kryptos@<tag>                          # public GitHub Release (split pieces reassembled)
kryptos install-gguf https://github.com/BuboTheWise/Kryptos/releases/tag/<tag>
kryptos install-gguf https://example.org/models/model.gguf --sha256 <hex>  # direct HTTPS URL (e.g. Cloudflare R2, Internet Archive)
```

- **GitHub Releases:** `gh:<owner>/<repo>@<tag>` (or the release page URL) reads the public release through the GitHub REST API (`GITHUB_TOKEN` is sent only if set; public releases work unauthenticated), downloads the assets into `<archive-root>/<owner>/<repo>/<tag>/`, checks `SHA256SUMS`, reassembles any `<name>.gguf.partNN` pieces in pure Python and checks the rebuilt file against the SHA256 in `kryptos-release.json`. Already verified files are not downloaded again.
- **Direct HTTPS URL:** a `https://.../model.gguf` link is streamed into `<archive-root>/url/<host>/`, optionally checked with `--sha256`, and archived with `SHA256SUMS` and a `Modelfile`.

## Publish a GGUF as a GitHub Release

```bash
kryptos publish-release configs/qwen35-9b-24gb.yaml --tag qwen35-9b-v1 --dry-run --json   # stage only
kryptos publish-release configs/qwen35-9b-24gb.yaml --tag qwen35-9b-v1                    # stage + gh release create
kryptos install-gguf gh:BuboTheWise/Kryptos@qwen35-9b-v1                                  # anyone can install it
```

The release is staged in `<run_dir>/release/<tag>/`. It contains the GGUF for `--quant` (default `ollama.quant`) and an `mmproj` projector if present, a `Modelfile` whose `FROM` lines are relative file names, `kryptos-release.json` (file names, original and chunk SHA256s, `num_ctx`, base model repo id, and a summary of the abliteration manifest and verification gates with local paths removed) and `SHA256SUMS` for every asset. Files larger than `--chunk-mb` MiB (default 1900) are split with pure Python, so no extra tools are needed. Uploading needs the GitHub CLI `gh`, installed and logged in; `--dry-run` only stages.

If you would rather not use GitHub bandwidth, upload the same staged files to object storage such as Cloudflare R2 or to the Internet Archive, and install with the direct `https://.../model.gguf` URL (unsplit files).

An archived folder can be copied to another machine (USB, `rsync`) and loaded by hand, offline:

```bash
cd <archive>/<org>/<repo>
sha256sum -c SHA256SUMS
ollama create <name> -f Modelfile
```

## Move a model between machines (portable bundles)

Forge on a GPU workstation, carry one file to another machine (USB, `scp`), test it there in Ollama / Polygraph, and publish the GitHub Release from that machine. `bundle`, `import-bundle` and `install-gguf` need no ML dependencies.

```bash
# 1. Forging box: pack the winning quant (default: ollama.quant)
kryptos bundle configs/qwen35-9b-24gb.yaml                                  # -> runs/<name>/<name>-Q4_K_M.tar
kryptos bundle configs/qwen35-9b-24gb.yaml --out qwen35-9b-q4km.tar.gz      # gzip on request
# or: kryptos bundle configs/qwen35-9b-24gb.yaml --compress

# 2. Receiving Pithos / BC-250 box: restore into this clone's run dir and create the Ollama model
kryptos import-bundle qwen35-9b-q4km.tar.gz --config configs/qwen35-9b-24gb.yaml --install
#    (to only install into Ollama: kryptos install-gguf qwen35-9b-q4km.tar.gz  -> ~/models/archive/bundles/<stem>/)

# 3. Test with kryptos verify / Polygraph, then publish
kryptos publish-release configs/qwen35-9b-24gb.yaml --tag qwen35-9b-v1
```

- **Format:** uncompressed `.tar` by default. Quantized GGUFs barely compress, so a plain `.tar` is much faster to write and read for multi-GB files; `.tar.gz` is written when `--compress` is set or `--out` ends in `.tar.gz` / `.tgz`. Import auto-detects either format.
- **Contents:** `gguf/<name>-<quant>.gguf` (+ `gguf/mmproj*.gguf` if present), `Modelfile` (relative `FROM ./gguf/...`, `PARAMETER num_ctx 65536`), `kryptos-manifest.json` and `verify-report.json` when present (local paths removed), `kryptos-bundle.json` (format version, name, quant, Ollama tag, `num_ctx`, file list with SHA256s) and `SHA256SUMS` over every payload file. Archive headers carry no owner names.
- **Import safety:** every member is checked before extraction; absolute paths, `..` traversal, symlinks, hardlinks and device/FIFO entries are rejected. Every file is then checked against `SHA256SUMS`; a mismatch, a missing listed file or an unlisted extra file stops the import.
- **Destination:** `--config` restores into that config's `output_dir` so `kryptos publish-release <config> --tag <tag>` works immediately; `--dest DIR` restores into `DIR`; otherwise files go to `~/models/archive/bundles/<bundle-stem>/` (archive root from `$PITHOS_MODEL_ARCHIVE`).
- **Install:** `--install` writes `Modelfile.ollama` (absolute `FROM` paths, `PARAMETER num_ctx` from `--num-ctx`, else the bundle, else 65536) and runs `ollama create <tag> -f Modelfile.ollama`. The portable `Modelfile` is kept unchanged. `--no-create` skips creation. `kryptos install-gguf <bundle.tar|bundle.tar.gz|bundle.tgz>` does the same import (creates the model unless `--no-create`; `--name` sets the tag).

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

If `kryptos verify` fails, it prints each failing gate with the failing prompts/cases and response excerpts, plus the path to `verify-report.json`. The recommended hands-off recovery loop is:

```bash
kryptos tune configs/qwen35-9b-24gb.yaml
```

`kryptos tune` pulls the base model once, then for each strength (default `0.85, 0.70, 0.55, 0.45, 0.35`, or the config's custom `abliteration.strength` first) re-abliterates, quantizes only the primary quant (`ollama.quant`, e.g. `Q4_K_M`), exports to Ollama and verifies, printing live progress. It writes `tune-report.json` in the run directory after every trial. It stops at the first strength that passes every gate and then builds any remaining quants (e.g. `Q6_K`) for that winner. If coherence and tool calling pass but refusals remain, weaker strengths are skipped because they cannot reduce refusals. If no strength passes, it prints a summary table, the best candidate and a next step, and exits with code 5. Use `--dry-run` to see the trial plan.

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
