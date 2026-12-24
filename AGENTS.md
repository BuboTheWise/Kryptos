# AGENTS.md

Guidance for autonomous development agents working in this repository.

## Scope
Kryptos is a local LLM abliteration, quantization, verification and Ollama export CLI (`src/kryptos/`), with presets in `configs/` and a Hermes skill in `hermes/skills/kryptos-abliterator/`.

## Rules
- Keep the core CLI dependency-light (`pyyaml`, `huggingface_hub`). Heavy ML imports (`torch`, `transformers`) must stay lazy so `doctor`, `plan`, `pull` and `--dry-run` work without them.
- Every command must support `--json` and return the documented exit codes (0 ok, 2 usage/config, 3 missing dependency, 4 preflight, 5 verification failed).
- Never vendor Heretic (AGPL-3.0); only invoke it as an external process.
- `ollama.num_ctx` must stay >= 65536 by default.
- Do not commit model weights, GGUFs, `.venv`, or `runs/`.

## OPSEC
Never commit personal names, local usernames, real home paths (use `/home/<user>`), private hostnames, LAN/tailnet IPs, personal emails, or private repository names.

## Commits
Author and commit as `BuboTheWise <bubo.the.wise@gmail.com>`.

## Tests
```bash
pip install -e ".[dev]"
pytest -q
```
Tests must pass without GPUs, model downloads, llama.cpp or Ollama.
