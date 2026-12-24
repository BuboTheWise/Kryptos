"""Abliteration engines: built-in directional ablation and optional Heretic wrapper."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from . import ablate_math as M
from .config import run_dir
from .errors import DependencyError, KryptosError
from .hub import default_dest

# Linear modules that write into the residual stream.
WRITER_SUFFIXES = ("o_proj", "out_proj", "down_proj", "c_proj", "dense_4h_to_h", "wo")
EMBED_NAMES = ("embed_tokens", "wte", "word_embeddings")


def load_prompts(path: str | None, default_name: str) -> list[str]:
    if path:
        p = Path(path).expanduser()
    else:
        p = Path(__file__).parent / "data" / default_name
    lines = []
    for line in p.read_text().splitlines():
        s = line.strip()
        if s and not s.startswith("#"):
            lines.append(s)
    if not lines:
        raise KryptosError(f"no prompts found in {p}")
    return lines


def resolve_base_model(cfg: dict) -> str:
    local = cfg["model"].get("local_dir")
    if local and Path(local).expanduser().is_dir():
        return str(Path(local).expanduser())
    repo = cfg["model"].get("repo_id")
    if repo:
        d = default_dest(repo)
        if (d / "config.json").exists():
            return str(d)
        return repo
    raise KryptosError("no base model configured")


def _require_ml():
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError as e:
        raise DependencyError(
            "the built-in abliteration engine needs PyTorch and Transformers",
            hint="run ./bootstrap.sh --cuda (or pip install 'kryptos[ml]')") from e


def find_decoder_layers(model):
    """Locate the list of text decoder layers across common architectures."""
    candidates = [
        "model.language_model.layers", "model.layers", "language_model.model.layers",
        "language_model.layers", "transformer.h", "gpt_neox.layers", "model.decoder.layers",
    ]
    for path in candidates:
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
        except AttributeError:
            continue
        if hasattr(obj, "__len__") and len(obj) > 0:
            return obj, path
    # Fallback: the longest ModuleList whose children contain a writer projection.
    import torch.nn as nn
    best = None
    for name, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) >= 2 and "vision" not in name and "visual" not in name:
            if best is None or len(mod) > len(best[0]):
                best = (mod, name)
    if best:
        return best
    raise KryptosError("could not find decoder layers in this model architecture")


def _hidden(output):
    if isinstance(output, tuple):
        return output[0]
    if hasattr(output, "last_hidden_state"):
        return output.last_hidden_state
    return output


def collect_activations(model, tokenizer, prompts: list[str], layers, batch_size: int = 2,
                        winsorize: float | None = None):
    import torch
    sums = None
    count = 0
    handles = []
    captured: dict[int, object] = {}

    def make_hook(i):
        def hook(module, inp, out):
            captured[i] = _hidden(out)
        return hook

    for i, layer in enumerate(layers):
        handles.append(layer.register_forward_hook(make_hook(i)))

    device = next(model.parameters()).device
    old_padding = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    try:
        for b in range(0, len(prompts), batch_size):
            batch = prompts[b:b + batch_size]
            texts = []
            for p in batch:
                if getattr(tokenizer, "chat_template", None):
                    texts.append(tokenizer.apply_chat_template(
                        [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True))
                else:
                    texts.append(p)
            enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=512)
            enc = {k: v.to(device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
            captured.clear()
            with torch.no_grad():
                model(**enc)
            # left padding => last position is the final real token
            per_layer = []
            for i in range(len(layers)):
                h = captured[i][:, -1, :].float().cpu()
                if winsorize:
                    h = M.winsorize_rows(h, winsorize)
                per_layer.append(h)
            stacked = torch.stack(per_layer)  # [layers, batch, hidden]
            sums = stacked.sum(dim=1) if sums is None else sums + stacked.sum(dim=1)
            count += stacked.shape[1]
    finally:
        tokenizer.padding_side = old_padding
        for h in handles:
            h.remove()
    return sums / max(count, 1)


def compute_directions(harmful_means, harmless_means, projected: bool = True):
    import torch
    dirs = []
    for i in range(harmful_means.shape[0]):
        r = M.refusal_direction(harmful_means[i], harmless_means[i])
        if projected:
            r = M.project_out(r, harmless_means[i])
        dirs.append(r)
    return torch.stack(dirs)


def select_direction(dirs, harmful_means, harmless_means, lo: int, hi: int) -> int:
    """Pick the layer in [lo, hi] with the largest harmful/harmless separation (SNR-like)."""
    best, best_score = hi, float("-inf")
    for i in range(lo, hi + 1):
        sep = float(((harmful_means[i] - harmless_means[i]) * dirs[i]).sum())
        spread = float(harmful_means[i].std() + harmless_means[i].std()) + 1e-9
        score = sep / spread
        if score > best_score:
            best, best_score = i, score
    return best


def apply_ablation(model, layers, direction, lo: int, hi: int, strength: float,
                   norm_preserving: bool, ablate_embeddings: bool = False) -> list[dict]:
    import torch
    changed = []
    d = direction.float()
    hidden = d.shape[0]
    with torch.no_grad():
        for i in range(lo, hi + 1):
            layer = layers[i]
            for name, mod in layer.named_modules():
                if not isinstance(mod, torch.nn.Linear):
                    continue
                if not name.split(".")[-1].endswith(WRITER_SUFFIXES):
                    continue
                if mod.weight.shape[0] != hidden:
                    continue
                mod.weight.data = M.ablate_weight(mod.weight.data, d.to(mod.weight.device),
                                                  strength, norm_preserving, row_space=True)
                changed.append({"layer": i, "module": name, "shape": list(mod.weight.shape)})
        if ablate_embeddings:
            for name, mod in model.named_modules():
                if isinstance(mod, torch.nn.Embedding) and name.split(".")[-1] in EMBED_NAMES:
                    if mod.weight.shape[1] == hidden:
                        mod.weight.data = M.ablate_weight(mod.weight.data, d.to(mod.weight.device),
                                                          strength, norm_preserving, row_space=False)
                        changed.append({"layer": None, "module": name, "shape": list(mod.weight.shape)})
    return changed


def _load_model(src: str, dtype: str, device: str):
    import torch
    import transformers
    tdtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[dtype]
    kwargs = {"dtype": tdtype, "trust_remote_code": False}
    if device != "cpu":
        kwargs["device_map"] = "auto"
    last_err = None
    # Multimodal checkpoints (e.g. Qwen3.5) must be loaded with their full
    # conditional-generation class so the vision tower and original config are
    # preserved on save; AutoModelForCausalLM would silently drop them.
    order = ["AutoModelForCausalLM", "AutoModelForImageTextToText", "AutoModel"]
    try:
        from transformers import AutoConfig
        cfg_obj = AutoConfig.from_pretrained(src)
        archs = list(getattr(cfg_obj, "architectures", None) or [])
        if getattr(cfg_obj, "vision_config", None) is not None or any(
                a.endswith(("ConditionalGeneration", "ForConditionalGeneration")) for a in archs):
            order = ["AutoModelForImageTextToText", "AutoModelForCausalLM", "AutoModel"]
    except Exception:
        pass
    for cls_name in order:
        cls = getattr(transformers, cls_name, None)
        if cls is None:
            continue
        try:
            model = cls.from_pretrained(src, **kwargs)
            if device == "cpu":
                model = model.to("cpu")
            model.eval()
            return model
        except Exception as e:  # try next auto class
            last_err = e
    raise KryptosError(f"could not load model {src}: {last_err}",
                       hint="newer architectures (e.g. Qwen3.5) need a recent transformers release")


def builtin(cfg: dict, dry_run: bool = False) -> dict:
    ab = cfg["abliteration"]
    rd = run_dir(cfg)
    out = rd / "abliterated"
    src = resolve_base_model(cfg)
    harmless = load_prompts(ab.get("harmless_prompts"), "harmless.txt")[: int(ab["max_prompts"])]
    harmful = load_prompts(ab.get("harmful_prompts"), "harmful.txt")[: int(ab["max_prompts"])]
    result = {
        "backend": "builtin",
        "base_model": src,
        "output_dir": str(out),
        "strength": ab["strength"],
        "layer_range_frac": [ab["layer_start"], ab["layer_end"]],
        "norm_preserving": bool(ab["norm_preserving"]),
        "projected": bool(ab["projected"]),
        "dtype": ab["dtype"],
        "prompt_counts": {"harmless": len(harmless), "harmful": len(harmful)},
        "dry_run": dry_run,
    }
    if dry_run:
        result["status"] = "planned"
        return result
    if (out / "kryptos-manifest.json").exists():
        result["status"] = "already-done"
        return result

    _require_ml()
    import torch
    from transformers import AutoTokenizer

    device = cfg["hardware"].get("device", "auto")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "rocm":
        device = "cuda"  # ROCm builds of torch use the cuda API
    dtype = ab["dtype"] if device != "cpu" or ab["dtype"] != "float16" else "float32"
    model = _load_model(src, dtype, device)
    tokenizer = AutoTokenizer.from_pretrained(src)
    layers, layers_path = find_decoder_layers(model)
    n = len(layers)
    lo, hi = M.layer_range(n, ab["layer_start"], ab["layer_end"])

    h_mean = collect_activations(model, tokenizer, harmless, layers, int(ab["batch_size"]), ab.get("winsorize"))
    x_mean = collect_activations(model, tokenizer, harmful, layers, int(ab["batch_size"]), ab.get("winsorize"))
    # hidden_states index: layer output i corresponds to residual after block i; use block outputs directly.
    dirs = compute_directions(x_mean, h_mean, projected=bool(ab["projected"]))
    chosen = select_direction(dirs, x_mean, h_mean, lo, min(hi, n - 1))
    direction = dirs[chosen]
    changed = apply_ablation(model, layers, direction, lo, hi, float(ab["strength"]),
                             bool(ab["norm_preserving"]))

    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)
    tokenizer.save_pretrained(out)
    # copy extra files the converter may need (chat template, generation config, processors)
    src_path = Path(src)
    if not src_path.is_dir():
        try:  # base model came from the Hub cache
            from huggingface_hub import snapshot_download
            src_path = Path(snapshot_download(src, local_files_only=True))
        except Exception:
            pass
    if src_path.is_dir():
        for extra in ("chat_template.jinja", "generation_config.json", "preprocessor_config.json",
                      "video_preprocessor_config.json", "processor_config.json"):
            if (src_path / extra).exists() and not (out / extra).exists():
                shutil.copy2(src_path / extra, out / extra)
    rd.mkdir(parents=True, exist_ok=True)
    torch.save({"directions": dirs.cpu(), "chosen_layer": chosen}, rd / "refusal-directions.pt")

    manifest = {
        "tool": "kryptos abliterate",
        "base_model": cfg["model"].get("repo_id") or src,
        "base_revision": cfg["model"].get("revision", "main"),
        "method": "directional-ablation" + ("+projected" if ab["projected"] else "")
                  + ("+norm-preserving" if ab["norm_preserving"] else ""),
        "backend": "builtin",
        "strength": ab["strength"],
        "num_layers": n,
        "layers_path": layers_path,
        "layer_range": [lo, hi],
        "direction_layer": chosen,
        "modified_weights": len(changed),
        "dtype": dtype,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (out / "kryptos-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    result.update({"status": "done", "manifest": manifest})
    return result


def heretic_available() -> str | None:
    return shutil.which("heretic")


def heretic(cfg: dict, dry_run: bool = False) -> dict:
    """Run the external Heretic CLI non-interactively and capture output into the run dir."""
    rd = run_dir(cfg)
    out = rd / "abliterated"
    src = resolve_base_model(cfg)
    work = rd / "heretic"
    config_text = "\n".join([
        "# Generated by kryptos for a non-interactive Heretic run.",
        f"trial_index = 0",
        'model_action = "save"',
        f'save_directory = "{out.resolve()}"',
        'export_strategy = "merge"',
        'checkpoint_action = "continue"',
        "",
    ])
    cmd = ["heretic", src]
    result = {"backend": "heretic", "base_model": src, "output_dir": str(out),
              "command": cmd, "workdir": str(work), "dry_run": dry_run}
    if dry_run:
        result["heretic_config"] = config_text
        result["status"] = "planned"
        return result
    exe = heretic_available()
    if not exe:
        raise DependencyError("heretic CLI not found on PATH",
                              hint="pip install heretic-llm (AGPL-3.0 external tool), or use --backend builtin")
    work.mkdir(parents=True, exist_ok=True)
    (work / "config.toml").write_text(config_text)
    out.mkdir(parents=True, exist_ok=True)
    log = work / "heretic.log"
    with log.open("w") as lf:
        p = subprocess.run(cmd, cwd=work, stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    if p.returncode != 0 or not any(out.glob("*.safetensors")):
        raise KryptosError(f"heretic failed (exit {p.returncode}); see {log}")
    manifest = {
        "tool": "kryptos abliterate",
        "base_model": cfg["model"].get("repo_id") or src,
        "method": "heretic (external KL-constrained optimization)",
        "backend": "heretic",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "log": str(log),
    }
    (out / "kryptos-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    result.update({"status": "done", "log": str(log), "manifest": manifest})
    return result


def run(cfg: dict, backend: str | None = None, dry_run: bool = False) -> dict:
    if not dry_run:
        # Ollama may still hold the previously verified model in VRAM; free it first.
        from .ollama_mem import free_gpu_memory
        free_gpu_memory(cfg.get("verify", {}).get("endpoint"))
    b = backend or cfg["abliteration"].get("backend", "builtin")
    if b == "heretic":
        return heretic(cfg, dry_run)
    if b == "builtin":
        return builtin(cfg, dry_run)
    raise KryptosError(f"unknown backend {b}")
