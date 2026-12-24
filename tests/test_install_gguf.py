"""Tests for the base 'kryptos install-gguf' command (no network, no ML deps)."""
import hashlib
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from kryptos import cli, install_gguf as ig
from kryptos.errors import ConfigError, KryptosError

ROOT = Path(__file__).resolve().parents[1]


def _gguf(path: Path, data: bytes = b"GGUF-test") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def run_cli(*args):
    return cli.main([str(a) for a in args])


# ------------------------------------------------------------ parsing

@pytest.mark.parametrize("ref,repo,tag", [
    ("hf.co/unsloth/Qwen3.5-9B-GGUF:Q4_K_M", "unsloth/Qwen3.5-9B-GGUF", "Q4_K_M"),
    ("unsloth/Qwen3.5-9B-GGUF:Q4_K_M", "unsloth/Qwen3.5-9B-GGUF", "Q4_K_M"),
    ("https://huggingface.co/unsloth/Qwen3.5-9B-GGUF:Q6_K", "unsloth/Qwen3.5-9B-GGUF", "Q6_K"),
    ("https://huggingface.co/unsloth/Qwen3.5-9B-GGUF", "unsloth/Qwen3.5-9B-GGUF", None),
    ("huggingface.co/unsloth/Qwen3.5-9B-GGUF:Q4_K_M", "unsloth/Qwen3.5-9B-GGUF", "Q4_K_M"),
    ("https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
     "unsloth/Qwen4-35B-A3B-GGUF", "UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"),
])
def test_parse_hf_refs(ref, repo, tag):
    r = ig.parse_source(ref)
    assert r["kind"] == "hf" and r["repo_id"] == repo and r["tag"] == tag


def test_parse_local_and_bad(tmp_path):
    f = _gguf(tmp_path / "m.gguf")
    assert ig.parse_source(str(f))["kind"] == "local"
    assert ig.parse_source(str(tmp_path))["kind"] == "local"
    with pytest.raises(ConfigError):
        ig.parse_source(str(tmp_path / "missing.gguf"))
    with pytest.raises(ConfigError):
        ig.parse_source("not a ref")


def test_default_name_matches_pithos():
    assert ig.default_name("Qwen3.6-35B-A3B-GGUF", "UD-IQ2_M") == "qwen3.6-35b-a3b:ud-iq2_m"
    assert ig.default_name("Qwen3.6-35B-A3B-GGUF", "Qwen3.6-35B-A3B-UD-IQ2_M.gguf") == "qwen3.6-35b-a3b:ud-iq2_m"


# ------------------------------------------------------------ resolution

LISTING = [
    "Qwen3.5-9B-Q4_K_M.gguf", "Qwen3.5-9B-Q6_K.gguf", "Qwen3.5-9B-Q8_0.gguf",
    "mmproj-F16.gguf", "mmproj-BF16.gguf", "README.md",
    "UD-IQ2_XXS/Big-UD-IQ2_XXS-00001-of-00002.gguf", "UD-IQ2_XXS/Big-UD-IQ2_XXS-00002-of-00002.gguf",
]


def test_resolve_single_quant():
    assert ig.resolve_quant(LISTING, "Q4_K_M") == ["Qwen3.5-9B-Q4_K_M.gguf"]
    assert ig.resolve_quant(LISTING, "q6_k") == ["Qwen3.5-9B-Q6_K.gguf"]
    assert ig.resolve_quant(LISTING, "Qwen3.5-9B-Q8_0.gguf") == ["Qwen3.5-9B-Q8_0.gguf"]


def test_resolve_split_set_whole_and_folder():
    want = ["UD-IQ2_XXS/Big-UD-IQ2_XXS-00001-of-00002.gguf", "UD-IQ2_XXS/Big-UD-IQ2_XXS-00002-of-00002.gguf"]
    assert ig.resolve_quant(LISTING, "UD-IQ2_XXS") == want
    assert ig.resolve_quant(LISTING, "UD-IQ2_XXS/Big-UD-IQ2_XXS-00002-of-00002.gguf")[-1] == want[1]
    assert ig.resolve_quant(LISTING, "Big-UD-IQ2_XXS") == want


def test_resolve_missing_shard_errors():
    with pytest.raises(KryptosError):
        ig.resolve_quant(["M-Q4-00001-of-00003.gguf", "M-Q4-00003-of-00003.gguf"], "Q4")


def test_resolve_ambiguous_errors():
    with pytest.raises(ConfigError):
        ig.resolve_quant(LISTING, "Q")


def test_find_mmproj_prefers_f16():
    assert ig.find_mmproj(LISTING, ["Qwen3.5-9B-Q4_K_M.gguf"]) == "mmproj-F16.gguf"
    assert ig.find_mmproj(["a.gguf"], ["a.gguf"]) is None


# ------------------------------------------------------------ local install

def test_local_file_archives_sums_and_modelfile(tmp_path, capsys):
    src = _gguf(tmp_path / "dl" / "Qwen3.5-9B-Q4_K_M.gguf", b"weights")
    _gguf(tmp_path / "dl" / "mmproj-F16.gguf", b"proj")
    arch = tmp_path / "archive"
    rc = run_cli("install-gguf", src, "--archive-dir", arch, "--no-create", "--json")
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    md = arch / "local" / "Qwen3.5-9B-Q4_K_M"
    assert out["ok"] and out["status"] == "archived" and Path(out["model_dir"]) == md
    assert (md / "Qwen3.5-9B-Q4_K_M.gguf").read_bytes() == b"weights"
    mf = (md / "Modelfile").read_text()
    assert "FROM ./Qwen3.5-9B-Q4_K_M.gguf\n" in mf
    assert "FROM ./mmproj-F16.gguf\n" in mf
    assert "PARAMETER num_ctx 65536\n" in mf
    sums = (md / "SHA256SUMS").read_text()
    assert hashlib.sha256(b"weights").hexdigest() + "  Qwen3.5-9B-Q4_K_M.gguf" in sums
    chk = subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=md, capture_output=True, text=True)
    assert chk.returncode == 0, chk.stdout + chk.stderr


def test_num_ctx_override_and_options(tmp_path):
    src = _gguf(tmp_path / "dl" / "m-Q4_K_M.gguf")
    arch = tmp_path / "a"
    r = ig.install_gguf(str(src), archive_dir=str(arch), no_create=True, num_ctx=32768, no_mmproj=True,
                        system="Be helpful.", kv_cache="q8_0", profile="gui", params=["temperature=0.7"],
                        name="custom:tag")
    mf = r["modelfile_text"]
    assert "# ollama name: custom:tag" in mf
    assert "PARAMETER num_ctx 32768" in mf and "65536" not in mf
    assert 'SYSTEM """Be helpful."""' in mf
    assert "# kv cache: q8_0" in mf
    assert "# profile: gui" in mf
    assert "PARAMETER temperature 0.7" in mf
    assert "mmproj" not in mf


def test_local_split_dir_without_merge_tool(tmp_path, monkeypatch):
    d = tmp_path / "unsloth" / "Qwen4-35B-A3B-GGUF"
    _gguf(d / "UD-IQ2_XXS" / "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf", b"aaaa")
    _gguf(d / "UD-IQ2_XXS" / "Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf", b"bbbb")
    monkeypatch.setattr(ig, "find_gguf_split", lambda explicit=None: None)
    arch = tmp_path / "archive"
    r = ig.install_gguf(str(d), archive_dir=str(arch), no_create=True)
    md = arch / "unsloth" / "Qwen4-35B-A3B-GGUF"
    assert r["split"] and r["files"] == [
        "UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
        "UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf"]
    assert r["name"] == "qwen4-35b-a3b:ud-iq2_xxs"
    mf = (md / "Modelfile").read_text()
    assert "# FROM ./UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS.gguf" in mf
    assert "llama-gguf-split --merge" in mf
    assert "RENDERER qwen4" in mf and "PARSER qwen4" in mf
    assert (md / "Modelfile.qwen4-35b-a3b-ud-iq2_xxs").exists()
    assert ig.verify_sums(md)["ok"]
    # create requested -> dependency error (exit 3)
    with pytest.raises(KryptosError) as e:
        ig.install_gguf(str(d), archive_dir=str(arch))
    assert e.value.exit_code == 3


def _fake_split(tmp_path: Path) -> Path:
    tool = tmp_path / "llama-gguf-split"
    tool.write_text("#!/usr/bin/env python3\nimport sys\n"
                    "src, dst = sys.argv[2], sys.argv[3]\n"
                    "import re, pathlib\n"
                    "p = pathlib.Path(src)\n"
                    "m = re.match(r'(.+)-00001-of-(\\d{5})\\.gguf', p.name)\n"
                    "data = b''.join((p.parent / f'{m.group(1)}-{i:05d}-of-{m.group(2)}.gguf').read_bytes() "
                    "for i in range(1, int(m.group(2)) + 1))\n"
                    "pathlib.Path(dst).write_bytes(data)\n")
    tool.chmod(tool.stat().st_mode | stat.S_IEXEC)
    return tool


def test_local_split_file_merges_with_tool(tmp_path):
    d = tmp_path / "dl"
    first = _gguf(d / "Big-Q4_K_M-00001-of-00002.gguf", b"aaaa")
    _gguf(d / "Big-Q4_K_M-00002-of-00002.gguf", b"bbbbbb")
    tool = _fake_split(tmp_path)
    arch = tmp_path / "archive"
    r = ig.install_gguf(str(first), archive_dir=str(arch), no_create=True, gguf_split=str(tool))
    md = Path(r["model_dir"])
    assert r["merge"] == "merged"
    assert (md / "Big-Q4_K_M.gguf").read_bytes() == b"aaaabbbbbb"
    assert "FROM ./Big-Q4_K_M.gguf\n" in r["modelfile_text"]
    assert "Big-Q4_K_M.gguf" in ig.read_sums(md)
    assert ig.verify_sums(md)["ok"]
    r2 = ig.install_gguf(str(first), archive_dir=str(arch), no_create=True, gguf_split=str(tool))
    assert r2["merge"] == "already-merged"


def test_verify_detects_corruption(tmp_path, capsys):
    src = _gguf(tmp_path / "dl" / "m-Q4_K_M.gguf", b"good")
    arch = tmp_path / "archive"
    r = ig.install_gguf(str(src), archive_dir=str(arch), no_create=True)
    md = Path(r["model_dir"])
    rc = run_cli("install-gguf", src, "--archive-dir", arch, "--verify", "--json")
    assert rc == 0 and json.loads(capsys.readouterr().out)["verify"]["ok"]
    (md / "m-Q4_K_M.gguf").write_bytes(b"evil")
    rc = run_cli("install-gguf", src, "--archive-dir", arch, "--verify", "--json")
    out = json.loads(capsys.readouterr().out)
    assert rc == 1 and out["verify"]["failed"] == ["m-Q4_K_M.gguf"]


def test_in_place_when_already_in_archive(tmp_path):
    arch = tmp_path / "archive"
    md = arch / "unsloth" / "Qwen3.5-9B-GGUF"
    f = _gguf(md / "Qwen3.5-9B-Q4_K_M.gguf")
    r = ig.install_gguf(str(f), archive_dir=str(arch), no_create=True)
    assert r["in_place"] and Path(r["model_dir"]) == md
    assert r["name"] == "qwen3.5-9b:q4_k_m"


# ------------------------------------------------------------ HF install (mocked)

HF_LIST = ["Qwen3.5-9B-Q4_K_M.gguf", "Qwen3.5-9B-Q6_K.gguf", "mmproj-F16.gguf", "README.md"]


@pytest.fixture
def fake_hub(monkeypatch):
    calls = {"list": 0, "download": []}

    def fake_files(repo_id, revision):
        calls["list"] += 1
        return list(HF_LIST)

    def fake_dl(repo_id, filename, model_dir, revision):
        calls["download"].append(filename)
        p = model_dir / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(f"{repo_id}/{filename}".encode())
        return p

    monkeypatch.setattr(ig, "_hub_files", fake_files)
    monkeypatch.setattr(ig, "_hub_download", fake_dl)
    return calls


def test_hf_ref_install_no_create(tmp_path, fake_hub, capsys):
    arch = tmp_path / "archive"
    rc = run_cli("install-gguf", "hf.co/unsloth/Qwen3.5-9B-GGUF:Q4_K_M", "--archive-dir", arch,
                 "--no-create", "--json")
    out = json.loads(capsys.readouterr().out)
    md = arch / "unsloth" / "Qwen3.5-9B-GGUF"
    assert rc == 0 and out["status"] == "archived"
    assert out["name"] == "qwen3.5-9b:q4_k_m"
    assert sorted(fake_hub["download"]) == ["Qwen3.5-9B-Q4_K_M.gguf", "README.md", "mmproj-F16.gguf"]
    assert not (md / "Qwen3.5-9B-Q6_K.gguf").exists()
    mf = (md / "Modelfile").read_text()
    assert "# source: hf.co/unsloth/Qwen3.5-9B-GGUF:Q4_K_M" in mf
    assert "FROM ./Qwen3.5-9B-Q4_K_M.gguf" in mf and "FROM ./mmproj-F16.gguf" in mf
    assert "PARAMETER num_ctx 65536" in mf
    assert (md / "Modelfile.q4_k_m").exists()
    assert ig.verify_sums(md)["ok"]
    # second run: archived files pass SHA256SUMS -> no listing, no download
    before = (fake_hub["list"], len(fake_hub["download"]))
    r2 = ig.install_gguf("unsloth/Qwen3.5-9B-GGUF:Q4_K_M", archive_dir=str(arch), no_create=True)
    assert r2["network"].startswith("skipped")
    assert (fake_hub["list"], len(fake_hub["download"])) == before


def test_hf_dry_run_json_writes_nothing(tmp_path, fake_hub, capsys):
    arch = tmp_path / "archive"
    rc = run_cli("install-gguf", "https://huggingface.co/unsloth/Qwen3.5-9B-GGUF:Q6_K",
                 "--archive-dir", arch, "--dry-run", "--json")
    out = json.loads(capsys.readouterr().out)
    assert rc == 0 and out["status"] == "planned" and out["dry_run"] is True
    assert out["files"] == ["Qwen3.5-9B-Q6_K.gguf"]
    assert "PARAMETER num_ctx 65536" in out["modelfile_text"]
    assert fake_hub["download"] == []
    assert not arch.exists()


def test_hf_missing_tag_with_multiple_quants(tmp_path, fake_hub):
    with pytest.raises(ConfigError):
        ig.install_gguf("hf.co/unsloth/Qwen3.5-9B-GGUF", archive_dir=str(tmp_path), dry_run=True)


def test_ollama_create_invoked(tmp_path, fake_hub, monkeypatch):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    log = tmp_path / "ollama.log"
    fake = bindir / "ollama"
    fake.write_text(f'#!/bin/sh\necho "$@" > {log}\npwd >> {log}\n')
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bindir}:{os.environ['PATH']}")
    arch = tmp_path / "archive"
    r = ig.install_gguf("hf.co/unsloth/Qwen3.5-9B-GGUF:Q4_K_M", archive_dir=str(arch))
    assert r["status"] == "created"
    lines = log.read_text().splitlines()
    assert lines[0] == "create qwen3.5-9b:q4_k_m -f Modelfile"
    assert Path(lines[1]) == arch / "unsloth" / "Qwen3.5-9B-GGUF"


def test_ollama_missing_exit_3(tmp_path, fake_hub, monkeypatch, capsys):
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    rc = run_cli("install-gguf", "hf.co/unsloth/Qwen3.5-9B-GGUF:Q4_K_M", "--archive-dir", tmp_path / "a",
                 "--json")
    out = json.loads(capsys.readouterr().out)
    assert rc == 3 and out["ok"] is False and "ollama" in out["error"]
    assert (tmp_path / "a" / "unsloth" / "Qwen3.5-9B-GGUF" / "Modelfile").exists()


def test_bad_source_exit_2(capsys):
    rc = run_cli("install-gguf", "/nonexistent/path/model.gguf", "--json")
    assert rc == 2
    assert json.loads(capsys.readouterr().out)["ok"] is False


# ------------------------------------------------------------ no ML imports

def test_install_gguf_imports_no_ml_packages(tmp_path):
    src = _gguf(tmp_path / "dl" / "m-Q4_K_M.gguf")
    code = f'''
import sys
BLOCK = {{"torch", "transformers", "accelerate", "safetensors", "numpy"}}
class Block:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in BLOCK:
            raise ImportError("blocked: " + name)
        return None
sys.meta_path.insert(0, Block())
from kryptos import cli
rc = cli.main(["install-gguf", {str(src)!r}, "--archive-dir", {str(tmp_path / "a")!r}, "--no-create", "--json"])
loaded = sorted(m for m in sys.modules if m.split(".")[0] in BLOCK)
print("RC", rc, "LOADED", loaded)
'''
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert p.returncode == 0, p.stderr
    assert "RC 0 LOADED []" in p.stdout, p.stdout
