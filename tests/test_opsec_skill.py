import re
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN = [
    r"stefan", r"testa", r"cthugha", r"glaux", r"\botus\b", r"athena", r"nyarlathotep",
    r"yog-sothoth", r"/home/(?!<user>|\$|\.\.\.)[a-z0-9_-]+", r"\b(?:10|192\.168|172\.(?:1[6-9]|2\d|301))\.\d+\.\d+",
    r"tailnet-ip", r"[a-z0-9._%+-]+@(?!example)[a-z0-9.-]+\.[a-z]{2,}",
]
ALLOWED_EMAILS = {"bubo.the.wise@gmail.com"}


def repo_files():
    out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=ROOT,
                         capture_output=True, text=True).stdout.split()
    return [ROOT / f for f in out if (ROOT / f).is_file()]


def test_opsec_scan():
    hits = []
    for f in repo_files():
        if f.name == "test_opsec_skill.py":
            continue
        text = f.read_text(errors="ignore")
        for pat in FORBIDDEN:
            for m in re.finditer(pat, text, re.IGNORECASE):
                if m.group(0).lower() in ALLOWED_EMAILS:
                    continue
                hits.append(f"{f.relative_to(ROOT)}: {m.group(0)}")
    assert not hits, hits


def test_bubo_hostname_not_used():
    for f in repo_files():
        if f.name == "test_opsec_skill.py":
            continue
        if f.suffix in (".py", ".md", ".yaml", ".sh", ".toml"):
            text = f.read_text(errors="ignore")
            for m in re.finditer(r"bubo", text, re.IGNORECASE):
                ctx = text[m.start():m.start() + 16].lower()
                assert ctx.startswith("bubothewise") or ctx.startswith("bubo.the.wise@"), f"{f}: {text[max(0, m.start()-20):m.end()+20]}"


def test_skill_frontmatter():
    text = (ROOT / "hermes/skills/kryptos-abliterator/SKILL.md").read_text()
    assert text.startswith("---\n")
    fm = yaml.safe_load(text.split("---", 2)[1])
    assert fm["name"] == "kryptos-abliterator"
    assert fm["description"]
    for cmd in ("kryptos doctor --json", "kryptos plan", "kryptos search", "kryptos pull",
                "kryptos verify", "--from-stage"):
        assert cmd in text
    assert "Polygraph" in text


def test_license_mit():
    text = (ROOT / "LICENSE").read_text()
    assert "MIT License" in text and "Copyright (c) 2026 BuboTheWise" in text
