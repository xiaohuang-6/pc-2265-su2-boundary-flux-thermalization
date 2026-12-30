#!/usr/bin/env python3
"""Hygiene, manifest SHA-256, leak-scan, and Markdown math/header validator for PC-2265."""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from pathlib import Path

if not __debug__ or os.environ.get("PYTHONOPTIMIZE", "") not in ("", "0"):
    sys.stderr.write("REFUSED: optimization flags (-O / PYTHONOPTIMIZE) are forbidden.\n")
    sys.exit(2)

REPO = Path(__file__).resolve().parent.parent
REF_PATH = Path(os.environ.get("PC_REF_JSON", "")) if os.environ.get("PC_REF_JSON") else None

EXPECTED_HEADERS = [
    "### Problem",
    "### Which open part does this address?",
    "### Earlier submissions this builds on",
    "### Result",
    "### Claim",
    "### Checker verdict",
    "### Materials",
    "### AI trajectory",
    "### Sources used",
    "### Tools used",
    "### AI models and settings",
    "### Harness",
    "### Approximate AI working time",
    "### Tokens or cost",
    "### Contributors",
    "### Notes",
    "### Confirmation",
    "### Credit consent",
]

LEAK_PATTERNS = [
    re.compile("answer_" + "keys", re.I),
    re.compile("/global/" + "homes/"),
    re.compile("/pscratch/" + "sd/"),
    re.compile("gho_" + "[A-Za-z0-9]{10,}"),
    re.compile("ghp_" + "[A-Za-z0-9]{10,}"),
    re.compile("sk-" + "[A-Za-z0-9]{20,}"),
    re.compile("BEGIN [A-Z ]*PRIVATE " + "KEY"),
]

FORBIDDEN_EXTS = {".pdf", ".tex", ".aux", ".log"}  # note: .md allowed; log.md is .md!


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def iter_repo_files() -> list[Path]:
    out = []
    for p in sorted(REPO.rglob("*")):
        if ".git" in p.parts:
            continue
        if p.is_file():
            out.append(p)
    return out


def check_balanced_math(text: str, label: str) -> None:
    # Remove fenced code blocks and inline backticks before checking $ delimiters
    t = re.sub(r"```.*?```", "", text, flags=re.S)
    t = re.sub(r"`[^`\n]*`", "", t)
    # Count $$ pairs
    dd = t.count("$$")
    if dd % 2 != 0:
        raise AssertionError(f"{label}: unbalanced $$ count = {dd}")
    # Remove $$...$$ and escaped \$
    t2 = re.sub(r"\$\$.*?\$\$", "", t, flags=re.S)
    t2 = t2.replace(r"\$", "")
    sd = t2.count("$")
    if sd % 2 != 0:
        raise AssertionError(f"{label}: unbalanced single $ count = {sd}")
    if re.search(r">\s*```math", text):
        raise AssertionError(f"{label}: forbidden '> ```math' block")


def check_issue_body(body_path: Path) -> None:
    body = body_path.read_text()
    headers = [ln for ln in body.splitlines() if ln.startswith("### ")]
    if headers != EXPECTED_HEADERS:
        raise AssertionError(f"Header mismatch: got {len(headers)} headers:\n{headers}")
    # Zero nested ### or #### inside code/quotes or headings
    bad_h = [ln for ln in body.splitlines() if ln.startswith("#### ") or (ln.startswith("  ###") or ln.startswith("> ###"))]
    if bad_h:
        raise AssertionError(f"Nested heading(s) found: {bad_h[:3]}")
    check_balanced_math(body, str(body_path.name))
    # Byte-exact tail check for Contributors, Confirmation, Credit consent
    if REF_PATH is not None and REF_PATH.exists():
        ref_body = json.loads(REF_PATH.read_text())["body"]
        for sec in ("### Contributors", "### Confirmation", "### Credit consent"):
            def extract(txt: str, hdr: str) -> str:
                idx = txt.index(hdr)
                rest = txt[idx:]
                nxt = rest.find("\n### ", len(hdr))
                return rest if nxt == -1 else rest[:nxt + 1]
            r_sec = extract(ref_body, sec).rstrip("\n")
            b_sec = extract(body, sec).rstrip("\n")
            if b_sec != r_sec:
                raise AssertionError(f"Byte-exact tail mismatch in {sec}:\nGOT:\n{b_sec!r}\nREF:\n{r_sec!r}")
    # Check 40-char SHA if present in Materials? (checked externally after commit too)


def build_manifest() -> dict:
    files = {}
    for p in iter_repo_files():
        rel = p.relative_to(REPO).as_posix()
        if rel == "manifest.json":
            continue
        files[rel] = sha256_file(p)
    mf = {"problem": "PC-2265", "algorithm": "sha256", "count": len(files), "files": files}
    (REPO / "manifest.json").write_text(json.dumps(mf, indent=2) + "\n")
    return mf


def verify_manifest() -> int:
    mf_path = REPO / "manifest.json"
    if not mf_path.exists():
        raise AssertionError("manifest.json missing")
    mf = json.loads(mf_path.read_text())
    entries = mf["files"]
    actual = {}
    for p in iter_repo_files():
        rel = p.relative_to(REPO).as_posix()
        if rel == "manifest.json":
            continue
        actual[rel] = sha256_file(p)
    if set(actual.keys()) != set(entries.keys()):
        extra = sorted(set(actual) - set(entries))
        miss = sorted(set(entries) - set(actual))
        raise AssertionError(f"Manifest file set mismatch: extra={extra}, missing={miss}")
    for rel, h in entries.items():
        if actual[rel] != h:
            raise AssertionError(f"Manifest SHA-256 mismatch on {rel}")
    return len(entries)


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "check"
    issue_arg = sys.argv[2] if len(sys.argv) > 2 else None

    if mode == "build-manifest":
        mf = build_manifest()
        print(f"MANIFEST BUILT: {mf['count']} files")
        return

    # PYC count
    pyc = [p for p in REPO.rglob("*.pyc") if ".git" not in p.parts]
    pycache = [p for p in REPO.rglob("__pycache__") if ".git" not in p.parts]
    pyc_count = len(pyc) + len(pycache)

    # Forbidden redistributed PDFs/.tex
    bad_ext = [str(p.relative_to(REPO)) for p in iter_repo_files() if p.suffix.lower() in FORBIDDEN_EXTS]

    # Leak scan across tracked text files
    leak_hits = 0
    for p in iter_repo_files():
        if p.suffix.lower() in {".py", ".cpp", ".sh", ".md", ".json", ".jsonl", ".txt"}:
            txt = p.read_text(errors="replace")
            for pat in LEAK_PATTERNS:
                if pat.search(txt):
                    print(f"LEAK HIT in {p.relative_to(REPO)}: {pat.pattern}")
                    leak_hits += 1

    # Balanced math on README.md, proof.md, log.md
    for md in ("README.md", "proof.md", "log.md"):
        mp = REPO / md
        if mp.exists():
            check_balanced_math(mp.read_text(), md)

    n_mf = verify_manifest()
    if issue_arg:
        check_issue_body(Path(issue_arg))
        print(f"ISSUE_BODY_OK=PASS ({issue_arg})")

    print(f"PYC_COUNT={pyc_count}")
    print(f"LEAK_HITS={leak_hits}")
    print(f"FORBIDDEN_FILES={len(bad_ext)}")
    print(f"MANIFEST_OK={n_mf}")
    if pyc_count != 0 or leak_hits != 0 or bad_ext:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
