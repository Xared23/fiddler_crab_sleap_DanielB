#!/usr/bin/env python3

"""
Repository hygiene checks run in CI (and by hand before a PR).

Three checks, each configured under ``[tool.crab.hygiene]`` in pyproject.toml:

1. **Large files.** Files added since ``--base`` (the PR's target branch)
   larger than ``max_added_bytes`` fail unless they match ``large_file_allow``.
   Outputs belong on /scratch with a manifest (docs/DATA.md), not in git.
2. **Markdown links.** Every relative link in a tracked ``.md`` file must
   reach a tracked file or folder, or a git-ignored data path (a pointer to
   outputs that live on Della), or match ``link_allow``. Anything else is a
   broken link.
3. **Foreign roots.** Runnable files (``.py .sh .slurm .yaml .yml``) must not
   hard-code the original owner's project root, outside ``foreign_root_allow``
   (frozen legacy code, run receipts and provenance copies).

Exit status is the number of failed checks.

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import argparse
import fnmatch
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path, PurePosixPath
from typing import Dict, List, Sequence, Set

# ============================================================
# CONSTANTS
# ============================================================

LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
FENCE = re.compile(r"```.*?```", re.S)
RUNNABLE = (".py", ".sh", ".slurm", ".yaml", ".yml")
FOREIGN_ROOT = "/scratch/gpfs/WBIALEK/db8682"

# ============================================================
# GIT HELPERS
# ============================================================


def git(root: Path, *args: str) -> str:
    """Stdout of a git command run in ``root``."""
    assert args, "git needs arguments"
    out = subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True).stdout
    assert isinstance(out, str)
    return out


def tracked(root: Path) -> Set[str]:
    """Tracked paths (the index, so a sparse checkout still sees every file)."""
    files = {p for p in git(root, "ls-files", "-z").split("\0") if p}
    assert files, "empty index"
    return files


def ignored(root: Path, paths: Sequence[str]) -> Set[str]:
    """Subset of ``paths`` that git ignores."""
    assert all(not p.startswith("/") for p in paths), paths
    if not paths:
        return set()
    proc = subprocess.run(["git", "-C", str(root), "check-ignore", "--no-index", "--stdin", "-z"],
                          input="\0".join(paths), capture_output=True, text=True)
    assert proc.returncode in (0, 1), proc.stderr
    return {p for p in proc.stdout.split("\0") if p}


def matches(path: str, globs: Sequence[str]) -> bool:
    """True if ``path`` matches any shell-style glob (``**`` spans folders)."""
    assert isinstance(path, str), path
    return any(fnmatch.fnmatch(path, g) for g in globs)

# ============================================================
# CHECKS
# ============================================================


def check_large_files(root: Path, base: str, cfg: Dict[str, object]) -> List[str]:
    """Files added since ``base`` that exceed the size limit and are not allowed."""
    limit = int(cfg.get("max_added_bytes", 1_000_000))  # type: ignore[call-overload]
    allow = list(cfg.get("large_file_allow", []))  # type: ignore[call-overload]
    assert limit > 0, limit
    added = git(root, "diff", "--name-only", "--diff-filter=A", f"{base}...HEAD").split()
    out = []
    for path in added:
        full = root / path
        if full.is_file() and full.stat().st_size > limit and not matches(path, allow):
            out.append(f"large file added: {path} ({full.stat().st_size / 1e6:.1f} MB > {limit / 1e6:.1f} MB)")
    return out


def check_links(root: Path, files: Set[str], cfg: Dict[str, object]) -> List[str]:
    """Relative Markdown links that reach neither a tracked path nor ignored data."""
    assert files, "no tracked files"
    allow = list(cfg.get("link_allow", []))  # type: ignore[call-overload]
    folders = {str(p) for f in files for p in PurePosixPath(f).parents}
    pending: Dict[str, List[str]] = {}
    for md in sorted(f for f in files if f.endswith(".md") and "/source/" not in f):
        if not (root / md).is_file():
            continue
        text = FENCE.sub("", (root / md).read_text(errors="replace"))
        for m in LINK.finditer(text):
            url = m.group(1).split("#")[0]
            if not url or re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", url):
                continue
            target = os.path.normpath(str(PurePosixPath(md).parent / url))
            if target not in files and target not in folders:
                pending.setdefault(target, []).append(md)
    escaped = [t for t in pending if t.startswith("..")]
    data = ignored(root, [t for t in pending if not t.startswith("..")])
    out = [f"broken link in {pending[t][0]}: {t}" for t in sorted(pending)
           if t not in data and not matches(t, allow)]
    assert len(out) >= len(escaped)
    return out


def check_foreign_roots(root: Path, files: Set[str], cfg: Dict[str, object]) -> List[str]:
    """Runnable files that hard-code the original owner's project root."""
    allow = list(cfg.get("foreign_root_allow", []))  # type: ignore[call-overload]
    assert FOREIGN_ROOT.startswith("/"), FOREIGN_ROOT
    out = []
    for path in sorted(files):
        if not path.endswith(RUNNABLE) or matches(path, allow) or not (root / path).is_file():
            continue
        if FOREIGN_ROOT in (root / path).read_text(errors="replace"):
            out.append(f"hard-coded {FOREIGN_ROOT} in {path}")
    return out


def load_config(root: Path) -> Dict[str, object]:
    """The ``[tool.crab.hygiene]`` table of pyproject.toml."""
    data = tomllib.loads((root / "pyproject.toml").read_text())
    cfg = data.get("tool", {}).get("crab", {}).get("hygiene", {})
    assert isinstance(cfg, dict), "tool.crab.hygiene must be a table"
    return cfg

# ============================================================
# __main__
# ============================================================


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Repository hygiene checks.")

    # ----- optional -----
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--base", default="origin/sam", help="branch or commit the PR targets")
    parser.add_argument("--skip-large", action="store_true", help="skip the large-file check (no base)")

    args = parser.parse_args()

    # =========================================================
    # RUN CHECKS
    # =========================================================
    root = args.root.resolve()
    cfg = load_config(root)
    files = tracked(root)
    results = {"links": check_links(root, files, cfg), "foreign roots": check_foreign_roots(root, files, cfg)}
    if not args.skip_large:
        results["large files"] = check_large_files(root, args.base, cfg)
    for name, problems in results.items():
        for line in problems:
            print(f"FAIL [{name}] {line}", flush=True)
        print(f"{name}: {'OK' if not problems else f'{len(problems)} problems'}", flush=True)
    sys.exit(sum(1 for p in results.values() if p))
