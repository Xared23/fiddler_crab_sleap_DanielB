#!/usr/bin/env python3

"""
Tests for tools/check_hygiene.py.

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import subprocess
from pathlib import Path
from typing import Dict

# ----- testing -----
from hypothesis import given
from hypothesis import strategies as st

# ----- local modules -----
import check_hygiene as hy

# ============================================================
# HELPERS
# ============================================================


def repo(root: Path, files: Dict[str, str], ignore: str = "") -> Path:
    """Git repository with ``files`` added and an optional .gitignore."""
    root.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    if ignore:
        (root / ".gitignore").write_text(ignore)
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    subprocess.run(["git", "-C", str(root), "add", "-A"], check=True)
    return root

# ============================================================
# TESTS
# ============================================================


@given(name=st.from_regex(r"[a-z]{1,6}(/[a-z]{1,6}){0,3}\.py", fullmatch=True))
def test_double_star_glob_spans_folders(name: str) -> None:
    """``legacy/**`` matches any depth below legacy/, and nothing outside it."""
    assert hy.matches(f"legacy/{name}", ["legacy/**"])
    assert not hy.matches(f"src/{name}", ["legacy/**"])


def test_links_tracked_ignored_allowed_and_broken(tmp_path: Path) -> None:
    """Tracked targets, ignored data and allowed paths pass; the rest are broken."""
    md = ("[a](../sub/a.txt) [d](../logs/run.json) [x](../missing.txt) [w](https://x.org) [s](#top) "
          "[k](../keep/c.json)")
    root = repo(tmp_path / "r", {"docs/README.md": md, "sub/a.txt": "a"},
                ignore="logs/\n")
    out = hy.check_links(root, hy.tracked(root), {"link_allow": ["keep/*"]})
    assert out == ["broken link in docs/README.md: missing.txt"]


def test_links_inside_code_fences_are_ignored(tmp_path: Path) -> None:
    """Example links in fenced code blocks are not checked."""
    root = repo(tmp_path / "r", {"README.md": "```\n[x](nowhere.md)\n```\n"})
    assert hy.check_links(root, hy.tracked(root), {}) == []


def test_foreign_root_only_in_runnable_unallowed_files(tmp_path: Path) -> None:
    """The owner's root fails in a job script, not in docs or allowed folders."""
    line = f"cd {hy.FOREIGN_ROOT}/fiddler_crab_sleap\n"
    root = repo(tmp_path / "r", {"jobs/a.sh": line, "docs/n.md": line, "legacy/b.sh": line})
    out = hy.check_foreign_roots(root, hy.tracked(root), {"foreign_root_allow": ["legacy/**"]})
    assert out == [f"hard-coded {hy.FOREIGN_ROOT} in jobs/a.sh"]


def test_large_added_file_fails_unless_allowed(tmp_path: Path) -> None:
    """Files added since the base over the limit fail unless a glob allows them."""
    root = repo(tmp_path / "r", {"a.txt": "a"})
    git = ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "commit", "-qm", "base"], check=True)
    subprocess.run([*git, "tag", "base"], check=True)
    (root / "big.bin").write_bytes(b"x" * 2000)
    (root / "tests/fixtures").mkdir(parents=True)
    (root / "tests/fixtures/f.bin").write_bytes(b"x" * 2000)
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "-qm", "add"], check=True)
    cfg = {"max_added_bytes": 1000, "large_file_allow": ["tests/fixtures/**"]}
    out = hy.check_large_files(root, "base", cfg)
    assert len(out) == 1 and out[0].startswith("large file added: big.bin")
