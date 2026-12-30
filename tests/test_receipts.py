#!/usr/bin/env python3

"""
Tests for fiddler_crab.io.receipts and the ``crab verify`` command.

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Dict

# ----- testing -----
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

# ----- local modules -----
from fiddler_crab import cli
from fiddler_crab.io import receipts as rc

# ============================================================
# HELPERS
# ============================================================

HEXCHARS = "0123456789abcdef"
SHA = st.text(alphabet=HEXCHARS, min_size=64, max_size=64)


def git_repo(root: Path, files: Dict[str, bytes]) -> Path:
    """A git repository at ``root`` with ``files`` committed (plus a pyproject.toml)."""
    root.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    files = {"pyproject.toml": b"[project]\nname='x'\n", **files}
    for rel, data in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(data)
    subprocess.run(["git", "-C", str(root), "add", "-A"], check=True)
    return root


def digest(data: bytes) -> str:
    """Reference sha256 of bytes."""
    return hashlib.sha256(data).hexdigest()

# ============================================================
# HASHING AND JSON
# ============================================================


@settings(max_examples=50, deadline=None)
@given(data=st.binary(max_size=4096))
def test_sha256_matches_hashlib(tmp_path_factory: pytest.TempPathFactory, data: bytes) -> None:
    """File hashing equals hashlib on the same bytes, for any content."""
    path = tmp_path_factory.mktemp("h") / "f.bin"
    path.write_bytes(data)
    assert rc.sha256(path) == digest(data)


@settings(max_examples=50, deadline=None)
@given(value=st.dictionaries(st.text(max_size=8), st.integers() | st.text(max_size=8), max_size=8))
def test_atomic_json_round_trip(tmp_path_factory: pytest.TempPathFactory, value: dict) -> None:
    """atomic_json writes exactly the value and leaves no temporary files."""
    folder = tmp_path_factory.mktemp("j")
    rc.atomic_json(folder / "out.json", value)
    assert json.loads((folder / "out.json").read_text()) == value
    assert [p.name for p in folder.iterdir()] == ["out.json"]

# ============================================================
# PARSING RECEIPTS
# ============================================================


@given(sha=SHA, name=st.from_regex(r"[a-z]{1,8}/[a-z]{1,8}\.py", fullmatch=True))
def test_three_json_layouts_are_found(sha: str, name: str) -> None:
    """{path: sha}, {path, sha256} and {x, x_sha256} all yield the same pair."""
    for node in ({name: sha}, {"path": name, "sha256": sha}, {"script": name, "script_sha256": sha}):
        out: list = []
        rc._walk_json({"nested": [node]}, "r.json", out)
        assert rc.Entry(name, sha, "r.json") in out


def test_non_hash_values_are_ignored() -> None:
    """Short or non-hex strings next to path-like keys are not pairs."""
    out: list = []
    rc._walk_json({"a/b.py": "abc", "c.py": "g" * 64, "n": 3}, "r.json", out)
    assert out == []


def test_sha256sums_lines(tmp_path: Path) -> None:
    """SHA256SUMS lines (text and binary mode) are parsed; other lines are skipped."""
    a, b = "a" * 64, "b" * 64
    (tmp_path / "SHA256SUMS").write_text(f"{a}  x/one.txt\n{b} *two.bin\n# comment\n")
    got = rc.entries_in(tmp_path, "SHA256SUMS")
    assert got == [rc.Entry("x/one.txt", a, "SHA256SUMS"), rc.Entry("two.bin", b, "SHA256SUMS")]


def test_broken_json_receipt_yields_nothing(tmp_path: Path) -> None:
    """A receipt that is not valid JSON is skipped, not fatal."""
    (tmp_path / "bad.json").write_text("{not json")
    assert rc.entries_in(tmp_path, "bad.json") == []


def test_resolve_roots_receipt_relative_and_pathmap() -> None:
    """Absolute known roots, receipt-relative paths and moved paths all resolve."""
    tracked = {"scripts/a.py", "checks/run/x.csv", "legacy/scripts/b.py"}
    sha = "0" * 64
    assert rc.resolve(rc.Entry(rc.KNOWN_ROOTS[0] + "scripts/a.py", sha, "r.json"), tracked, {}) == "scripts/a.py"
    assert rc.resolve(rc.Entry("x.csv", sha, "checks/run/R.json"), tracked, {}) == "checks/run/x.csv"
    moved = {"scripts/b.py": "legacy/scripts/b.py"}
    assert rc.resolve(rc.Entry("scripts/b.py", sha, "r.json"), tracked, moved) == "legacy/scripts/b.py"
    assert rc.resolve(rc.Entry("/elsewhere/a.py", sha, "r.json"), tracked, {}) is None

# ============================================================
# SCAN AND VERIFY ON A REAL GIT CHECKOUT
# ============================================================


def make_project(tmp_path: Path) -> Path:
    """Repo with one pinned script, one historical hash and one renamed copy."""
    code = b"print('v1')\n"
    receipt = {"code_sha256": {"scripts/run.py": digest(code)},
               "old": {"path": "scripts/run.py", "sha256": "f" * 64},
               "copy_sha": digest(b"copied bytes\n")}
    return git_repo(tmp_path / "proj", {"scripts/run.py": code,
                                        "runs/a/COMPLETE.json": json.dumps(receipt).encode(),
                                        "runs/a/source/run_copy.py": b"copied bytes\n"})


def test_scan_finds_pins_history_and_copies(tmp_path: Path) -> None:
    """Direct pins, stale hashes and renamed copies are classified correctly."""
    root = make_project(tmp_path)
    lock = rc.scan(root, {})
    assert set(lock.pinned) == {"scripts/run.py", "runs/a/source/run_copy.py"}
    assert lock.historical == {("scripts/run.py", "f" * 64, "runs/a/COMPLETE.json")}
    assert rc.Lock.from_json(lock.to_json()) == lock


def test_verify_detects_edit_and_accepts_mapped_move(tmp_path: Path) -> None:
    """Editing a pinned file fails; moving it with a PATHMAP entry passes."""
    root = make_project(tmp_path)
    lock = rc.scan(root, {})
    assert rc.verify(root, lock, {}) == []
    (root / "scripts/run.py").write_text("print('v2')\n")
    assert any("pinned file changed" in p for p in rc.verify(root, lock, {}))
    (root / "scripts/run.py").write_text("print('v1')\n")
    (root / "legacy").mkdir()
    subprocess.run(["git", "-C", str(root), "mv", "scripts/run.py", "legacy/run.py"], check=True)
    assert any("no longer tracked" in p for p in rc.verify(root, lock, {}))
    assert rc.verify(root, lock, {"scripts/run.py": "legacy/run.py"}) == []


def test_verify_flags_unrecorded_new_pin(tmp_path: Path) -> None:
    """A new receipt pinning a file must come with an updated lockfile."""
    root = make_project(tmp_path)
    lock = rc.scan(root, {})
    (root / "new.py").write_text("x = 1\n")
    (root / "runs/b").mkdir()
    (root / "runs/b/COMPLETE.json").write_text(json.dumps({"new.py": rc.sha256(root / "new.py")}))
    subprocess.run(["git", "-C", str(root), "add", "-A"], check=True)
    problems = rc.verify(root, lock, {})
    assert problems and all("new pin" in p for p in problems)


def test_sparse_checkout_absent_file_is_skipped(tmp_path: Path) -> None:
    """A pinned file that is tracked but not on disk is not a failure."""
    root = make_project(tmp_path)
    lock = rc.scan(root, {})
    (root / "runs/a/source/run_copy.py").unlink()
    assert rc.verify(root, lock, {}) == []


def test_cli_update_then_verify(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """`crab verify --update` writes the lockfile; `crab verify` then passes, and fails after an edit."""
    root = make_project(tmp_path)
    assert cli.main(["verify", "--update", "--root", str(root)]) == 0
    assert (root / rc.LOCK_PATH).is_file()
    assert cli.main(["verify", "--root", str(root)]) == 0
    (root / "scripts/run.py").write_text("changed\n")
    assert cli.main(["verify", "--root", str(root)]) == 1
    assert "pinned file changed" in capsys.readouterr().err


def test_repository_lockfile_is_current() -> None:
    """The committed legacy/PINS.json verifies against this checkout."""
    root = cli.find_root(Path(__file__).resolve())
    lock = rc.Lock.from_json(json.loads((root / rc.LOCK_PATH).read_text()))
    pathmap = rc.load_json(root / rc.PATHMAP_PATH, {})
    assert isinstance(pathmap, dict)
    assert rc.verify(root, lock, pathmap) == []


def commit_lock(root: Path, lock: rc.Lock) -> None:
    """Write ``lock`` as the project's lockfile and stage it, as a commit would."""
    rc.atomic_json(root / rc.LOCK_PATH, lock.to_json())
    subprocess.run(["git", "-C", str(root), "add", "-A"], check=True)
    assert (root / rc.LOCK_PATH).is_file()


def test_regression_D025_scan_ignores_its_own_lockfile(tmp_path: Path) -> None:
    """A committed lockfile is not a receipt: rescanning gives the same lock (idempotent)."""
    root = make_project(tmp_path)
    first = rc.scan(root, {})
    commit_lock(root, first)
    again = rc.scan(root, {})
    assert again == first
    assert all(rc.LOCK_PATH not in rs for _, rs in again.pinned.values())


def test_regression_D025_pin_lapses_when_its_receipt_goes(tmp_path: Path) -> None:
    """Deleting the only receipt of a pin removes the pin; the lockfile cannot keep it alive."""
    root = make_project(tmp_path)
    commit_lock(root, rc.scan(root, {}))
    subprocess.run(["git", "-C", str(root), "rm", "-q", "-f", "runs/a/COMPLETE.json"], check=True)
    (root / "runs/b").mkdir()
    (root / "runs/b/COMPLETE.json").write_text(json.dumps({"other.txt": "0" * 64}))
    subprocess.run(["git", "-C", str(root), "add", "-A"], check=True)
    lock = rc.scan(root, {})
    assert "scripts/run.py" not in lock.pinned
    assert lock.historical == set()


@settings(max_examples=10, deadline=None)
@given(frozen=st.binary(min_size=1, max_size=64))
@example(frozen=b"print('v1')\n")          # restored copy identical to the frozen one
@example(frozen=b"print('portable')\n")    # frozen copy edited before it was frozen
def test_regression_D033_file_restored_at_its_old_path_verifies(
        tmp_path_factory: pytest.TempPathFactory, frozen: bytes) -> None:
    """A file tracked again at a PATHMAP old path is checked at that path, so scan then verify passes."""
    root = make_project(tmp_path_factory.mktemp("d033"))
    (root / "legacy").mkdir()
    subprocess.run(["git", "-C", str(root), "mv", "scripts/run.py", "legacy/run.py"], check=True)
    (root / "legacy/run.py").write_bytes(frozen)
    (root / "scripts/run.py").write_bytes(b"print('v1')\n")
    subprocess.run(["git", "-C", str(root), "add", "-A"], check=True)
    pathmap = {"scripts/run.py": "legacy/run.py"}
    lock = rc.scan(root, pathmap)
    assert lock.pinned["scripts/run.py"][0] == digest(b"print('v1')\n")
    assert rc.verify(root, lock, pathmap) == []
