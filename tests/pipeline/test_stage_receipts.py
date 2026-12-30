#!/usr/bin/env python3

"""
Tests for fiddler_crab.pipeline.receipts (stage receipts and digests).

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import os
from pathlib import Path
from typing import Dict

# ----- testing -----
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

# ----- local modules -----
from fiddler_crab.io.receipts import sha256
from fiddler_crab.pipeline import receipts as rc

# ============================================================
# HELPERS
# ============================================================


def stage_folder(tmp_path: Path) -> Path:
    """A folder with two outputs, one in a subfolder, and a symlink."""
    folder = tmp_path / "stage"
    (folder / "sub").mkdir(parents=True)
    (folder / "a.txt").write_text("a")
    (folder / "sub/b.bin").write_bytes(b"\0\1")
    os.symlink(tmp_path, folder / "link")
    return folder

# ============================================================
# DIGESTS
# ============================================================


def test_file_digest_hashes_small_files_and_stats_big_ones(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    f = tmp_path / "f"
    f.write_bytes(b"x" * 10)
    assert rc.file_digest(f) == f"sha256:{sha256(f)}"
    monkeypatch.setattr(rc, "FULL_HASH_MAX_BYTES", 5)
    st_ = f.stat()
    assert rc.file_digest(f) == f"stat:10:{st_.st_mtime_ns}"
    with pytest.raises(FileNotFoundError):
        rc.file_digest(tmp_path / "missing")


def test_folder_digests_record_links_and_skip_the_receipt(tmp_path: Path) -> None:
    folder = stage_folder(tmp_path)
    (folder / rc.RECEIPT).write_text("{}")
    digests = rc.folder_digests(folder)
    assert sorted(digests) == ["a.txt", "link", "sub/b.bin"]
    assert digests["link"] == f"link:{tmp_path}"


@settings(max_examples=30, deadline=None)
@given(argv=st.lists(st.text(max_size=8), max_size=5), inputs=st.dictionaries(st.text(max_size=8),
                                                                              st.text(max_size=8), max_size=4))
def test_expected_state_is_order_free_and_sensitive_to_argv(argv: list, inputs: Dict[str, str]) -> None:
    a = rc.expected_state(argv, inputs, {"c": "1"})
    b = rc.expected_state(list(argv), dict(reversed(list(inputs.items()))), {"c": "1"})
    assert a == b
    assert rc.expected_state([*argv, "--x"], inputs, {"c": "1"})["params_sha256"] != a["params_sha256"]


def test_code_digests_cover_package_parts_and_extra_files(tmp_path: Path) -> None:
    extra = tmp_path / "pilot.py"
    extra.write_text("x = 1\n")
    code = rc.code_digests(["vlm", "pipeline/receipts.py"], [extra])
    assert "src/fiddler_crab/vlm/agreement.py" in code and "src/fiddler_crab/pipeline/receipts.py" in code
    assert code[str(extra)] == sha256(extra)
    with pytest.raises(AssertionError):
        rc.code_digests(["no_such_module.py"])

# ============================================================
# RECEIPTS
# ============================================================


def test_receipt_is_current_until_anything_changes(tmp_path: Path) -> None:
    folder = stage_folder(tmp_path)
    expected = rc.expected_state(["tracklets", "male"], {"in": "sha256:1"}, {"m.py": "2"})
    assert rc.read_receipt(folder) is None
    receipt = rc.write_receipt(folder, {"stage": "s"}, expected)
    assert receipt["outputs"] == rc.read_receipt(folder)["outputs"]  # type: ignore[index]
    assert rc.is_current(rc.read_receipt(folder), expected, folder)
    for other in (rc.expected_state(["tracklets"], {"in": "sha256:1"}, {"m.py": "2"}),
                  rc.expected_state(["tracklets", "male"], {"in": "sha256:9"}, {"m.py": "2"}),
                  rc.expected_state(["tracklets", "male"], {"in": "sha256:1"}, {"m.py": "3"})):
        assert not rc.is_current(rc.read_receipt(folder), other, folder)
    (folder / "a.txt").write_text("edited")
    assert not rc.is_current(rc.read_receipt(folder), expected, folder)


def test_upstream_digest_follows_inputs_and_outputs() -> None:
    a = rc.upstream_digest({"inputs": {"x": "1"}, "outputs": {"o": "2"}, "finished_utc": "t1"})
    assert a == rc.upstream_digest({"inputs": {"x": "1"}, "outputs": {"o": "2"}, "finished_utc": "t2"})
    assert a != rc.upstream_digest({"inputs": {"x": "1"}, "outputs": {"o": "3"}})
