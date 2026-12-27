#!/usr/bin/env python3

"""
Golden equivalence of fiddler_crab.io.receipts with the pinned pipeline_common.

``legacy/scripts/pipeline_common.py`` is sha256-pinned and stays byte-identical; the
package carries copies of its ``sha256``, ``fingerprint`` and ``atomic_json``.
Each copy must give the same digest or the same bytes on disk as the original,
which is loaded here by file path.

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import importlib.util
import json
from pathlib import Path
from types import ModuleType

# ----- testing -----
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

# ----- local modules -----
from fiddler_crab.io import receipts as rc
from fiddler_crab.paths import PROJECT_ROOT

# ============================================================
# CONSTANTS
# ============================================================

PINNED = PROJECT_ROOT / "legacy/scripts/pipeline_common.py"
pytestmark = pytest.mark.golden

# JSON values the pipeline writes: nested dicts and lists of scalars.
SCALARS = st.none() | st.booleans() | st.integers(-(2 ** 53), 2 ** 53) | \
    st.floats(allow_nan=False, allow_infinity=False) | st.text(max_size=20)
JSON = st.recursive(SCALARS, lambda inner: st.lists(inner, max_size=4) |
                    st.dictionaries(st.text(max_size=8), inner, max_size=4), max_leaves=12)

# ============================================================
# HELPERS
# ============================================================


def pinned_module() -> ModuleType:
    """The frozen ``pipeline_common``, imported from its path under a private name."""
    assert PINNED.is_file(), PINNED
    spec = importlib.util.spec_from_file_location("_pinned_pipeline_common", PINNED)
    assert spec is not None and spec.loader is not None, PINNED
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PC = pinned_module()

# ============================================================
# TESTS
# ============================================================


@settings(max_examples=40, deadline=None)
@given(data=st.binary(max_size=1 << 14))
@example(data=b"")
def test_sha256_matches_pinned(tmp_path_factory: pytest.TempPathFactory, data: bytes) -> None:
    """Same digest for any file content, including the empty file."""
    path = tmp_path_factory.mktemp("sha") / "f.bin"
    path.write_bytes(data)
    assert rc.sha256(path) == PC.sha256(path)


@settings(max_examples=100, deadline=None)
@given(value=JSON.filter(lambda v: v is not None))
@example(value={"b": 1, "a": [1.5, "x"]})
def test_fingerprint_matches_pinned(value: object) -> None:
    """Same canonical-JSON digest for any non-null JSON value."""
    assert rc.fingerprint(value) == PC.fingerprint(value)


@settings(max_examples=40, deadline=None)
@given(value=JSON.filter(lambda v: v is not None))
def test_atomic_json_bytes_match_pinned(tmp_path_factory: pytest.TempPathFactory, value: object) -> None:
    """Byte-identical files, and no temporary file left beside them."""
    out = tmp_path_factory.mktemp("json")
    rc.atomic_json(out / "new.json", value)
    PC.atomic_json(out / "old.json", value)
    assert (out / "new.json").read_bytes() == (out / "old.json").read_bytes()
    assert json.loads((out / "new.json").read_text()) == json.loads(json.dumps(value))
    assert sorted(p.name for p in out.iterdir()) == ["new.json", "old.json"]


def test_sha256_missing_file_raises_like_pinned(tmp_path: Path) -> None:
    """A missing path raises FileNotFoundError in both, so callers' handlers still apply."""
    with pytest.raises(FileNotFoundError):
        PC.sha256(tmp_path / "absent")
    with pytest.raises(FileNotFoundError):
        rc.sha256(tmp_path / "absent")
    with pytest.raises(FileNotFoundError):
        rc.sha256(tmp_path)
