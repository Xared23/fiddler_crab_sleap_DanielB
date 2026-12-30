#!/usr/bin/env python3

"""
Golden equivalence of fiddler_crab.io.schema with the pinned prediction_finalize.

``legacy/scripts/prediction_finalize.py`` is sha256-pinned and stays byte-identical;
the package carries copies of its ``NODES``, ``OBS_SCHEMA`` and
``TRACK_SCHEMA``. The original is loaded here by file path (its sibling
imports resolved from its own folder) and every copy must equal it exactly:
same names, order, types and metadata.

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import importlib.util
import sys
from types import ModuleType
from typing import Iterator

# ----- testing -----
import pytest

# ----- local modules -----
from fiddler_crab.io import schema
from fiddler_crab.paths import PROJECT_ROOT

# ============================================================
# CONSTANTS
# ============================================================

PINNED = PROJECT_ROOT / "legacy/scripts/prediction_finalize.py"
pytestmark = pytest.mark.golden

# ============================================================
# FIXTURES
# ============================================================


@pytest.fixture(scope="module")
def pinned() -> Iterator[ModuleType]:
    """The frozen ``prediction_finalize``; its sibling modules are unloaded afterwards."""
    assert PINNED.is_file(), PINNED
    before_path, before_modules = list(sys.path), set(sys.modules)
    sys.path.insert(0, str(PINNED.parent))
    try:
        spec = importlib.util.spec_from_file_location("_pinned_prediction_finalize", PINNED)
        assert spec is not None and spec.loader is not None, PINNED
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.path[:] = before_path
        for name in set(sys.modules) - before_modules:
            del sys.modules[name]
    assert sys.path == before_path

# ============================================================
# TESTS
# ============================================================


def test_nodes_match_pinned(pinned: ModuleType) -> None:
    assert schema.NODES == pinned.NODES
    assert [n.lower() for n in schema.NODES] == ["shell", "shoulder", "elbow", "claw", "arm"]


@pytest.mark.parametrize("name", ["OBS_SCHEMA", "TRACK_SCHEMA"])
def test_schema_matches_pinned(pinned: ModuleType, name: str) -> None:
    ours, theirs = getattr(schema, name), getattr(pinned, name)
    assert ours.names == theirs.names
    assert ours.equals(theirs, check_metadata=True), f"{name} differs from the pinned copy"


def test_female_obs_writes_the_shared_schema() -> None:
    from fiddler_crab.tracklets import female_obs

    assert female_obs.OBS_SCHEMA is schema.OBS_SCHEMA
    assert female_obs.NODES is schema.NODES
