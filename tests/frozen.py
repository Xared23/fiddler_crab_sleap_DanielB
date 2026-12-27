#!/usr/bin/env python3

"""
Load a frozen ``legacy/scripts`` module by file path, for golden-equivalence tests.

The frozen scripts import their siblings by bare name (``from body_first_tracklets
import ...``), so ``legacy/scripts`` goes on ``sys.path`` while the module and
its imports load. Both ``sys.path`` and ``sys.modules`` are put back afterwards,
so no frozen sibling shadows a package module in later tests.

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import contextlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Iterator

# ----- local modules -----
from fiddler_crab.paths import PROJECT_ROOT

# ============================================================
# CONSTANTS
# ============================================================

LEGACY_SCRIPTS: Path = PROJECT_ROOT / "legacy/scripts"

# ============================================================
# LOADER
# ============================================================


@contextlib.contextmanager
def frozen_module(relative: str) -> Iterator[ModuleType]:
    """The module at ``legacy/scripts/<relative>``, importable only inside the block."""
    path = LEGACY_SCRIPTS / relative
    assert path.is_file(), path
    before_path, before_modules = list(sys.path), set(sys.modules)
    sys.path.insert(0, str(LEGACY_SCRIPTS))
    try:
        name = "_frozen_" + relative.replace("/", "_").removesuffix(".py")
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec is not None and spec.loader is not None, path
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module          # dataclasses look their module up here
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.path[:] = before_path
        for added in set(sys.modules) - before_modules:
            del sys.modules[added]
    assert sys.path == before_path
