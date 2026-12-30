#!/usr/bin/env python3

"""
Stage receipts: what a ``crab run`` stage read, ran and wrote, so an unchanged stage is skipped.

Each stage folder gets a ``STAGE_COMPLETE.json``::

    {"stage": ..., "camera": ..., "run_id": ...,
     "argv": [...],                      # the crab command, project paths relative
     "params_sha256": ...,               # fingerprint of argv
     "inputs": {name: digest},           # files made outside the run, and upstream stages
     "code": {path: sha256},             # package modules (and frozen code) the stage runs
     "outputs": {path: digest},          # every file the stage wrote, relative to its folder
     "versions": {...}, "finished_utc": ...}

A stage is current when its receipt has the same ``params_sha256``, inputs and
code as now and every recorded output is on disk with its digest. Files up to
``FULL_HASH_MAX_BYTES`` are hashed in full; larger ones (the 11 GB source
videos) are recorded by size and modification time, which a copy or an edit
changes. An upstream stage enters as the fingerprint of its own receipt's
inputs and outputs, so a change anywhere upstream reaches every stage below.

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import datetime
import os
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional

# ----- local modules -----
from fiddler_crab import __version__
from fiddler_crab.io.receipts import atomic_json, fingerprint, load_json, sha256
from fiddler_crab.paths import PROJECT_ROOT

# ============================================================
# CONSTANTS
# ============================================================

RECEIPT = "STAGE_COMPLETE.json"
FULL_HASH_MAX_BYTES = 512 * 1024 * 1024
PACKAGE = PROJECT_ROOT / "src/fiddler_crab"
COMPARED = ("params_sha256", "inputs", "code")

# ============================================================
# DIGESTS
# ============================================================


def display(path: Path) -> str:
    """``path`` relative to the project root when inside it, else absolute."""
    assert path.is_absolute(), path
    return str(path.relative_to(PROJECT_ROOT)) if path.is_relative_to(PROJECT_ROOT) else str(path)


def file_digest(path: Path) -> str:
    """``sha256:<hex>`` for a file up to FULL_HASH_MAX_BYTES, else ``stat:<bytes>:<mtime_ns>``."""
    if not path.is_file():
        raise FileNotFoundError(f"not a file: {path}")
    st = path.stat()
    digest = f"sha256:{sha256(path)}" if st.st_size <= FULL_HASH_MAX_BYTES else f"stat:{st.st_size}:{st.st_mtime_ns}"
    assert digest.count(":") >= 1, digest
    return digest


def folder_digests(folder: Path, skip: Iterable[str] = (RECEIPT,)) -> Dict[str, str]:
    """Digest of every file under ``folder`` by relative path; symlinks are recorded, not followed."""
    assert folder.is_dir(), f"not a folder: {folder}"
    skipped = set(skip)
    out: Dict[str, str] = {}
    for top, dirs, files in os.walk(folder, followlinks=False):
        base = Path(top)
        for name in sorted(dirs):
            if (base / name).is_symlink():
                out[str((base / name).relative_to(folder))] = f"link:{os.readlink(base / name)}"
        for name in sorted(files):
            rel = str((base / name).relative_to(folder))
            if rel in skipped:
                continue
            p = base / name
            out[rel] = f"link:{os.readlink(p)}" if p.is_symlink() else file_digest(p)
    return dict(sorted(out.items()))


def code_digests(parts: Iterable[str], extra: Iterable[Path] = ()) -> Dict[str, str]:
    """sha256 of each package module under ``parts`` (paths below src/fiddler_crab) and of ``extra`` files."""
    out: Dict[str, str] = {}
    for part in parts:
        target = PACKAGE / part
        files = sorted(target.rglob("*.py")) if target.is_dir() else [target]
        assert files and all(f.is_file() for f in files), f"no code at {target}"
        out.update({display(f): sha256(f) for f in files})
    out.update({display(p): sha256(p) for p in extra})
    return dict(sorted(out.items()))


def upstream_digest(receipt: Mapping[str, object]) -> str:
    """The fingerprint an upstream stage contributes to the inputs of the stages below it."""
    assert "inputs" in receipt and "outputs" in receipt, sorted(receipt)
    return fingerprint({"inputs": receipt["inputs"], "outputs": receipt["outputs"]})

# ============================================================
# RECEIPTS
# ============================================================


def read_receipt(folder: Path) -> Optional[Dict[str, object]]:
    """The folder's receipt, or None when it has none."""
    if not (folder / RECEIPT).is_file():
        return None
    value = load_json(folder / RECEIPT, {})
    assert isinstance(value, dict), f"{folder / RECEIPT} is not a JSON object"
    return value


def is_current(receipt: Optional[Mapping[str, object]], expected: Mapping[str, object], folder: Path) -> bool:
    """True when ``receipt`` matches ``expected`` (params, inputs, code) and its outputs are intact."""
    if receipt is None or any(receipt.get(k) != expected[k] for k in COMPARED):
        return False
    outputs = receipt.get("outputs")
    assert isinstance(outputs, dict), "receipt without an outputs map"
    if not folder.is_dir():
        return False
    return folder_digests(folder) == outputs


def write_receipt(folder: Path, header: Mapping[str, object], expected: Mapping[str, object]) -> Dict[str, object]:
    """Record the stage's outputs and write its receipt; returns the receipt."""
    folder.mkdir(parents=True, exist_ok=True)
    receipt: Dict[str, object] = {**header, **{k: expected[k] for k in COMPARED},
                                  "outputs": folder_digests(folder),
                                  "versions": {"fiddler_crab": __version__},
                                  "finished_utc": datetime.datetime.now(datetime.timezone.utc)
                                  .strftime("%Y-%m-%dT%H:%M:%SZ")}
    atomic_json(folder / RECEIPT, receipt)
    assert is_current(read_receipt(folder), expected, folder), f"receipt of {folder} does not verify"
    return receipt


def expected_state(argv: List[str], inputs: Mapping[str, str], code: Mapping[str, str]) -> Dict[str, object]:
    """The parts of a receipt that decide whether a stage is current."""
    assert all(isinstance(a, str) for a in argv), argv
    return {"params_sha256": fingerprint(list(argv)), "inputs": dict(sorted(inputs.items())),
            "code": dict(sorted(code.items()))}
