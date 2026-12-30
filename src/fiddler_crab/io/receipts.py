#!/usr/bin/env python3

"""
Hashing, atomic JSON writes, and verification of committed run receipts.

Run receipts (``*COMPLETE*.json``, ``RUN_MANIFEST*.json``, ``SHA256SUMS``
files and similar) record the sha256 of the code and inputs that produced a
result. A file whose current bytes match a receipt is *pinned*: editing it
would detach the receipt from the code. ``scan`` finds every (path, sha256)
pair in the tracked receipts; ``verify`` checks the tree against the lockfile
``legacy/PINS.json``, which lists every pinned file and every recorded hash
that no longer matches (an older version of a file that was edited later).

Files that moved are resolved through ``legacy/PATHMAP.json`` (old path to
new path), so receipts written before the 2026-12 reorganization still
verify. Files that are tracked but not on disk (a sparse CI checkout) are
skipped, not failed.

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import hashlib
import json
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Dict, List, Optional, Set, Tuple

# ============================================================
# CONSTANTS
# ============================================================

HEX64 = re.compile(r"^[0-9a-f]{64}$")
HEX64_ANY = re.compile(r"(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])")
SUMS_LINE = re.compile(r"^([0-9a-f]{64})\s+\*?(.+)$")
# Absolute roots that receipts were written under (the original owner's tree
# and this checkout under both of its mount names).
KNOWN_ROOTS = (
    "/scratch/gpfs/WBIALEK/db8682/fiddler_crab_sleap/",
    "/scratch/gpfs/TORQUATO/sd2402/CRABS/fiddler_crab_sleap_DanielB/",
    "/home/sd2402/torquato-scratch-sd2402/CRABS/fiddler_crab_sleap_DanielB/",
)
LOCK_PATH = "legacy/PINS.json"
PATHMAP_PATH = "legacy/PATHMAP.json"
CHUNK = 8 * 1024 * 1024
# Content pass: tracked files up to this size are hashed and pinned when their
# hash appears anywhere in a receipt, even under another recorded name (copies
# of run scripts, configs recorded under a key that is not their path).
CONTENT_PASS_MAX_BYTES = 5 * 1024 * 1024

# ============================================================
# HASHING AND JSON
# ============================================================


def sha256(path: Path) -> str:
    """SHA-256 hex digest of a file, read in 8 MiB blocks.

    Raises FileNotFoundError for a missing path or a directory, as the pinned
    ``legacy/scripts/pipeline_common.sha256`` does (callers catch it to report a
    missing input).
    """
    if not path.is_file():
        raise FileNotFoundError(f"not a file: {path}")
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(CHUNK), b""):
            h.update(block)
    digest = h.hexdigest()
    assert HEX64.match(digest), digest
    return digest


def fingerprint(value: object) -> str:
    """SHA-256 of ``value`` as canonical JSON (sorted keys, default separators)."""
    assert value is not None, "refusing to fingerprint null"
    digest = hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
    assert HEX64.match(digest), digest
    return digest


def atomic_json(path: Path, value: object) -> None:
    """Write sorted, indented JSON through a temporary file and an atomic rename."""
    assert value is not None, "refusing to write null JSON"
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)
    assert path.is_file(), path

# ============================================================
# RECEIPT ENTRIES
# ============================================================


@dataclass(frozen=True)
class Entry:
    """One (recorded path, sha256) pair found in a receipt file."""

    path: str
    sha256: str
    receipt: str


def tracked_files(root: Path) -> Set[str]:
    """Paths in the git index (includes files a sparse checkout left off disk)."""
    assert (root / ".git").exists(), f"not a git checkout: {root}"
    out = subprocess.run(["git", "-C", str(root), "ls-files", "-z"],
                         check=True, capture_output=True).stdout
    files = {p for p in out.decode().split("\0") if p}
    assert files, "git ls-files returned nothing"
    return files


def is_receipt(path: str) -> bool:
    """True for files that may record sha256 pins: JSON and SHA256SUMS-style lists."""
    assert isinstance(path, str), path
    name = PurePosixPath(path).name
    return name.endswith(".json") or "SHA256SUMS" in name


def _walk_json(obj: object, receipt: str, out: List[Entry]) -> None:
    """Collect path/sha pairs from a parsed JSON value, iteratively (no recursion)."""
    assert receipt, "receipt path required"
    stack: List[object] = [obj]
    for _ in range(10 ** 7):
        if not stack:
            return
        node = stack.pop()
        if isinstance(node, list):
            stack.extend(node)
            continue
        if not isinstance(node, dict):
            continue
        out.extend(_pairs_in_dict(node, receipt))
        stack.extend(v for v in node.values() if isinstance(v, (dict, list)))
    raise AssertionError(f"JSON too deep or too large: {receipt}")


def _pairs_in_dict(node: Dict[str, object], receipt: str) -> List[Entry]:
    """Three layouts: {path: sha}, {path|file: ..., sha256: ...}, {x: path, x_sha256: sha}."""
    assert isinstance(node, dict), type(node)
    found: List[Entry] = []
    for key, val in node.items():
        if not (isinstance(val, str) and HEX64.match(val)):
            continue
        if "/" in key or "." in key:
            found.append(Entry(key, val, receipt))
        sibling = node.get(key[:-7]) if key.endswith("_sha256") else None
        if isinstance(sibling, str):
            found.append(Entry(sibling, val, receipt))
    path = node.get("path") or node.get("file") or node.get("relative_path")
    sha = node.get("sha256") or node.get("sha")
    if isinstance(path, str) and isinstance(sha, str) and HEX64.match(sha):
        found.append(Entry(path, sha, receipt))
    assert all(HEX64.match(e.sha256) for e in found)
    return found


def entries_in(root: Path, receipt: str) -> List[Entry]:
    """All pairs recorded in one receipt file (empty if it is not parseable JSON)."""
    path = root / receipt
    assert path.is_file(), path
    text = path.read_text(errors="replace")
    out: List[Entry] = []
    if receipt.endswith(".json"):
        try:
            _walk_json(json.loads(text), receipt, out)
        except json.JSONDecodeError:
            return []
        return out
    for line in text.splitlines():
        m = SUMS_LINE.match(line.strip())
        if m:
            out.append(Entry(m.group(2).strip(), m.group(1), receipt))
    return out


def current_path(path: str, tracked: Set[str], pathmap: Dict[str, str]) -> str:
    """Where a recorded path lives now: itself while tracked, else its PATHMAP move.

    A file can be tracked again at its old path (a branch that still imports
    it from there); it is then that file, not the frozen copy (D-033).
    """
    assert path, "empty path"
    return path if path in tracked else pathmap.get(path, path)


def resolve(entry: Entry, tracked: Set[str], pathmap: Dict[str, str]) -> Optional[str]:
    """Tracked, current path a recorded path refers to, or None if it is not in git."""
    assert entry.path, entry
    candidates: List[str] = []
    if entry.path.startswith("/"):
        candidates += [entry.path[len(r):] for r in KNOWN_ROOTS if entry.path.startswith(r)]
    else:
        parent = PurePosixPath(entry.receipt).parent
        candidates += [entry.path, str(parent / entry.path)]
    for cand in candidates:
        norm = current_path(os.path.normpath(cand), tracked, pathmap)
        if norm in tracked:
            return norm
    return None

# ============================================================
# SCAN AND VERIFY
# ============================================================


@dataclass
class Lock:
    """Lockfile content: pinned files and recorded hashes that no longer match.

    ``pinned`` maps a tracked path to its sha256 and the receipts that record
    it; ``historical`` holds (path, sha256, receipt) rows whose recorded hash
    belongs to an older version of the file.
    """

    pinned: Dict[str, Tuple[str, List[str]]] = field(default_factory=dict)
    historical: Set[Tuple[str, str, str]] = field(default_factory=set)

    def to_json(self) -> Dict[str, object]:
        """Sorted, diff-friendly JSON form."""
        pins = {p: {"sha256": sha, "receipts": sorted(rs)} for p, (sha, rs) in sorted(self.pinned.items())}
        out: Dict[str, object] = {"pinned": pins, "historical": [list(h) for h in sorted(self.historical)]}
        assert len(pins) == len(self.pinned)
        return out

    @classmethod
    def from_json(cls, value: Dict[str, object]) -> "Lock":
        """Inverse of ``to_json``."""
        assert {"pinned", "historical"} <= set(value), "malformed lockfile"
        pins = value["pinned"]
        hist = value["historical"]
        assert isinstance(pins, dict) and isinstance(hist, list), "malformed lockfile"
        return cls({p: (r["sha256"], list(r["receipts"])) for p, r in pins.items()},
                   {(h[0], h[1], h[2]) for h in hist})


def load_json(path: Path, default: object) -> object:
    """Parsed JSON file, or ``default`` if it does not exist."""
    assert default is not None, "default must not be None"
    if not path.is_file():
        return default
    value = json.loads(path.read_text())
    assert value is not None, path
    return value


def scan(root: Path, pathmap: Dict[str, str]) -> Lock:
    """Lockfile content derived from every receipt on disk."""
    tracked = tracked_files(root)
    # The lockfile is derived from the receipts, so it must not count as one:
    # it would vouch for its own pins after their real receipts are gone (D-025).
    receipts = sorted(p for p in tracked
                      if is_receipt(p) and p != LOCK_PATH and (root / p).is_file())
    assert receipts, "no receipts on disk"
    assert LOCK_PATH not in receipts
    digests: Dict[str, str] = {}
    recorded: Dict[str, Set[str]] = {}
    lock = Lock()
    for receipt in receipts:
        # Every 64-hex string counts for the content pass, whatever its key.
        for digest in HEX64_ANY.findall((root / receipt).read_text(errors="replace")):
            recorded.setdefault(digest, set()).add(receipt)
        for entry in entries_in(root, receipt):
            path = resolve(entry, tracked, pathmap)
            if path is None or not (root / path).is_file():
                continue
            if path not in digests:
                digests[path] = sha256(root / path)
            if digests[path] != entry.sha256:
                lock.historical.add((path, entry.sha256, receipt))
                continue
            sha, rs = lock.pinned.setdefault(path, (entry.sha256, []))
            if receipt not in rs:
                rs.append(receipt)
    _content_pass(root, tracked, digests, recorded, lock)
    assert all(digests[p] == sha for p, (sha, _) in lock.pinned.items())
    return lock


def _content_pass(root: Path, tracked: Set[str], digests: Dict[str, str],
                  recorded: Dict[str, Set[str]], lock: Lock) -> None:
    """Pin small tracked files whose hash a receipt records under another name."""
    assert CONTENT_PASS_MAX_BYTES > 0
    for path in sorted(tracked - set(lock.pinned)):
        full = root / path
        if is_receipt(path) or not full.is_file() or not 0 < full.stat().st_size <= CONTENT_PASS_MAX_BYTES:
            continue
        if path not in digests:
            digests[path] = sha256(full)
        if digests[path] in recorded:
            lock.pinned[path] = (digests[path], sorted(recorded[digests[path]]))
    assert all(p in tracked for p in lock.pinned)


def verify(root: Path, lock: Lock, pathmap: Dict[str, str]) -> List[str]:
    """Problems found comparing the tree with the lockfile (empty list = OK)."""
    tracked = tracked_files(root)
    assert tracked, "empty index"
    problems: List[str] = []
    for old, (sha, receipts) in sorted(lock.pinned.items()):
        path = current_path(old, tracked, pathmap)
        if path not in tracked:
            problems.append(f"pinned file no longer tracked: {old} (add it to {PATHMAP_PATH} if it moved)")
        elif (root / path).is_file() and sha256(root / path) != sha:
            problems.append(f"pinned file changed: {path} (recorded by {', '.join(receipts[:3])})")
    if not problems:
        problems += unrecorded(root, lock, pathmap)
    assert all(isinstance(p, str) for p in problems)
    return problems


def unrecorded(root: Path, lock: Lock, pathmap: Dict[str, str]) -> List[str]:
    """Receipt pairs on disk that the lockfile does not account for."""
    fresh = scan(root, pathmap)
    tracked = tracked_files(root)
    known_pins = {current_path(p, tracked, pathmap) for p in lock.pinned}
    known_hist = {(current_path(p, tracked, pathmap), sha, r) for p, sha, r in lock.historical}
    out = [f"new pin not in {LOCK_PATH}: {p} (run `crab verify --update` and commit it)"
           for p in fresh.pinned if p not in known_pins]
    out += [f"receipt hash matches no recorded state: {p} in {r}"
            for p, sha, r in sorted(fresh.historical) if (p, sha, r) not in known_hist]
    assert len(out) <= len(fresh.pinned) + len(fresh.historical)
    return out
