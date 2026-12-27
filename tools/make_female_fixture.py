#!/usr/bin/env python3

"""
Cut a small female pilot folder for tests from a full v008 pilot output.

The female tools read a pilot folder (``tracks.csv``, ``track_points.csv.gz``,
``predict_chunks/*.npz``). This keeps one chunk-aligned frame window of it, so
tests and the CI golden job can run the female path without the 300 MB
original:

- ``track_points.csv.gz``: every point (any kind) whose frame is in the
  window, copied as text lines, so floats parse exactly as in the original;
- ``tracks.csv``: the rows of the tracks that have a point in the window,
  also copied verbatim (their summary columns describe the whole track);
- ``predict_chunks``: the chunks that cover the window, every array kept
  bit for bit, re-saved compressed;
- ``SOURCE.json``: the window, the sha256 of every source file used (keyed by
  repository path) and of every file written (keyed by path in the slice), so
  ``crab verify`` pins the slice and the tracked sources it was cut from.

Output bytes are reproducible: gzip and zip entries carry fixed timestamps and
no file names.

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import argparse
import gzip
import hashlib
import io
import json
import zipfile
from pathlib import Path
from typing import Dict, List, Set

# ----- numerics -----
import numpy as np

# ============================================================
# CONSTANTS
# ============================================================

CHUNK = 40                              # frames per pilot prediction chunk
ZIP_TIME = (1980, 1, 1, 0, 0, 0)        # earliest zip timestamp: reproducible archives

# ============================================================
# HELPERS
# ============================================================


def sha256(path: Path) -> str:
    """Hex sha256 of a file's bytes."""
    assert path.is_file(), path
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def same_bits(a: np.ndarray, b: np.ndarray) -> bool:
    """True when two arrays have the same dtype, shape and bytes (NaN equals itself)."""
    assert isinstance(a, np.ndarray) and isinstance(b, np.ndarray), (type(a), type(b))
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def cut_points(src: Path, dst: Path, f0: int, f1: int) -> Set[int]:
    """Copy the point lines with frame in ``[f0, f1)``; return the tracks they belong to."""
    assert f1 > f0 >= 0, (f0, f1)
    tracks: Set[int] = set()
    with gzip.open(src, "rt") as fin, dst.open("wb") as raw:
        with gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as fout:
            header = fin.readline()
            assert header.startswith("track,frame,"), header
            fout.write(header.encode())
            for line in fin:
                track, frame = line.split(",", 2)[:2]
                if f0 <= int(frame) < f1:
                    tracks.add(int(track))
                    fout.write(line.encode())
    assert tracks, f"no points in [{f0}, {f1})"
    return tracks


def cut_tracks(src: Path, dst: Path, keep: Set[int]) -> int:
    """Copy the header and the rows of the kept tracks; return the row count."""
    lines = src.read_text().splitlines(keepends=True)
    assert lines[0].startswith("track,"), lines[0]
    rows = [line for line in lines[1:] if int(line.split(",", 1)[0]) in keep]
    assert len(rows) == len(keep), (len(rows), len(keep))
    dst.write_text("".join([lines[0], *rows]))
    return len(rows)


def copy_chunk(src: Path, dst: Path) -> None:
    """Re-save one chunk compressed, with every array unchanged and fixed timestamps."""
    with np.load(src) as z:
        arrays: Dict[str, np.ndarray] = {k: z[k] for k in z.files}
    with zipfile.ZipFile(dst, "w", compression=zipfile.ZIP_DEFLATED) as out:
        for name, value in arrays.items():
            buf = io.BytesIO()
            np.lib.format.write_array(buf, np.asanyarray(value), allow_pickle=False)
            out.writestr(zipfile.ZipInfo(f"{name}.npy", date_time=ZIP_TIME), buf.getvalue(),
                         compress_type=zipfile.ZIP_DEFLATED)
    with np.load(dst) as back:
        assert sorted(back.files) == sorted(arrays), dst
        assert all(same_bits(back[k], v) for k, v in arrays.items()), dst

# ============================================================
# __main__
# ============================================================


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])

    # ----- required -----
    parser.add_argument("--pilot", type=Path, required=True, help="full pilot output folder")
    parser.add_argument("--frames", type=int, nargs=2, required=True, metavar=("F0", "F1"),
                        help="half-open window; both ends multiples of the chunk size")
    parser.add_argument("--out", type=Path, required=True)

    args = parser.parse_args()
    f0, f1 = args.frames
    assert f0 % CHUNK == 0 and f1 % CHUNK == 0 and f1 > f0, "window must be chunk-aligned"
    assert not args.out.exists(), f"{args.out} exists; refusing to overwrite"

    # =========================================================
    # CUT
    # =========================================================
    (args.out / "predict_chunks").mkdir(parents=True)
    keep = cut_points(args.pilot / "track_points.csv.gz", args.out / "track_points.csv.gz", f0, f1)
    n_tracks = cut_tracks(args.pilot / "tracks.csv", args.out / "tracks.csv", keep)
    chunks: List[str] = [f"{s:06d}.npz" for s in range(f0, f1, CHUNK)]
    for name in chunks:
        copy_chunk(args.pilot / "predict_chunks" / name, args.out / "predict_chunks" / name)

    # =========================================================
    # RECORD
    # =========================================================
    files = ["tracks.csv", "track_points.csv.gz", *[f"predict_chunks/{c}" for c in chunks]]
    info = {"pilot": str(args.pilot), "frames": [f0, f1], "tracks": n_tracks,
            "made_by": "tools/make_female_fixture.py",
            "sources": {f"{args.pilot}/{f}": sha256(args.pilot / f) for f in files},
            "outputs": {f: sha256(args.out / f) for f in files}}
    (args.out / "SOURCE.json").write_text(json.dumps(info, indent=1) + "\n")
    print(f"wrote {args.out}: {n_tracks} tracks, {len(chunks)} chunks", flush=True)
