#!/usr/bin/env python3

"""
v008 top-down inference in resumable 40-frame chunks, and the tables built from them.

Copy of the prediction half of the sha256-pinned ``v008_pilot_runner.py``
(frozen in ``legacy/scripts/``); the track half is
``fiddler_crab.tracklets.female_pilot``. ``crab predict v008`` runs one sex
(``models/v008/<sex>/{centroid,centered}``) over a keyframe-aligned window of
a video on the GPU and writes one ``<start>.npz`` per chunk with the raw arrays
``frame, slot, kp, kp_scores, cen, cv, instance_score`` and ``frames_done``,
plus a ``RUN_MANIFEST_<start>.json`` per task window. Finished chunks are
skipped, so a requeued job resumes; a run with other settings is refused.

``male_table`` and ``female_baseline_table`` turn chunk arrays into the tables
the female pilot reads. The 0.2 female baseline is the subset of a 0.05 run
with centroid score >= 0.2, with FBody blanked where its own peak is below
0.2, as a 0.2 run would leave it (sleap-nn finds the same centroid peaks at
either threshold).

``tests/predict/test_v008_equivalence.py`` checks these functions against the
frozen original on the same inputs.

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, cast

# ----- numerics -----
import numpy as np
import pandas as pd

# ----- local modules -----
from fiddler_crab.io.receipts import sha256
from fiddler_crab.paths import PROJECT_ROOT

# ============================================================
# CONSTANTS
# ============================================================

MODELS: Path = PROJECT_ROOT / "models/v008"
CHUNK: int = 40
KEYFRAME: int = 30
BASELINE_THRESHOLD: float = 0.2
NODES: Dict[str, List[str]] = {
    "male": ["Shell", "Shoulder", "Elbow", "Claw", "Arm"],
    "female": ["FBody"],
}
ARRAY_KEYS = ("frame", "slot", "kp", "kp_scores", "cen", "cv", "instance_score")
EXIT_REQUEUE: int = 75

# ============================================================
# MODEL OUTPUTS -> ARRAYS
# ============================================================


def outputs_to_arrays(outputs: Sequence, n_nodes: int) -> Dict[str, np.ndarray]:
    """Flatten sleap-nn top-down ``Outputs`` into one row per centroid slot.

    Parameters
    ----------
    outputs : Sequence
        ``Outputs`` objects as returned by ``Predictor.predict(make_labels=False)``,
        any batch size.
    n_nodes : int
        Expected number of skeleton nodes.

    Returns
    -------
    Dict[str, np.ndarray]
        ``ARRAY_KEYS`` (one row per valid slot, padding dropped) plus
        ``frames_done``, the frame index of every image in order.
    """
    assert n_nodes >= 1, f"n_nodes must be positive, got {n_nodes}"
    parts: Dict[str, List[np.ndarray]] = {k: [] for k in ARRAY_KEYS}
    done: List[int] = []
    for out in outputs:
        d = out.slim().numpy()
        kp, cv = np.asarray(d["pred_keypoints"]), np.asarray(d["pred_centroid_values"])
        assert kp.ndim == 4 and kp.shape[2:] == (n_nodes, 2), kp.shape
        valid = d.get("instance_valid")
        valid = np.isfinite(cv) if valid is None else np.asarray(valid, bool)
        inst = d.get("instance_scores")
        inst = cv if inst is None else np.asarray(inst)
        for b, f in enumerate(np.asarray(d["frame_indices"]).astype(np.int64)):
            done.append(int(f))
            s = np.flatnonzero(valid[b])
            parts["frame"].append(np.full(len(s), f, np.int64))
            parts["slot"].append(s.astype(np.int64))
            parts["kp"].append(kp[b, s].astype(np.float32))
            parts["kp_scores"].append(np.asarray(d["pred_peak_values"])[b, s].astype(np.float32))
            parts["cen"].append(np.asarray(d["pred_centroids"])[b, s].astype(np.float32))
            parts["cv"].append(cv[b, s].astype(np.float32))
            parts["instance_score"].append(inst[b, s].astype(np.float32))
    arr = {k: _concat(v, k, n_nodes) for k, v in parts.items()}
    arr["frames_done"] = np.asarray(done, np.int64)
    assert np.isfinite(arr["cv"]).all() and np.isfinite(arr["cen"]).all(), "non-finite centroid"
    return arr


def _concat(parts: List[np.ndarray], key: str, n_nodes: int) -> np.ndarray:
    """Concatenate per-frame pieces, with the right empty shape when there are none."""
    empty = {"kp": (0, n_nodes, 2), "kp_scores": (0, n_nodes), "cen": (0, 2)}.get(key, (0,))
    dtype = np.int64 if key in ("frame", "slot") else np.float32
    return np.concatenate(parts) if parts else np.empty(empty, dtype)

# ============================================================
# WINDOWS AND RECEIPTS
# ============================================================


def video_frames(video: Path) -> int:
    """Frame count of a video's first stream (container metadata, no decoding)."""
    import av

    assert video.is_file(), f"missing video {video}"
    with av.open(str(video)) as c:
        n = int(c.streams.video[0].frames)
    assert n > 0, f"{video}: container reports no frame count"
    return n


def check_window(start: int, stop: int, n_frames: int) -> None:
    """Refuse windows that the pilot's keyframe reader cannot serve."""
    assert 0 <= start < stop <= n_frames, f"window [{start}, {stop}) outside 0..{n_frames}"
    assert start % KEYFRAME == 0, f"start {start} is not a keyframe (multiple of {KEYFRAME})"


def chunk_starts(start: int, stop: int, chunk: int = CHUNK) -> List[int]:
    """First frame of every chunk of [start, stop)."""
    assert stop > start and chunk > 0, (start, stop, chunk)
    return list(range(start, stop, chunk))


def write_json(path: Path, obj: dict) -> None:
    """Write JSON (indent 1, numpy scalars as float) next to its destination, then rename.

    The v008 runner's format, kept so that receipts written before and after
    the package move compare byte for byte.
    """
    assert path.parent.is_dir(), f"no folder for {path}"
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float))
    tmp.replace(path)
    assert path.is_file(), path


def write_manifest(out: Path, args: argparse.Namespace) -> None:
    """Record arguments, model hashes and package versions, one file per task window.

    Array tasks share ``out``, so each writes ``RUN_MANIFEST_<start>.json`` and
    refuses to resume a window that a different run (sex, threshold, models,
    video) started.
    """
    import sleap_io
    import sleap_nn
    import torch

    path = out / f"RUN_MANIFEST_{args.start:06d}.json"
    dirs = [MODELS / args.sex / m for m in ("centroid", "centered")]
    here = Path(__file__).resolve()
    info = {"script": _project_path(here), "script_sha256": sha256(here),
            "video": str(Path(args.video)), "sex": args.sex, "start": args.start, "stop": args.stop,
            "peak_threshold": args.threshold, "chunk": CHUNK, "batch_size": 1, "max_instances": None,
            "models": {_project_path(d): sha256(d / "best.ckpt") for d in dirs},
            "versions": {"sleap_nn": sleap_nn.__version__, "sleap_io": sleap_io.__version__,
                         "torch": torch.__version__}}
    if path.exists():
        old = json.loads(path.read_text())
        same = {k: old.get(k) for k in ("sex", "peak_threshold", "models", "video")}
        assert same == {k: info[k] for k in same}, f"{path} was written by a different run: {old}"
        return
    write_json(path, info)

def _project_path(path: Path) -> str:
    """``path`` relative to the project root when inside it (as receipts record it), else as given.

    Not resolved, so the model keys stay those the v008 runner wrote and its
    chunk folders still resume.
    """
    assert path.is_absolute(), path
    return str(path.relative_to(PROJECT_ROOT)) if path.is_relative_to(PROJECT_ROOT) else str(path)

# ============================================================
# PREDICT (GPU)
# ============================================================


def predict(args: argparse.Namespace) -> int:
    """Run one sex over [start, stop) in resumable chunks; EXIT_REQUEUE at the time budget."""
    import torch
    from sleap_nn.inference.predictor import Predictor

    assert torch.cuda.is_available(), "no CUDA GPU visible: refusing to run inference on the CPU"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_manifest(out, args)
    todo = [s for s in chunk_starts(args.start, args.stop) if not (out / f"{s:06d}.npz").exists()]
    print(f"{args.sex}: {len(todo)} chunks to do", flush=True)
    if not todo:
        return 0
    t0 = time.time()
    dirs = [str(MODELS / args.sex / m) for m in ("centroid", "centered")]
    pred = Predictor.from_model_paths(dirs, device="cuda", batch_size=1, peak_threshold=args.threshold,
                                      max_instances=None, tracker_config=None, filter_config=None)
    n_nodes = len(NODES[args.sex])
    for s in todo:
        if time.time() - t0 > args.budget_s:
            print("time budget reached; resubmit to resume", flush=True)
            return EXIT_REQUEUE
        frames = list(range(s, min(s + CHUNK, args.stop)))
        outs = pred.predict(str(args.video), frames=frames, make_labels=False, clean_empty_frames=False,
                            peak_threshold=args.threshold, max_instances=None,
                            return_confmaps=False, return_crops=False)
        arr = outputs_to_arrays(outs, n_nodes)
        assert arr["frames_done"].tolist() == frames, (s, arr["frames_done"][:3])
        tmp = out / f"{s:06d}.tmp.npz"
        np.savez(tmp, **cast(Dict[str, Any], arr))   # numpy's stub would match a key to allow_pickle
        tmp.replace(out / f"{s:06d}.npz")
        print(f"chunk {s} detections {len(arr['frame'])} ({time.time() - t0:.0f} s)", flush=True)
    return 0

# ============================================================
# CHUNKS -> TABLES
# ============================================================


def load_chunks(folder: Path, start: int, stop: int) -> Dict[str, np.ndarray]:
    """Concatenate the chunks of [start, stop), as ``predict`` named them for the same window.

    Refuses a missing chunk, a frame outside the window and any frame not covered.
    """
    starts = chunk_starts(start, stop)
    missing = [s for s in starts if not (folder / f"{s:06d}.npz").exists()]
    assert not missing, f"{folder}: {len(missing)} chunks missing, first {missing[:3]}"
    parts = [dict(np.load(folder / f"{s:06d}.npz")) for s in starts]
    done = np.concatenate([p["frames_done"] for p in parts])
    assert np.array_equal(done, np.arange(start, stop)), f"{folder}: chunks do not cover [{start}, {stop}) once"
    arr = {k: np.concatenate([p[k] for p in parts]) for k in ARRAY_KEYS}
    assert np.isin(arr["frame"], done).all(), f"{folder}: detection on a frame no chunk reports"
    return arr


def male_table(arr: Dict[str, np.ndarray]) -> pd.DataFrame:
    """The columns the female pilot reads from a male observations parquet."""
    assert arr["kp"].shape[1:] == (5, 2), f"male arrays must have 5 nodes, got {arr['kp'].shape}"
    shell, claw = NODES["male"].index("Shell"), NODES["male"].index("Claw")
    t = pd.DataFrame({"frame": arr["frame"].astype(np.int64),
                      "Shell_x": arr["kp"][:, shell, 0], "Shell_y": arr["kp"][:, shell, 1],
                      "Claw_x": arr["kp"][:, claw, 0], "Claw_y": arr["kp"][:, claw, 1],
                      "Claw_score": arr["kp_scores"][:, claw], "instance_score": arr["instance_score"]})
    assert len(t) == len(arr["frame"]), "row count changed"
    return t


def female_baseline_table(arr: Dict[str, np.ndarray], thr: float = BASELINE_THRESHOLD) -> pd.DataFrame:
    """Emulate a ``thr``-threshold female run from a lower-threshold one (see module docstring)."""
    assert arr["kp"].shape[1:] == (1, 2), f"female arrays must have 1 node, got {arr['kp'].shape}"
    assert 0.0 < thr <= 1.0, f"threshold out of range: {thr}"
    k = arr["cv"] >= thr
    xy = arr["kp"][k, 0].astype(np.float64)
    xy[~(arr["kp_scores"][k, 0] >= thr)] = np.nan
    return pd.DataFrame({"frame": arr["frame"][k].astype(np.int64), "FBody_x": xy[:, 0], "FBody_y": xy[:, 1],
                         "instance_score": arr["instance_score"][k], "track_id": np.nan})

# ============================================================
# __main__
# ============================================================


if __name__ == "__main__":

    parser = argparse.ArgumentParser(prog="crab predict v008", description=__doc__.split("\n\n")[0])

    # ----- required -----
    parser.add_argument("--sex", choices=sorted(NODES), required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--stop", type=int, required=True, help="exclusive")
    parser.add_argument("--threshold", type=float, required=True, help="peak threshold, both stages")
    parser.add_argument("--out", type=Path, required=True, help="chunk folder")

    # ----- optional -----
    parser.add_argument("--budget-s", type=float, default=float("inf"),
                        help=f"stop with exit {EXIT_REQUEUE} after this many seconds (requeue to resume)")

    args = parser.parse_args()

    # =========================================================
    # RUN
    # =========================================================
    check_window(args.start, args.stop, video_frames(args.video))
    code = predict(args)
    print("Done." if code == 0 else f"exit {code}", flush=True)
    sys.exit(code)
