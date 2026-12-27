#!/usr/bin/env python3

"""
Run the collaborator's female temporal pilot (v002) on this repository's data.

The hand-off's ``pilot.py`` is a reference implementation tied to its original
cluster (docs/handoff_v008/CHECKING.md, "Checking new runs"). This runner keeps
that file frozen (checks/female_temporal_pilot_v002/source/pilot.py) and
supplies the three cluster-specific pieces it needs:

- ``predict`` (GPU): v008 inference of one sex over a keyframe-aligned window,
  in resumable 40-frame chunks of raw arrays (``frame, slot, kp, kp_scores,
  cen, cv, instance_score``), with a run manifest;
- the male table and the 0.2-threshold female baseline that ``pilot.py``
  reads from full-video parquet files, built here from those chunks;
- ``track`` (CPU): sets the pilot's paths and window and runs its own
  ``stage_track`` unchanged. The pilot's ``load_low`` reads
  ``OUT/predict_chunks``; that path is linked to ``--female-chunks``, so one
  full-video prediction serves every window on its 40-frame grid.

The 0.2 female baseline is the subset of the 0.05 run with centroid score
>= 0.2 (sleap-nn finds the same centroid peaks at either threshold; checked by
``compare``), with FBody blanked where its peak value is below 0.2, as a 0.2
run would leave it.

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Dict, List, Sequence

# ----- numerics -----
import numpy as np
import pandas as pd

# ============================================================
# CONSTANTS
# ============================================================

ROOT: Path = Path(__file__).resolve().parents[1]
PILOT_SOURCE: Path = ROOT / "checks/female_temporal_pilot_v002/source/pilot.py"
MODELS: Path = ROOT / "models/v008"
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
        for b, f in enumerate(np.asarray(d["frame_indices"]).astype(np.int64)):
            done.append(int(f))
            s = np.flatnonzero(valid[b])
            parts["frame"].append(np.full(len(s), f, np.int64))
            parts["slot"].append(s.astype(np.int64))
            parts["kp"].append(kp[b, s].astype(np.float32))
            parts["kp_scores"].append(np.asarray(d["pred_peak_values"])[b, s].astype(np.float32))
            parts["cen"].append(np.asarray(d["pred_centroids"])[b, s].astype(np.float32))
            parts["cv"].append(cv[b, s].astype(np.float32))
            inst = d.get("instance_scores")
            inst = cv if inst is None else np.asarray(inst)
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
# PREDICT (GPU)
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


def sha256(path: Path) -> str:
    """Hex sha256 of a file."""
    assert path.is_file(), f"missing file: {path}"
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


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
    info = {"script": "scripts/v008_pilot_runner.py", "script_sha256": sha256(Path(__file__)),
            "video": str(Path(args.video)), "sex": args.sex, "start": args.start, "stop": args.stop,
            "peak_threshold": args.threshold, "chunk": CHUNK, "batch_size": 1, "max_instances": None,
            "models": {str(d.relative_to(ROOT)): sha256(d / "best.ckpt") for d in dirs},
            "versions": {"sleap_nn": sleap_nn.__version__, "sleap_io": sleap_io.__version__,
                         "torch": torch.__version__}}
    if path.exists():
        old = json.loads(path.read_text())
        same = {k: old.get(k) for k in ("sex", "peak_threshold", "models", "video")}
        assert same == {k: info[k] for k in same}, f"{path} was written by a different run: {old}"
        return
    _atomic_json(path, info)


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
        np.savez(tmp, **arr)
        tmp.replace(out / f"{s:06d}.npz")
        print(f"chunk {s} detections {len(arr['frame'])} ({time.time() - t0:.0f} s)", flush=True)
    return 0

# ============================================================
# CHUNKS -> PILOT TABLES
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
    """The columns ``pilot.py`` reads from a male observations parquet."""
    assert arr["kp"].shape[1:] == (5, 2), f"male arrays must have 5 nodes, got {arr['kp'].shape}"
    shell, claw = NODES["male"].index("Shell"), NODES["male"].index("Claw")
    t = pd.DataFrame({"frame": arr["frame"].astype(np.int64),
                      "Shell_x": arr["kp"][:, shell, 0], "Shell_y": arr["kp"][:, shell, 1],
                      "Claw_x": arr["kp"][:, claw, 0], "Claw_y": arr["kp"][:, claw, 1],
                      "Claw_score": arr["kp_scores"][:, claw], "instance_score": arr["instance_score"]})
    assert len(t) == len(arr["frame"]), "row count changed"
    return t


def female_baseline_table(arr: Dict[str, np.ndarray], thr: float = BASELINE_THRESHOLD) -> pd.DataFrame:
    """Emulate a ``thr``-threshold female run from a lower-threshold one (see module doc)."""
    assert arr["kp"].shape[1:] == (1, 2), f"female arrays must have 1 node, got {arr['kp'].shape}"
    assert 0.0 < thr <= 1.0, f"threshold out of range: {thr}"
    k = arr["cv"] >= thr
    xy = arr["kp"][k, 0].astype(np.float64)
    xy[~(arr["kp_scores"][k, 0] >= thr)] = np.nan
    return pd.DataFrame({"frame": arr["frame"][k].astype(np.int64), "FBody_x": xy[:, 0], "FBody_y": xy[:, 1],
                         "instance_score": arr["instance_score"][k], "track_id": np.nan})

# ============================================================
# TRACK (CPU): THE FROZEN PILOT
# ============================================================


def load_pilot() -> ModuleType:
    """Import the frozen hand-off ``pilot.py`` under the name ``pilot``."""
    assert PILOT_SOURCE.is_file(), f"missing {PILOT_SOURCE}"
    spec = importlib.util.spec_from_file_location("pilot", PILOT_SOURCE)
    assert spec is not None and spec.loader is not None, "cannot load pilot.py"
    mod = importlib.util.module_from_spec(spec)
    sys.modules["pilot"] = mod
    spec.loader.exec_module(mod)
    return mod


def configure_pilot(p: ModuleType, out: Path, video: Path, start: int, stop: int,
                    ak_frames: Sequence[int]) -> None:
    """Point the pilot's module-level paths and window at this repository."""
    assert all(start <= f < stop for f in ak_frames), f"answer-key frames {ak_frames} outside the window"
    assert video.is_file(), f"missing video {video}"
    p.ROOT, p.OUT, p.VIDEO, p.VIDEO_KEY = ROOT, out, video, video.stem
    p.START, p.STOP, p.AK_FRAMES = start, stop, tuple(int(f) for f in ak_frames)


def track(args: argparse.Namespace) -> int:
    """Build the pilot's inputs from the chunk folders and run its ``stage_track``."""
    out, video = Path(args.out), Path(args.video)
    fdir, mdir = Path(args.female_chunks), Path(args.male_chunks)
    out.mkdir(parents=True, exist_ok=True)
    female = load_chunks(fdir, args.start, args.stop)
    tables = {"female": female_baseline_table(female),
              "male": male_table(load_chunks(mdir, args.start, args.stop))}
    link = out / "predict_chunks"
    if not link.exists():
        link.symlink_to(fdir.resolve(), target_is_directory=True)
    assert link.resolve() == fdir.resolve(), f"{link} points elsewhere than {fdir}"
    p = load_pilot()
    configure_pilot(p, out, video, args.start, args.stop, args.ak_frames)
    p.load_parquet = lambda sex: tables[sex]
    marker = out / "PREDICT_COMPLETE.json"
    if not marker.exists():
        _atomic_json(marker, {"video": video.stem, "start": args.start, "stop": args.stop,
                              "female_chunks": str(fdir), "male_chunks": str(mdir),
                              "detections": int(len(female["frame"]))})
    return int(p.stage_track())


def _atomic_json(path: Path, obj: dict) -> None:
    """Write JSON next to its destination, then rename."""
    assert path.parent.is_dir(), f"no folder for {path}"
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float))
    tmp.replace(path)

# ============================================================
# __main__
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="stage", required=True)

    # ----- predict -----
    pp = sub.add_parser("predict", help="GPU: one sex over a window, resumable chunks")
    pp.add_argument("--sex", choices=sorted(NODES), required=True)
    pp.add_argument("--video", type=Path, required=True)
    pp.add_argument("--start", type=int, required=True)
    pp.add_argument("--stop", type=int, required=True, help="exclusive")
    pp.add_argument("--threshold", type=float, required=True, help="peak threshold, both stages")
    pp.add_argument("--out", type=Path, required=True, help="chunk folder")
    pp.add_argument("--budget-s", type=float, default=float("inf"))

    # ----- track -----
    pt = sub.add_parser("track", help="CPU: the frozen pilot's track stage")
    pt.add_argument("--video", type=Path, required=True)
    pt.add_argument("--start", type=int, required=True)
    pt.add_argument("--stop", type=int, required=True, help="exclusive")
    pt.add_argument("--out", type=Path, required=True, help="pilot output folder")
    pt.add_argument("--female-chunks", type=Path, required=True, help="female predict folder (threshold 0.05)")
    pt.add_argument("--male-chunks", type=Path, required=True, help="male predict folder (threshold 0.2)")
    pt.add_argument("--ak-frames", type=int, nargs="+", default=[20928, 21600])

    args = parser.parse_args()

    # =========================================================
    # RUN
    # =========================================================
    check_window(args.start, args.stop, video_frames(args.video))
    code = predict(args) if args.stage == "predict" else track(args)
    print("Done." if code == 0 else f"exit {code}", flush=True)
    sys.exit(code)
