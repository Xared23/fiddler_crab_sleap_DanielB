#!/usr/bin/env python3

"""
Tests for fiddler_crab.tracklets.female_obs and fiddler_crab.analysis.female_agreement.

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
from pathlib import Path
from typing import List

# ----- numerics -----
import numpy as np
import pandas as pd

# ----- testing -----
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

# ----- local modules -----
from fiddler_crab.analysis import female_agreement as ev
from fiddler_crab.bridging import geometry
from fiddler_crab.bridging.config import BridgeConfig
from fiddler_crab.io.schema import OBS_SCHEMA
from fiddler_crab.paths import PROJECT_ROOT
from fiddler_crab.tracklets import female_obs as fo

# ============================================================
# HELPERS
# ============================================================


def brute_runs(track: List[int], frame: List[int], kind: List[str]) -> List[int]:
    """Run ids by scanning each track's rows and counting breaks."""
    out = [-1] * len(track)
    for t in sorted(set(track)):
        idx = [i for i in range(len(track)) if track[i] == t]
        run, last = -1, None
        for i in idx:
            if kind[i] != "real":
                last = None
                continue
            if last is None or frame[i] != frame[last] + 1:
                run += 1
            out[i] = run
            last = i
    return out


@st.composite
def track_rows(draw):
    """Sorted (track, frame, kind) rows: frames rise within a track, with jumps."""
    rows = []
    for t in range(draw(st.integers(1, 4))):
        f = draw(st.integers(0, 5))
        for _ in range(draw(st.integers(1, 12))):
            f += draw(st.sampled_from([1, 1, 1, 2, 5]))
            rows.append((t, f, draw(st.sampled_from(["real", "real", "interp"]))))
    return rows


def small_case():
    """Two pilot tracks: track 0 = runs at 0-4, 8-12 (fill), 40-44 (burrow); track 1 = 60-64."""
    pts = []
    for t, (a, b) in [(0, (0, 4)), (0, (8, 12)), (0, (40, 44)), (1, (60, 64))]:
        pts += [(t, f, 10.0 * t + f, 5.0, 0.5, "real") for f in range(a, b + 1)]
    pts += [(0, f, float(f), 5.0, np.nan, "interp") for f in range(5, 8)]
    real = pd.DataFrame(pts, columns=["track", "frame", "x", "y", "score", "kind"])
    real = real.sort_values(["track", "frame"]).reset_index(drop=True)
    real["run"] = fo.real_run_ids(real["track"].to_numpy(), real["frame"].to_numpy(),
                                  real["kind"].to_numpy())
    real = real[real["run"] >= 0].reset_index(drop=True)
    tracks = pd.DataFrame({"track": [0, 1], "flicker": [False, False], "motionless": [False, False],
                           "weak": [False, False], "male_overlap": [False, True]})
    return real, tracks


# ============================================================
# TRACKLETS
# ============================================================


@settings(max_examples=200, deadline=None)
@given(track_rows())
def test_real_run_ids_match_brute_force(rows):
    """Run ids equal a direct per-track scan; interp rows get -1."""
    track = np.array([r[0] for r in rows])
    frame = np.array([r[1] for r in rows])
    kind = np.array([r[2] for r in rows])
    got = fo.real_run_ids(track, frame, kind)
    assert got.tolist() == brute_runs(track.tolist(), frame.tolist(), kind.tolist())
    assert np.all((got >= 0) == (kind == "real"))


def test_tracklet_table_and_pilot_links():
    """Runs become tracklets; consecutive runs are pilot links, fill vs burrow by gap."""
    real, tracks = small_case()
    tl = fo.tracklet_table("V", real, tracks)
    assert tl["tracklet_id"].tolist() == ["V/p000000r000", "V/p000000r001", "V/p000000r002",
                                          "V/p000001r000"]
    pl = ev.pilot_links(tl)
    assert pl["missing"].tolist() == [3, 27]
    assert pl["kind"].tolist() == ["fill", "burrow"]


# ============================================================
# OBSERVATION TABLE
# ============================================================


@settings(max_examples=50, deadline=None)
@given(st.integers(0, 6), st.integers(0, 10 ** 6))
def test_observation_table_schema_and_rejections(n_extra, seed):
    """Every track point is accepted with its tracklet id; extra raw rows are rejected."""
    real, tracks = small_case()
    rng = np.random.default_rng(seed)
    extra = pd.DataFrame({"frame": rng.integers(0, 65, n_extra),
                          "x": rng.uniform(500, 600, n_extra), "y": rng.uniform(0, 10, n_extra),
                          "score": rng.uniform(0.05, 0.2, n_extra)})
    raw = pd.concat([real[["frame", "x", "y", "score"]], extra], ignore_index=True)
    obs = fo.observation_table("V", fo.mark_tracked(raw, real), real)
    assert obs.schema.equals(fo.OBS_SCHEMA)
    o = obs.to_pandas()
    assert int(o["accepted_for_tracking"].sum()) == len(real)
    assert (o.loc[~o["accepted_for_tracking"], "rejection_reason"] == "low_body_score").all()
    assert o.loc[o["accepted_for_tracking"], "tracklet_id"].nunique() == 4
    assert o["shoulder_x"].isna().all() and not o["claw_visible"].any()
    assert np.allclose(o["shell_x"], o["body_x"])


def test_gap_bridging_reads_the_table():
    """fiddler_crab.bridging.geometry.endpoints accepts the table: one endpoint pair per tracklet."""
    real, tracks = small_case()
    raw = real[["frame", "x", "y", "score"]].copy()
    obs = fo.observation_table("V", fo.mark_tracked(raw, real), real)
    ends = geometry.endpoints(obs, BridgeConfig())
    assert len(ends) == 4
    start, end = ends["V/p000000r001"]
    assert (start.frame, end.frame) == (8, 12)


# ============================================================
# AGREEMENT
# ============================================================


def test_agreement_counts():
    """A reproduced fill, a contradicted burrow join and a new cross-track link."""
    real, tracks = small_case()
    tl = fo.tracklet_table("V", real, tracks)
    links = pd.DataFrame({"tracklet_a": ["V/p000000r000", "V/p000000r001"],
                          "tracklet_b": ["V/p000000r001", "V/p000001r000"]})
    res = ev.agreement(tl, links)
    assert res["fill"] == {"pilot": 1, "reproduced": 1, "contradicted": 0, "open": 0}
    assert res["burrow"] == {"pilot": 1, "reproduced": 0, "contradicted": 1, "open": 0}
    assert res["new"]["links"] == 1
    assert res["new"]["by_flags"] == {"male_overlap + unflagged": 1}
    assert res["new"]["by_gap"] == {"(30, 1000000000]": 1}


def test_agreement_empty_links_leave_everything_open():
    """No links: every pilot link is open, nothing new."""
    real, tracks = small_case()
    tl = fo.tracklet_table("V", real, tracks)
    res = ev.agreement(tl, pd.DataFrame({"tracklet_a": [], "tracklet_b": []}))
    assert res["fill"]["open"] == 1 and res["burrow"]["open"] == 1
    assert res["new"]["links"] == 0

# ============================================================
# PILOT FOLDER I/O (tests/fixtures/female_cam2_3_20400_20600)
# ============================================================

FIXTURE = PROJECT_ROOT / "tests/fixtures/female_cam2_3_20400_20600"


def test_load_window_keeps_real_points_in_the_window() -> None:
    """Only real points inside [f0, f1) are kept, each with a run id; tracks are all listed."""
    real, tracks = fo.load_window(FIXTURE, 20440, 20520)
    assert len(real) > 0 and real["frame"].between(20440, 20519).all()
    assert (real["kind"] == "real").all() and (real["run"] >= 0).all()
    assert set(real["track"]) <= set(tracks["track"])
    with pytest.raises(AssertionError):
        fo.load_window(FIXTURE, 20500, 20500)


def test_load_raw_covers_every_frame_and_needs_its_chunks() -> None:
    """Raw detections exist on every window frame; a window past the slice has no chunk."""
    raw = fo.load_raw(FIXTURE, 20410, 20450)                 # spans two chunks
    assert raw["frame"].min() == 20410 and raw["frame"].max() == 20449
    assert raw["frame"].nunique() == 40 and np.isfinite(raw[["x", "y", "score"]]).all().all()
    with pytest.raises(FileNotFoundError):
        fo.load_raw(FIXTURE, 20600, 20640)


def test_observation_table_on_the_fixture_follows_the_schema() -> None:
    """Every raw row becomes one observation; accepted rows are exactly the tracked ones."""
    real, tracks = fo.load_window(FIXTURE, 20400, 20480)
    raw = fo.mark_tracked(fo.load_raw(FIXTURE, 20400, 20480), real)
    table = fo.observation_table("Crab_Cam_2_3", raw, real)
    assert table.schema.equals(OBS_SCHEMA) and table.num_rows == len(raw)
    accepted = table.column("accepted_for_tracking").to_pylist()
    assert sum(accepted) == len(real) == int((raw["point"] >= 0).sum())


def write_run(run_dir: Path, decisions: List[str]) -> None:
    """A minimal `crab bridge run` folder: links with ``decisions`` and two trajectories."""
    run_dir.mkdir(parents=True)
    n = len(decisions)
    pd.DataFrame({"tracklet_a": [f"a{i}" for i in range(n)], "tracklet_b": [f"b{i}" for i in range(n)],
                  "gap_frames": list(range(1, n + 1)), "decision": decisions}).to_parquet(run_dir / "links.parquet")
    pd.DataFrame({"n_tracklets": [2, 1], "trajectory_status": ["bridged", "single"]}).to_parquet(
        run_dir / "trajectories.parquet")


def test_load_links_keeps_linked_rows_and_counts_trajectories(tmp_path: Path) -> None:
    """Only `linked` decisions are links; trajectory statuses are counted."""
    write_run(tmp_path / "run", ["linked", "rejected_cost", "linked"])
    links = ev.load_links(tmp_path / "run")
    assert links["tracklet_a"].tolist() == ["a0", "a2"]
    assert ev.trajectory_counts(tmp_path / "run") == {"trajectories": 2,
                                                       "status": {"bridged": 1, "single": 1}}
    write_run(tmp_path / "none", ["rejected_cost"])
    with pytest.raises(AssertionError, match="no linked rows"):
        ev.load_links(tmp_path / "none")
    with pytest.raises(AssertionError, match="no links.parquet"):
        ev.load_links(tmp_path)

