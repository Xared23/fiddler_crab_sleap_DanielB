#!/usr/bin/env python3

"""
Tests for fiddler_crab.analysis.track_figures on a synthetic two-sex run folder.

Each sex has three crabs walking across the 128 x 64 stripe video. Before
bridging every crab is cut into two tracklets by a 3-frame gap; after
bridging each is one trajectory with the gap interpolated.

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import sys
from pathlib import Path
from typing import Dict, List

# ----- numerics -----
import numpy as np
import pandas as pd
import pytest
import yaml

# ----- testing -----
from hypothesis import given, settings
from hypothesis import strategies as st

# ----- local modules -----
from fiddler_crab import cli
from fiddler_crab.analysis import track_figures as tf
from fiddler_crab.pipeline.config import parse_run

# ============================================================
# CONSTANTS
# ============================================================

FRAMES = (0, 60)
GAP = range(30, 33)                    # frames missing before bridging
SIZE = (128, 64)

# ============================================================
# HELPERS
# ============================================================


def write_chain(root: Path, sex: str, y0: float) -> None:
    """Before/after tables for three crabs of one sex at heights y0, y0 + 10, y0 + 20."""
    before_rows, after_rows, traj_rows = [], [], []
    for c in range(3):
        for f in range(*FRAMES):
            x, y = 10.0 + f, y0 + 10 * c
            if f not in GAP:
                before_rows.append({"tracklet_id": f"{sex}{c}{'a' if f < GAP[0] else 'b'}", "frame": f,
                                    "body_x": x, "body_y": y})
            after_rows.append({"trajectory_id": f"{sex}{c}", "frame": f, "body_x": x, "body_y": y,
                               "source": "interpolated" if f in GAP else "observed"})
        traj_rows.append({"start_frame": FRAMES[0], "end_frame": FRAMES[1] - 1,
                          "n_observed": FRAMES[1] - FRAMES[0] - len(GAP), "n_tracklets": 2})
    before_dir = root / ("male_tracklets" if sex == "male" else "female_obs")
    bridge = root / f"{sex}_bridge"
    before_dir.mkdir(parents=True)
    bridge.mkdir(parents=True)
    pd.DataFrame(before_rows).to_parquet(before_dir / "observations.parquet")
    pd.DataFrame(after_rows).to_parquet(bridge / "observations.parquet")
    pd.DataFrame(traj_rows).to_parquet(bridge / "trajectories.parquet")
    pd.DataFrame({"gap_frames": [len(GAP) + 1] * 3 + [5], "decision": ["linked"] * 3 + ["refused_gate"]}
                 ).to_parquet(bridge / "links.parquet")


@pytest.fixture
def run_file(tmp_path: Path, grey_video: Path) -> Path:
    """A run file and its output folder for one camera, both sexes."""
    root = tmp_path / "out"
    write_chain(root / "Cam_A", "male", 8.0)
    write_chain(root / "Cam_A", "female", 30.0)
    raw = {"run_id": "fig_test", "output_root": str(root),
           "cameras": {"Cam_A": {"frames": list(FRAMES), "size": list(SIZE), "video": str(grey_video)}},
           "stages": {"male_tracklets": {}, "male_bridge": {}, "female_obs": {}, "female_bridge": {}}}
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path

# ============================================================
# LOADING AND SUMMARY
# ============================================================


def test_load_and_summarize(run_file: Path) -> None:
    config = parse_run(yaml.safe_load(run_file.read_text()))
    chains = tf.load_chains(config)
    assert set(chains) == {("Cam_A", "male"), ("Cam_A", "female")}
    male = chains[("Cam_A", "male")]
    assert len(male.spans_before) == 6 and len(male.spans_after) == 3
    assert male.points_after["filled"].sum() == 3 * len(GAP) and male.gaps.tolist() == [4, 4, 4]
    table = tf.summary_rows(chains, FRAMES[1] - FRAMES[0]).set_index("sex")
    assert table.loc["male", "tracks_before"] == 6 and table.loc["female", "tracks_after"] == 3
    assert table.loc["male", "links_per_min"] == pytest.approx(3 / (60 / tf.FPS / 60), abs=0.1)


def test_missing_stage_output_is_named(run_file: Path) -> None:
    config = parse_run(yaml.safe_load(run_file.read_text()))
    (config.output_root / "Cam_A/female_bridge/links.parquet").unlink()
    with pytest.raises(AssertionError, match="links.parquet"):
        tf.load_chains(config)

# ============================================================
# CROP, COLOURS, SEGMENTS
# ============================================================


@settings(max_examples=40, deadline=None)
@given(xs=st.lists(st.floats(0, 799), min_size=1, max_size=30), ys=st.data())
def test_choose_crop_stays_inside_and_holds_both_sexes(xs: List[float], ys: st.DataObject) -> None:
    pts = {sex: pd.DataFrame({"x": xs, "y": ys.draw(st.lists(st.floats(0, 399), min_size=len(xs),
                                                              max_size=len(xs)))}) for sex in tf.SEXES}
    x0, y0, x1, y1 = tf.choose_crop(pts, (800, 400), (160, 90))
    assert 0 <= x0 < x1 <= 800 and 0 <= y0 < y1 <= 400 and (x1 - x0, y1 - y0) == (160, 90)


def test_choose_crop_finds_the_shared_cluster() -> None:
    rng = np.random.default_rng(0)
    near = pd.DataFrame({"x": rng.uniform(600, 700, 50), "y": rng.uniform(300, 350, 50)})
    away = pd.DataFrame({"x": rng.uniform(0, 100, 80), "y": rng.uniform(0, 50, 80)})
    box = tf.choose_crop({"male": pd.concat([near, away]), "female": near}, (800, 400), (160, 90))
    assert box[0] <= 600 and box[2] >= 700 and box[1] <= 300 and box[3] >= 350


def test_in_box_keeps_whole_tracks() -> None:
    pts = pd.DataFrame({"track": ["a", "a", "b"], "frame": [0, 1, 0], "x": [5.0, 50.0, 90.0], "y": [5.0, 5.0, 90.0]})
    assert tf.in_box(pts, (0, 0, 10, 10))["frame"].tolist() == [0, 1]


@given(n=st.integers(0, 300))
def test_track_colours_are_distinct(n: int) -> None:
    c = tf.track_colours(n)
    assert c.shape == (n, 4) and len({tuple(row) for row in c}) == min(n, 256)


def test_paths_and_runs_split_where_expected() -> None:
    pts = pd.DataFrame({"track": ["a"] * 6, "frame": [0, 1, 2, 5, 6, 7], "x": np.arange(6.0), "y": np.zeros(6),
                        "filled": [False, True, True, False, False, False]})
    assert [len(p) for p in tf._paths(pts)] == [3, 3]
    observed = tf._runs(pts, {"a": 0}, False)
    filled = tf._runs(pts, {"a": 0}, True)
    assert len(observed) == 2 and len(filled) == 1
    assert filled[0][:, 0] == pytest.approx([1 / tf.FPS, 3 / tf.FPS])

# ============================================================
# THE COMMAND
# ============================================================


def test_cli_writes_every_figure(run_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                 capsys: pytest.CaptureFixture) -> None:
    monkeypatch.delitem(sys.modules, "fiddler_crab.analysis.track_figures", raising=False)
    monkeypatch.setattr(sys, "argv", ["crab"])
    out = tmp_path / "figs"
    cli.main(["analyze", "track-figures", str(run_file), "--out", str(out), "--dpi", "40", "--crop", "64", "32"])
    names: Dict[str, int] = {p.name: p.stat().st_size for p in out.iterdir()}
    assert set(names) == {"durations.png", "bridging_effect.png", "tracks_on_video_Cam_A.png",
                          "tracks_over_time_Cam_A.png", "track_figures_summary.csv"}
    assert all(size > 0 for size in names.values()) and "wrote" in capsys.readouterr().out
