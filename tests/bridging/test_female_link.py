#!/usr/bin/env python3

"""
Tests for fiddler_crab.bridging.female_link (gate, candidates, assignment, chains, fill, hold-out).

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import itertools
import json
from pathlib import Path
from typing import List, Tuple

# ----- numerics -----
import numpy as np
import pandas as pd

# ----- testing -----
from hypothesis import given, settings
from hypothesis import strategies as st

# ----- local modules -----
from fiddler_crab.bridging import female_link as g
from fiddler_crab.paths import PROJECT_ROOT

# ============================================================
# HELPERS
# ============================================================


def ends_from(rows: List[Tuple[int, float, float, int, float, float]]) -> pd.DataFrame:
    """Endpoint table from ``(f0, x0, y0, f1, x1, y1)`` rows, tracks numbered from 0."""
    e = pd.DataFrame(rows, columns=["f0", "x0", "y0", "f1", "x1", "y1"])
    e.insert(0, "track", np.arange(len(e)))
    e["n_real"] = 20
    return e


def real_track(track: int, f0: int, n: int, x: float, y: float, step: float = 0.0) -> pd.DataFrame:
    """``n`` consecutive real detections from ``f0``, moving ``step`` px/frame in x."""
    f = np.arange(f0, f0 + n)
    return pd.DataFrame({"track": track, "frame": f, "x": x + step * (f - f0), "y": y})


def brute_cost(c: pd.DataFrame) -> float:
    """Minimum of sum(pair cost) + UNMATCHED_COST per unmatched endpoint, by enumeration."""
    a, b = sorted(set(c["a"])), sorted(set(c["b"]))
    cost = {(r.a, r.b): r.cost for r in c.itertuples()}
    best = g.UNMATCHED_COST * (len(a) + len(b))
    for k in range(1, min(len(a), len(b)) + 1):
        for sa in itertools.combinations(a, k):
            for pb in itertools.permutations(b, k):
                pairs = list(zip(sa, pb))
                if all(p in cost for p in pairs):
                    best = min(best, sum(cost[p] for p in pairs) + g.UNMATCHED_COST * (len(a) + len(b) - 2 * k))
    return best


endpoint_rows = st.lists(st.tuples(st.integers(0, 200), st.floats(0, 60), st.floats(0, 60),
                                   st.integers(0, 40), st.floats(0, 60), st.floats(0, 60)),
                         min_size=1, max_size=12).map(
    lambda rs: [(f0, x0, y0, f0 + d, x1, y1) for f0, x0, y0, d, x1, y1 in rs])

# ============================================================
# GATE
# ============================================================


@given(r0=st.floats(0, 5), k=st.floats(0, 10), dt=st.lists(st.integers(1, 200), min_size=2, max_size=20))
def test_sqrt_gate_is_monotone_and_floored(r0, k, dt):
    gate = g.Gate(r0, k)
    d = np.sort(np.array(dt))
    r = gate.radius(d)
    assert np.all(np.diff(r) >= -1e-12) and np.all(r >= g.RADIUS_MIN)
    np.testing.assert_allclose(r, np.maximum(g.RADIUS_MIN, g.RADIUS_SAFETY * (r0 + k * np.sqrt(d))))


def test_linear_gate_matches_the_pilot_radius():
    r = g.Gate(0, 0, linear=True).radius(np.array([1, 2, 5, 10, 30]))
    np.testing.assert_allclose(r, [12, 14, 20, 30, 30])


@given(r0=st.floats(0, 5), k=st.floats(0.1, 10))
def test_fit_gate_recovers_exact_sqrt_data(r0, k):
    dts = np.arange(1, 61)
    gate = g.fit_gate(dts, r0 + k * np.sqrt(dts))
    assert abs(gate.r0 - r0) < 1e-6 and abs(gate.k - k) < 1e-6


@given(frames=st.sets(st.integers(0, 300), min_size=1, max_size=60).map(sorted))
def test_real_runs_partition_into_consecutive_runs(frames):
    f = np.array(frames)
    runs = g.real_runs(f)
    assert np.array_equal(np.concatenate(runs), np.arange(len(f)))
    assert all(np.all(np.diff(f[r]) == 1) for r in runs)
    assert all(f[b[0]] - f[a[-1]] > 1 for a, b in zip(runs, runs[1:]))


@given(step=st.floats(0, 5), n=st.integers(70, 120))
def test_displacement_quantile_of_uniform_motion(step, n):
    q = g.displacement_quantiles(real_track(0, 0, n, 0.0, 0.0, step), dts=[1, 10, 60], q=0.99)
    np.testing.assert_allclose(q, step * np.array([1, 10, 60]), atol=1e-9)

# ============================================================
# CANDIDATES AND ASSIGNMENT
# ============================================================


@settings(max_examples=150, deadline=None)
@given(rows=endpoint_rows, k=st.floats(0.5, 8))
def test_candidate_pairs_match_brute_force(rows, k):
    e, gate = ends_from(rows), g.Gate(0.0, k)
    c = g.candidate_pairs(e, gate, 11, 30)
    want = set()
    for a, b in itertools.permutations(range(len(e)), 2):
        miss = e.at[b, "f0"] - e.at[a, "f1"] - 1
        d = np.hypot(e.at[b, "x0"] - e.at[a, "x1"], e.at[b, "y0"] - e.at[a, "y1"])
        if 11 <= miss <= 30 and d <= gate.radius(miss + 1):
            want.add((a, b))
    assert set(zip(c["a"], c["b"])) == want
    assert (c["missing"].between(11, 30)).all()


@settings(max_examples=150, deadline=None)
@given(pairs=st.lists(st.tuples(st.integers(0, 3), st.integers(10, 13), st.floats(0, 1)), min_size=1,
                      max_size=10, unique_by=lambda p: (p[0], p[1])))
def test_assign_is_one_to_one_and_optimal(pairs):
    c = pd.DataFrame(pairs, columns=["a", "b", "cost"])
    out = g.assign(c)
    assert out["a"].is_unique and out["b"].is_unique
    assert set(zip(out["a"], out["b"])) <= set(zip(c["a"], c["b"]))
    na, nb = c["a"].nunique(), c["b"].nunique()
    got = out["cost"].sum() + g.UNMATCHED_COST * (na + nb - 2 * len(out))
    assert got <= brute_cost(c) + 1e-9


def test_margin_veto_refuses_a_near_tie():
    # one end at (0, 0), two starts 20 frames later at the same distance
    e = ends_from([(0, 0, 0, 100, 0, 0), (121, 5, 0, 200, 5, 0), (121, -5, 0, 200, -5, 0)])
    gate = g.Gate(0.0, 4.0)
    vetoed = g.link(e, gate, margin=0.25)
    assert (vetoed["status"] == "vetoed").all() and len(vetoed) == 1
    free = g.link(e, gate, margin=0.0)
    assert (free["status"] == "linked").sum() == 1


def test_margin_zero_never_vetoes_when_the_alternative_is_cheaper_but_taken():
    # end 0 -> start 2 is cheapest for start 2, but end 1 -> start 2 is cheaper still
    e = ends_from([(0, 0, 0, 100, 0, 0), (0, 3, 0, 100, 3, 0), (121, 3, 0, 200, 3, 0), (121, -4, 0, 200, -4, 0)])
    out = g.link(e, g.Gate(0.0, 4.0), margin=0.0)
    assert (out["status"] == "linked").all() and len(out) == 2


@settings(max_examples=100, deadline=None)
@given(rows=endpoint_rows, margin=st.sampled_from([0.0, 0.25]))
def test_link_invariants(rows, margin):
    e = ends_from(rows)
    out = g.link(e, g.Gate(0.0, 4.0), margin)
    ok = out[out["status"] == "linked"]
    assert ok["a"].is_unique and ok["b"].is_unique
    assert out["missing"].between(11, 30).all() and (out["cost"] <= 1 + 1e-12).all()
    assert set(out["confidence"]) <= {"medium", "low"}
    assert ((out["confidence"] == "medium") == (out["missing"] <= g.MEDIUM_MAX)).all()

# ============================================================
# CHAINS AND FILL
# ============================================================


@given(n=st.integers(1, 30), data=st.data())
def test_chains_partition_tracks_in_link_order(n, data):
    order = data.draw(st.permutations(range(n)))
    cuts = data.draw(st.sets(st.integers(1, max(n - 1, 1)), max_size=n))
    links = pd.DataFrame([(order[i], order[i + 1]) for i in range(n - 1) if i + 1 not in cuts], columns=["a", "b"])
    ch = g.chains(list(range(n)), links)
    assert sorted(ch["track"]) == list(range(n))
    pos = ch.set_index("track")
    for a, b in links.itertuples(index=False):
        assert pos.at[a, "chain"] == pos.at[b, "chain"] and pos.at[b, "position"] == pos.at[a, "position"] + 1


@given(miss=st.integers(1, 40), x=st.floats(-50, 50), y=st.floats(-50, 50))
def test_fill_points_lie_on_the_segment(miss, x, y):
    e = ends_from([(0, 0, 0, 10, 1.0, 2.0), (11 + miss, x, y, 50 + miss, x, y)])
    f = g.fill_points(pd.DataFrame({"a": [0], "b": [1]}), e)
    assert len(f) == miss and list(f["frame"]) == list(range(11, 11 + miss))
    t = (f["frame"].to_numpy() - 10) / (miss + 1)
    np.testing.assert_allclose(f["x"], 1 + t * (x - 1), atol=1e-9)
    np.testing.assert_allclose(f["y"], 2 + t * (y - 2), atol=1e-9)

# ============================================================
# HOLD-OUT
# ============================================================


@given(frames=st.sets(st.integers(0, 200), min_size=1, max_size=120).map(sorted), gap=st.integers(1, 30),
       side=st.integers(1, 20))
def test_cut_frames_match_brute_force(frames, gap, side):
    f = np.array(frames)
    got = set(g._cut_frames(f, gap, side).tolist())
    want = {c for c in frames if c + gap + 1 in frames and sum(x <= c for x in frames) >= side
            and sum(x >= c + gap + 1 for x in frames) >= side}
    assert got == want


def scene(n: int) -> pd.DataFrame:
    """``n`` still, long, far-apart tracks (no plausible wrong join)."""
    return pd.concat([real_track(t, 100 * t, 300, 500.0 * t, 0.0) for t in range(n)], ignore_index=True)


@settings(max_examples=10, deadline=None)
@given(seed=st.integers(0, 1000))
def test_plants_in_an_empty_scene_are_all_rejoined_and_decoys_stay_alone(seed):
    real = scene(40)
    mod, plants = g.plant(real, list(range(40)), g.HOLDOUT_GAPS, 4, 2, np.random.default_rng(seed))
    assert len(plants) == 30 and set(plants["kind"]) == {"plant", "decoy"}
    s = g.score(g.link(g.endpoints(mod), g.Gate(0.0, 4.0)), plants)
    assert (s["correct"] == s["plants"]).all() and (s["wrong"] == 0).all() and (s["decoys_joined"] == 0).all()
    removed = sum(gap for k, gap in zip(plants["kind"], plants["gap"]) if k == "plant")
    assert len(real) - len(mod) >= removed


def test_score_counts_a_wrong_join_against_precision():
    plants = pd.DataFrame([("plant", 11, 0, 10, 11), ("decoy", 11, 1, 12, -1)],
                          columns=["kind", "gap", "donor", "left", "right"])
    links = pd.DataFrame({"a": [10, 12], "b": [99, 11], "status": ["linked", "linked"]})
    s = g.score(links, plants).iloc[0]
    assert s["correct"] == 0 and s["wrong"] == 2 and s["precision"] == 0 and s["decoys_joined"] == 1


def test_pooled_sums_over_seeds():
    h = pd.DataFrame({"gate": "x", "margin": 0.0, "gap": [11, 11, 15], "plants": [4, 4, 4], "correct": [4, 3, 2],
                      "wrong": [0, 1, 0], "missed": [0, 1, 2], "decoys": [2, 2, 2], "decoys_joined": [0, 1, 0]})
    p = g.pooled(h).set_index("gap")
    assert p.at[11, "correct"] == 7 and p.at[11, "precision"] == 7 / 8 and p.at["all", "plants"] == 12


@settings(max_examples=40, deadline=None)
@given(xs=st.lists(st.floats(-100, 100), min_size=60, max_size=120), gap=st.integers(11, 30))
def test_hard_plant_cuts_at_the_largest_jump(xs, gap):
    real = pd.DataFrame({"track": 0, "frame": np.arange(len(xs)), "x": xs, "y": 0.0})
    _, plants = g.plant(real, [0], [gap], 1, 0, np.random.default_rng(0), hard=True)
    cuts = g._cut_frames(np.arange(len(xs)), gap, g.FLICKER_MAX_REAL + 1)
    if len(cuts) == 0:
        assert plants.empty
        return
    want = max(abs(xs[c + gap + 1] - xs[c]) for c in cuts)
    assert plants.iloc[0]["jump_px"] == want


def test_run_on_the_fixture_writes_every_table(tmp_path: Path) -> None:
    """One seed on the 200-frame slice: all tables written, links one-to-one and 11-30 frames."""
    fixture = PROJECT_ROOT / "tests/fixtures/female_cam2_3_20400_20600"
    lines: List[str] = []
    summary = g.run(fixture, tmp_path, [0], 6, 3, g.MARGIN, False, lines.append)
    assert {p.name for p in tmp_path.iterdir()} == {"SUMMARY.json", "links.csv", "chains.csv", "holdout.csv",
                                                   "holdout_pooled.csv", "link_points.csv.gz"}
    assert json.loads((tmp_path / "SUMMARY.json").read_text())["whole_video"] == summary["whole_video"]
    links = pd.read_csv(tmp_path / "links.csv")
    ok = links[links["status"] == "linked"]
    assert ok["a"].is_unique and ok["b"].is_unique
    assert ok["missing"].between(g.PILOT_GAP_MAX + 1, g.STAGES[-1]).all()
    assert summary["whole_video"]["links"] == len(ok) and lines and lines[0].startswith("gate r0=")

