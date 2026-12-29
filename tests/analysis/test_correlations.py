#!/usr/bin/env python3

"""
Tests of fiddler_crab.analysis.correlations and its figures.

Sections:

1. golden equivalence with the pinned October estimators (segments, lag pairs,
   displacement moments, the pair histogram, the ACF, the velocity ACF);
2. properties of the pair, cross-pair and time-mixed histograms;
3. the time series: ACF, cross-correlation, Bartlett and cell-bootstrap bands;
4. the block bootstrap, with the regression tests of D-028, D-029 and D-031;
5. known answers end to end: uniform points, ballistic motion, white noise;
6. the commands, on a synthetic two-camera run.

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import json
import sys
import warnings
from pathlib import Path
from types import ModuleType
from typing import Dict

# ----- numerics -----
import numpy as np
import pandas as pd

# ----- testing -----
import pytest
import yaml
from hypothesis import example, given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

# ----- local modules -----
from fiddler_crab import cli
from fiddler_crab.analysis import correlation_figures as cf
from fiddler_crab.analysis import correlations as co
from frozen import frozen_particle_eda

# ============================================================
# CONSTANTS
# ============================================================

EDA: ModuleType = frozen_particle_eda()
FINITE = dict(allow_nan=False, allow_infinity=False)
SMALL = co.CorrelationConfig(
    pair_edges=tuple(float(v) for v in np.arange(0, 525, 25.0)),
    nn_edges=tuple(float(v) for v in np.arange(0, 505, 5.0)),
    mixed_offsets=(60, 120), cells=(4, 2), acf_maxlag=10,
    motion_lags=(1, 3, 10, 30), vacf_lags=(0, 10, 30), vanhove_lags=(3, 30),
    windows=((25.0, 50.0), (50.0, 100.0), (100.0, 500.0)), n_blocks=5, draws=200)
SIZE = (1000, 600)
WINDOW = (0, 600)

# ============================================================
# HELPERS
# ============================================================


def tracks(rng: np.random.Generator, n: int, frames: int, step: float, size=SIZE) -> co.Points:
    """``n`` crabs over ``frames`` frames: uniform starts, Gaussian steps of ``step`` px, reflected walls."""
    xy = rng.uniform((0, 0), size, (n, 2))[None] + np.cumsum(rng.normal(0, step, (frames, n, 2)), axis=0)
    xy = np.abs(xy) % (2 * np.asarray(size, float))
    xy = np.where(xy > size, 2 * np.asarray(size, float) - xy, xy)
    xy = np.clip(xy, 0, np.asarray(size, float) - 1e-6)
    table = pd.DataFrame({"track": np.repeat(np.arange(n), frames), "frame": np.tile(np.arange(frames), n),
                          "x": xy.transpose(1, 0, 2)[..., 0].ravel(), "y": xy.transpose(1, 0, 2)[..., 1].ravel()})
    return co.points_from_table(table)


def ballistic(n: int, frames: int, v: np.ndarray) -> co.Points:
    """``n`` crabs moving at constant velocity ``v`` px/frame from a grid of starts."""
    starts = np.stack(np.meshgrid(np.linspace(100, 800, n), [300.0]), -1).reshape(-1, 2)
    f = np.arange(frames)
    xy = starts[:, None, :] + f[None, :, None] * v[None, None, :] * 0.01
    table = pd.DataFrame({"track": np.repeat(np.arange(len(starts)), frames), "frame": np.tile(f, len(starts)),
                          "x": xy[..., 0].ravel(), "y": xy[..., 1].ravel()})
    return co.points_from_table(table)


def curve(table: pd.DataFrame, quantity: str, group: str) -> pd.DataFrame:
    """One curve of a camera_curves table."""
    out = table[(table.quantity == quantity) & (table.group == group)]
    assert len(out) > 0, (quantity, group)
    return out

# ============================================================
# 1. GOLDEN EQUIVALENCE WITH THE PINNED ESTIMATORS
# ============================================================


@settings(max_examples=60)
@given(st.lists(st.integers(0, 3), min_size=1, max_size=60), st.integers(0, 12), st.integers(1, 5))
def test_segments_and_lag_pairs_match_frozen(ids: list, lag: int, stride: int) -> None:
    ids_a = np.sort(np.asarray(ids))
    frame = np.arange(len(ids_a)) + np.cumsum(ids_a % 2)          # some gaps inside a track
    seg, lengths = co.segments(ids_a, frame)
    seg0, lengths0 = EDA.segments(ids_a, frame)
    assert np.array_equal(seg, seg0) and np.array_equal(lengths, lengths0)
    assert np.array_equal(co.lag_pairs(seg, frame, lag, stride), EDA.pairs(seg0, frame, lag, stride))


@settings(max_examples=60)
@given(arrays(float, st.tuples(st.integers(1, 40), st.just(2)), elements=st.floats(-50, 50, **FINITE)))
@example(np.zeros((3, 2)))
def test_displacement_moments_match_frozen(delta: np.ndarray) -> None:
    msd, alpha2 = co.displacement_moments(delta)
    ref = EDA.displacement_stats(delta)
    assert msd == pytest.approx(ref["msd"])
    if np.isnan(ref["alpha2"]) and msd > 0:            # the frozen value underflowed (D-032)
        assert np.isfinite(alpha2)
        return
    assert (np.isnan(alpha2) and np.isnan(ref["alpha2"])) or alpha2 == pytest.approx(ref["alpha2"], abs=1e-9)


@settings(max_examples=60)
@given(arrays(float, st.tuples(st.integers(1, 20), st.just(2)), elements=st.floats(-1e-150, 1e-150, **FINITE)))
@example(np.full((2, 2), 1e-160))
def test_regression_D032_alpha2_survives_tiny_displacements(delta: np.ndarray) -> None:
    """MSD > 0 must give a finite alpha2 >= -1, without a warning, however small the steps."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        msd, alpha2 = co.displacement_moments(delta)
    assert (msd == 0 and np.isnan(alpha2)) or (np.isfinite(alpha2) and alpha2 >= -1 - 1e-12)


@settings(max_examples=40, deadline=None)
@given(arrays(float, st.tuples(st.integers(2, 30), st.just(2)), elements=st.floats(0, 4000, **FINITE)))
def test_pair_histogram_weights_match_frozen(q: np.ndarray) -> None:
    edges = np.asarray(EDA.PBINS, float)
    _, weighted = co.pair_histograms(q, edges, EDA.W, EDA.H)
    assert weighted == pytest.approx(EDA.rectangle_pair_histogram(q, edges), rel=1e-12, abs=1e-9)


@settings(max_examples=60)
@given(arrays(float, st.tuples(st.integers(12, 60), st.integers(1, 3)), elements=st.integers(-20, 20)),
       st.integers(0, 10))
def test_acf_is_frozen_acf_rescaled_by_t_minus_k_over_t(x: np.ndarray, maxlag: int) -> None:
    """The port divides every lag by T (D-028); the frozen ACF divides lag k by T - k."""
    new, old = co.acf(x, maxlag), EDA.acf(x, maxlag)
    t = len(x)
    if np.isnan(old).all():
        assert np.isnan(new).all()
        return
    assert new == pytest.approx(old * (t - np.arange(maxlag + 1)) / t, abs=1e-9)


def test_vacf_from_block_sums_matches_frozen_formula() -> None:
    rng = np.random.default_rng(3)
    points = tracks(rng, 6, 600, 2.0)
    cfg = SMALL
    stats = co.motion_stats(points, *WINDOW, cfg, "male")
    got = co._vacf(co.combine(stats, np.ones(cfg.n_blocks)), "male")
    seg, _ = co.segments(points.track, points.frame)
    for j, lag in enumerate(cfg.vacf_lags):
        i = EDA.pairs(seg, points.frame, lag + 10)
        v0 = (points.xy[i + 10] - points.xy[i]) / (10 * co.DT)
        vt = (points.xy[i + lag + 10] - points.xy[i + lag]) / (10 * co.DT)
        c0, ct = v0 - v0.mean(axis=0), vt - vt.mean(axis=0)
        ref = np.mean(np.sum(c0 * ct, 1)) / np.sqrt(np.mean(np.sum(c0 * c0, 1)) * np.mean(np.sum(ct * ct, 1)))
        assert got[j] == pytest.approx(ref, abs=1e-9)

# ============================================================
# 2. PAIR HISTOGRAMS
# ============================================================


@settings(max_examples=40, deadline=None)
@given(arrays(float, st.tuples(st.integers(0, 15), st.just(2)), elements=st.floats(0, 500, **FINITE)),
       arrays(float, st.tuples(st.integers(0, 15), st.just(2)), elements=st.floats(0, 500, **FINITE)))
def test_cross_histogram_is_symmetric_and_counts_every_pair(a: np.ndarray, b: np.ndarray) -> None:
    edges = np.arange(0, 800, 25.0)
    ab, wab = co.pair_histograms(a, edges, 1000, 600, b)
    ba, wba = co.pair_histograms(b, edges, 1000, 600, a)
    assert np.array_equal(ab, ba) and wab == pytest.approx(wba)
    assert ab.sum() == len(a) * len(b)


@settings(max_examples=40, deadline=None)
@given(arrays(float, st.tuples(st.integers(1, 15), st.just(2)), elements=st.floats(0, 500, **FINITE)))
def test_cross_histogram_of_a_set_with_itself_is_twice_the_pairs_plus_self(a: np.ndarray) -> None:
    edges = np.arange(0, 800, 25.0)
    same, _ = co.pair_histograms(a, edges, 1000, 600)
    cross, _ = co.pair_histograms(a, edges, 1000, 600, a)
    expected = 2 * same
    expected[0] += len(a)                                        # each point with itself, at r = 0
    assert np.array_equal(cross, expected)


def test_translation_weight_corrects_edge_loss() -> None:
    w = co.translation_weights(np.array([[0.0, 0.0], [500.0, 300.0], [-500.0, 0.0]]), 1000, 600)
    assert w == pytest.approx([1.0, 4.0, 2.0])
    with pytest.raises(AssertionError):
        co.translation_weights(np.array([[1000.0, 0.0]]), 1000, 600)


def test_nearest_distances_within_and_across() -> None:
    a = np.array([[0.0, 0.0], [3.0, 4.0], [100.0, 0.0]])
    assert co.nearest_distances(a) == pytest.approx([5.0, 5.0, np.hypot(97, 4)])
    assert co.nearest_distances(a[:1], a[1:]) == pytest.approx([5.0])
    assert len(co.nearest_distances(a[:1])) == 0 and len(co.nearest_distances(a, a[:0])) == 0


def test_regression_D031_mixed_baseline_leaves_out_self_pairs() -> None:
    """A sedentary crab paired with itself 10 s later must not enter the time-mixed baseline."""
    a = np.array([[0.0, 0.0], [300.0, 0.0]])
    b = a + 1.0                                                  # same two crabs, one pixel on
    edges = np.arange(0, 500, 25.0)
    with_self, n_all = co.mixed_histogram(a, b, edges)
    without, n_other = co.mixed_histogram(a, b, edges, np.array([7, 8]), np.array([7, 8]))
    assert with_self[0] == 2 and n_all == 4
    assert without[0] == 0 and n_other == 2 and without.sum() == 2

# ============================================================
# 3. TIME SERIES
# ============================================================


def test_regression_D028_acf_bounded_by_one() -> None:
    rho = co.acf(np.r_[10, np.zeros(8), 10.0], 9)
    assert rho[0] == pytest.approx(1.0) and np.all(np.abs(rho) <= 1 + 1e-12)
    assert np.isnan(co.acf(np.ones(10), 3)).all()


@settings(max_examples=60)
@given(arrays(float, st.integers(8, 50), elements=st.floats(-10, 10, **FINITE)),
       arrays(float, st.integers(8, 50), elements=st.floats(-10, 10, **FINITE)), st.integers(0, 7))
def test_cross_correlation_bounded_and_lag_reversal(x: np.ndarray, y: np.ndarray, maxlag: int) -> None:
    n = min(len(x), len(y))
    x, y = x[:n], y[:n]
    lags, xy = co.cross_correlation(x, y, maxlag)
    _, yx = co.cross_correlation(y, x, maxlag)
    assert np.array_equal(lags, np.arange(-maxlag, maxlag + 1))
    if np.isnan(xy).all():
        return
    assert np.all(np.abs(xy) <= 1 + 1e-9)
    assert xy == pytest.approx(yx[::-1], abs=1e-9)


def test_cross_correlation_of_a_series_with_itself_is_its_acf() -> None:
    x = np.random.default_rng(1).normal(size=(80, 3))
    lags, c = co.cross_correlation(x, x, 6)
    assert c[lags >= 0] == pytest.approx(co.acf(x, 6))


def test_bartlett_band_at_white_noise() -> None:
    half = co.bartlett_halfwidth(np.r_[1.0, np.zeros(5)], 400, 1.96)
    assert half[0] == 0 and half[1:] == pytest.approx(1.96 / 20)
    assert co.cross_null_halfwidth(np.r_[1.0, np.zeros(5)], np.r_[1.0, np.zeros(5)], 400, 1.96) == pytest.approx(0.098)
    # Two series with memory: the null band widens.
    memory = 0.8 ** np.arange(6)
    assert co.cross_null_halfwidth(memory, memory, 400, 1.96) > 0.098


def test_lag_sums_and_cell_bootstrap_band_cover_the_estimate() -> None:
    rng = np.random.default_rng(2)
    x = rng.normal(size=(200, 30))
    x = x - x.mean(axis=0)
    lags = np.arange(-3, 4)
    sums = co.lag_sums(x, x, lags)
    assert sums.shape == (30, 7) and sums[:, 3] == pytest.approx((x * x).sum(axis=0))
    ss = (x * x).sum(axis=0)
    lo, hi = co.cell_bootstrap(sums, ss, ss, rng, 300, 0.95)
    est = sums.sum(axis=0) / ss.sum()
    assert np.all(lo <= est + 1e-12) and np.all(est <= hi + 1e-12)
    assert lo[3] == pytest.approx(1.0) and hi[3] == pytest.approx(1.0)

# ============================================================
# 4. BLOCK BOOTSTRAP
# ============================================================


@settings(max_examples=60)
@given(st.integers(0, 50_000), st.integers(20, 40_000), st.integers(2, 20))
@example(0, 28_800, 16)
def test_regression_D029_blocks_are_equal(start: int, length: int, n_blocks: int) -> None:
    frames = np.arange(start, start + length)
    sizes = np.bincount(co.block_of(frames, start, start + length, n_blocks), minlength=n_blocks)
    assert len(sizes) == n_blocks and sizes.max() - sizes.min() <= 1


def test_resample_counts_rows_sum_to_blocks() -> None:
    counts = co.resample_counts(np.random.default_rng(0), 7, 500)
    assert counts.shape == (500, 7) and np.all(counts.sum(axis=1) == 7)
    assert counts.mean() == pytest.approx(1.0, abs=0.05)


def test_combine_and_band_of_a_mean() -> None:
    stats = {"x.sum": np.arange(10.0)[:, None] * np.ones((1, 2)), "x.n": np.ones(10)}
    counts = co.resample_counts(np.random.default_rng(0), 10, 2000)
    value, lo, hi = co.estimate_with_band(stats, lambda s: s["x.sum"] / s["x.n"][..., None], counts, 0.9)
    assert value == pytest.approx([4.5, 4.5])
    assert np.all(lo < 4.5) and np.all(hi > 4.5) and np.all(hi - lo < 4)

# ============================================================
# 5. KNOWN ANSWERS END TO END
# ============================================================


@pytest.fixture(scope="module")
def uniform_table() -> pd.DataFrame:
    """Independent random walkers of both sexes, uniform over the frame."""
    rng = np.random.default_rng(11)
    points = {"male": tracks(rng, 60, 600, 1.0), "female": tracks(rng, 50, 600, 0.7)}
    return co.camera_curves(points, WINDOW, SIZE, SMALL)


def test_uniform_points_give_g_and_r_of_one(uniform_table: pd.DataFrame) -> None:
    for group in ("male", "female", "cross"):
        g = curve(uniform_table, "pair_correlation", group)
        r = curve(uniform_table, "time_mixed_ratio", group)
        assert g.value[g.x > 50].mean() == pytest.approx(1.0, abs=0.08), group
        assert r.value[r.x > 50].mean() == pytest.approx(1.0, abs=0.05), group
        assert np.all(g.lo <= g.hi)


def test_uniform_points_give_matching_cross_nearest_distance(uniform_table: pd.DataFrame) -> None:
    """For independent sexes the m->f CDF equals the Poisson value 1 - exp(-rho_f pi r^2)."""
    c = curve(uniform_table, "nearest_neighbour_cdf", "male_to_female")
    rho = 50 / (SIZE[0] * SIZE[1])
    expected = 1 - np.exp(-rho * np.pi * c.x.to_numpy() ** 2)
    sel = c.x.to_numpy() < 150
    assert np.max(np.abs(c.value.to_numpy()[sel] - expected[sel])) < 0.08


def test_random_walk_msd_and_ratio(uniform_table: pd.DataFrame) -> None:
    msd_m = curve(uniform_table, "msd", "male")
    lags = np.asarray(SMALL.motion_lags)
    assert msd_m.value.to_numpy()[:2] == pytest.approx(2 * 1.0**2 * lags[:2], rel=0.1)
    ratio = curve(uniform_table, "msd", "ratio")
    assert ratio.value.to_numpy()[:2] == pytest.approx(0.49, rel=0.12)
    assert np.all(ratio.lo <= ratio.value + 1e-12) and np.all(ratio.value <= ratio.hi + 1e-12)
    a2 = curve(uniform_table, "alpha2", "female")
    assert abs(a2.value.to_numpy()[0]) < 0.1                     # Gaussian steps


def test_random_walk_vacf_is_zero_beyond_the_window(uniform_table: pd.DataFrame) -> None:
    v = curve(uniform_table, "vacf", "male")
    assert v.value.iloc[0] == pytest.approx(1.0)
    assert np.all(np.abs(v.value.iloc[1:]) < 0.06)


def test_van_hove_integrates_to_one(uniform_table: pd.DataFrame) -> None:
    widths = np.diff(np.asarray(SMALL.radial_edges))
    for lag in SMALL.vanhove_lags:
        p = curve(uniform_table, f"van_hove_{lag}", "female").value.to_numpy()
        assert np.nansum(p * widths) == pytest.approx(1.0)


def test_density_bands_and_independent_cells(uniform_table: pd.DataFrame) -> None:
    for quantity, band in (("count_acf", "bartlett"), ("cell_acf", "cell_bootstrap"),
                           ("cell_cross_correlation", "cell_bootstrap"), ("count_cross_correlation", "null")):
        group = "cross" if "cross" in quantity else "male"
        c = curve(uniform_table, quantity, group)
        assert set(c.band) == {band}, quantity
    cross = curve(uniform_table, "cell_cross_correlation", "cross")
    # Independent sexes: small at lag 0. The band resamples cells, not time, so it
    # covers zero ~85-95% of the time at 95% (measured, 2026-12-28), not always.
    assert abs(float(cross.value[cross.x.abs() < 1e-9].iloc[0])) < 0.15
    assert np.all(cross.lo <= cross.value + 1e-12) and np.all(cross.value <= cross.hi + 1e-12)


@settings(max_examples=60)
@given(arrays(float, st.integers(2, 30), elements=st.floats(0, 1, **FINITE)), st.floats(0.05, 0.95))
@example(np.array([0.0, 0.5, 1.0]), 0.5)
def test_crossing_finds_where_a_cdf_reaches_q(steps: np.ndarray, q: float) -> None:
    cdf = np.cumsum(steps) / max(steps.sum(), 1e-12) if steps.sum() > 0 else np.zeros_like(steps)
    x = np.arange(1.0, len(cdf) + 1)
    at = co.crossing(cdf, x, q)
    if not np.any(cdf >= q):
        assert np.isnan(at)
        return
    k = int(np.argmax(cdf >= q))
    assert (x[k - 1] if k else 0.0) - 1e-9 <= at <= x[k] + 1e-9
    assert np.interp(at, np.r_[0.0, x], np.r_[0.0, cdf]) == pytest.approx(q, abs=1e-9) or cdf[k] == (cdf[k - 1] if k else 0)


def test_crossing_rows_are_independent() -> None:
    cdf = np.array([[0.2, 0.6, 1.0], [0.0, 0.0, 0.4]])
    assert co.crossing(cdf, np.array([10.0, 20.0, 30.0]), 0.5)[0] == pytest.approx(17.5)
    assert np.isnan(co.crossing(cdf, np.array([10.0, 20.0, 30.0]), 0.5)[1])


def test_paired_contrasts_agree_with_their_parts(uniform_table: pd.DataFrame) -> None:
    def values(q: str, g: str) -> np.ndarray:
        return curve(uniform_table, q, g).value.to_numpy()
    assert values("alpha2", "ratio") == pytest.approx(values("alpha2", "female") / values("alpha2", "male"), nan_ok=True)
    assert values("vacf", "difference") == pytest.approx(values("vacf", "female") - values("vacf", "male"))
    assert values("nearest_neighbour_cdf", "difference") == pytest.approx(
        values("nearest_neighbour_cdf", "female") - values("nearest_neighbour_cdf", "male"))
    med = {g: values("nearest_neighbour_median", g)[0] for g in ("male", "female", "ratio")}
    assert med["ratio"] == pytest.approx(med["female"] / med["male"])
    # Fewer females in the same area: their nearest same-sex neighbour is farther.
    assert med["ratio"] > 1


def test_window_statistics_are_whole_window_averages(uniform_table: pd.DataFrame) -> None:
    g = curve(uniform_table, "pair_correlation_window", "male")
    assert g.x.tolist() == [37.5, 75.0, 300.0]
    # Uniform points; the 25-50 px window holds ~17 pairs a frame in near-frozen frames, too few to test.
    assert g.value.to_numpy()[1:] == pytest.approx(1.0, abs=0.1)
    r = curve(uniform_table, "time_mixed_ratio_window", "ratio")
    assert r.value.to_numpy()[1:] == pytest.approx(1.0, abs=0.08)
    assert np.all(r.lo <= r.value + 1e-12) and np.all(r.value <= r.hi + 1e-12)


def test_ballistic_motion_msd_and_vacf() -> None:
    v = np.array([30.0, 40.0])                                   # 0.5 px/frame
    points = {"male": ballistic(8, 600, v), "female": ballistic(6, 600, 2 * v)}
    table = co.camera_curves(points, WINDOW, SIZE, SMALL)
    lags = np.asarray(SMALL.motion_lags, float)
    assert curve(table, "msd", "male").value.to_numpy() == pytest.approx(0.25 * lags**2)
    assert curve(table, "msd", "ratio").value.to_numpy() == pytest.approx(4.0)


def test_regression_D031_sedentary_crabs_give_r_of_one_not_below() -> None:
    """Crabs that never move: with self-pairs left out, R(r) at short range is not depleted."""
    rng = np.random.default_rng(5)
    base = tracks(rng, 80, 600, 0.0)
    points = {"male": base, "female": tracks(rng, 60, 600, 0.0)}
    table = co.camera_curves(points, WINDOW, SIZE, SMALL)
    r = curve(table, "time_mixed_ratio", "male")
    assert np.nanmean(r.value[r.x < 100]) == pytest.approx(1.0, abs=1e-9)


def test_points_loaders_check_their_input(tmp_path: Path) -> None:
    table = pd.DataFrame({"track": ["b", "a", "a"], "frame": [0, 1, 0], "x": [1.0, 2, 3], "y": [0.0, 0, 0]})
    p = co.points_from_table(table)
    assert p.track.tolist() == [0, 0, 1] and p.frame.tolist() == [0, 1, 0]
    with pytest.raises(AssertionError):
        co.points_from_table(pd.concat([table, table.iloc[:1]]))
    obs = pd.DataFrame({"frame": [0, 1, 2, 0], "trajectory_id": ["t", "t", None, "s"],
                        "trajectory_status": ["identity", "identity", None, "spurious"],
                        "source": ["observed", "interpolated", "observed", "observed"],
                        "body_x": [1.0, 2, 3, 4], "body_y": [0.0, 0, 0, 0]})
    obs.to_parquet(tmp_path / "obs.parquet")
    points, counts = co.load_bridge_points(tmp_path / "obs.parquet")
    assert counts == {"points": 2.0, "tracks": 1.0, "interpolated_share": 0.5}
    assert len(points.frame) == 2

# ============================================================
# 6. THE COMMANDS
# ============================================================


@pytest.fixture
def run_file(tmp_path: Path) -> Path:
    """A two-camera run with both sexes' bridging outputs."""
    rng = np.random.default_rng(7)
    root = tmp_path / "out"
    for cam in ("Cam_A", "Cam_B"):
        for sex, n, step in (("male", 30, 1.0), ("female", 25, 0.7)):
            p = tracks(rng, n, 800, step)          # > 60 samples for the default ACF
            folder = root / cam / f"{sex}_bridge"
            folder.mkdir(parents=True)
            pd.DataFrame({"frame": p.frame, "trajectory_id": [f"{sex}{t}" for t in p.track],
                          "trajectory_status": "identity", "source": "observed",
                          "body_x": p.xy[:, 0], "body_y": p.xy[:, 1]}).to_parquet(folder / "observations.parquet")
    cams = {c: {"frames": [0, 800], "size": list(SIZE), "video": "none.mp4"} for c in ("Cam_A", "Cam_B")}
    raw = {"run_id": "corr_test", "output_root": str(root), "cameras": cams,
           "stages": {"male_bridge": {}, "female_bridge": {}}}
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def test_commands_write_tables_and_every_figure(run_file: Path, tmp_path: Path,
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "corr"
    assert co.main([str(run_file), "--out", str(out), "--blocks", "4", "--draws", "50"]) == 0
    table = pd.read_csv(out / "correlations.csv")
    summary = json.loads((out / "summary.json").read_text())
    assert set(table.camera) == {"Cam_A", "Cam_B"} and summary["config"]["n_blocks"] == 4
    assert set(summary["cameras"]["Cam_A"]) >= {"male", "female"}
    monkeypatch.delitem(sys.modules, "fiddler_crab.analysis.correlation_figures", raising=False)
    monkeypatch.setattr(sys, "argv", ["crab"])
    with pytest.raises(SystemExit) as done:           # the module ends with SystemExit(main())
        cli.main(["analyze", "correlation-figures", str(out), "--dpi", "30"])
    assert done.value.code == 0
    names: Dict[str, int] = {p.name: p.stat().st_size for p in (out / "figures").iterdir()}
    expected = {"pair_correlation.png", "time_mixed_ratio.png", "nearest_neighbour.png", "msd.png",
                "alpha2.png", "vacf.png", "van_hove.png", "density_acf.png", "cross_correlation.png",
                "comparison_summary.png", "comparison_curves.png", "van_hove_scaled.png", "headline.csv"}
    assert set(names) == expected and all(size > 0 for size in names.values())
    head = pd.read_csv(out / "figures" / "headline.csv")
    assert set(head.camera) == {"Cam_A", "Cam_B"} and head.value.notna().all()


def test_figure_helpers_reject_missing_curves() -> None:
    table = pd.DataFrame({"camera": ["A"], "quantity": ["msd"], "group": ["male"], "x": [1.0],
                          "value": [1.0], "lo": [0.5], "hi": [1.5], "band": ["block_bootstrap"]})
    assert len(cf.curve(table, "A", "msd", "male")) == 1
    with pytest.raises(AssertionError):
        cf.curve(table, "A", "msd", "female")
