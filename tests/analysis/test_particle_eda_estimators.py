#!/usr/bin/env python3

"""
Tests of the correlation and displacement estimators in the frozen male EDA.

``analyses/male_particle_eda_v001/analysis.py`` is sha256-pinned by the receipts
of its October 2026 Slurm run, so it is loaded here by file path and never
edited. Its own tests (``test_analysis.py`` in the same folder, also pinned)
run only under Slurm and are not collected by pytest; this module is the
suite that runs in CI.

Sections, one per estimator, in the order the analysis applies them:

1. track segments and lagged origin pairs (``segments``, ``pairs``);
2. displacement moments (``displacement_stats``) and the radial van Hove
   histogram (``radial_histogram``);
3. the translation-corrected pair histogram (``rectangle_pair_histogram``);
4. the autocorrelation function (``acf``);
5. the block-resampled mean (``bootstrap_mean``);
6. ``spatial`` end to end: g(r), the time-mixed ratio, the density ACF and
   the nearest-neighbour speed samples, on synthetic point patterns;
7. ``motion`` end to end: MSD and the velocity autocorrelation.

Sections 6 and 7 exercise the normalizations that sit inline in ``spatial``
and ``motion``; the pinned tests re-implement those lines instead of calling
them (DEFECTS.md D-027). Defects that cannot be fixed in the pinned file are
``xfail(strict=True)`` with their D number, so a fixed port turns them green.

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import json
from pathlib import Path
from types import ModuleType
from typing import List, Tuple

# ----- numerics -----
import numpy as np
import pandas as pd

# ----- testing -----
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

# ----- local modules -----
from frozen import PARTICLE_EDA, frozen_particle_eda

# ============================================================
# CONSTANTS
# ============================================================

SOURCE: Path = PARTICLE_EDA
VIDEO: str = "Crab_Cam_2_2"
FINITE = dict(allow_nan=False, allow_infinity=False)


EDA: ModuleType = frozen_particle_eda()

# ============================================================
# HELPERS
# ============================================================


def _observations(ids: np.ndarray, frames: np.ndarray, xy: np.ndarray) -> pd.DataFrame:
    """An observation table with the columns ``spatial`` and ``motion`` read (all land)."""
    assert len(ids) == len(frames) == len(xy), (len(ids), len(frames), len(xy))
    assert xy.ndim == 2 and xy.shape[1] == 2
    return pd.DataFrame({"frame": frames.astype(np.int32),
                         "tracklet_local_id": ids.astype(np.int64),
                         "accepted_for_tracking": True,
                         "body_x": xy[:, 0], "body_y": xy[:, 1],
                         "body_score": 1.0, "water": False})


def _run_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An output folder for one run, with DATA pointed at a stub water polygon."""
    out = tmp_path / "run"
    for sub in ("figures", "tables"):
        (out / sub).mkdir(parents=True)
    config = tmp_path / "data/config"
    config.mkdir(parents=True)
    polygon = {"videos": {VIDEO: {"polygon_xy": [[0, 0], [10, 0], [10, 10]]}}}
    (config / "water_regions.json").write_text(json.dumps(polygon))
    monkeypatch.setattr(EDA, "DATA", tmp_path / "data")
    assert (out / "tables").is_dir() and EDA.DATA == tmp_path / "data"
    return out


def _tracks(frames_per_id: List[List[int]]) -> Tuple[np.ndarray, np.ndarray]:
    """Ids and frames, sorted by (id, frame) as ``motion`` sorts them."""
    ids = np.concatenate([np.full(len(f), k) for k, f in enumerate(frames_per_id)])
    frames = np.concatenate([np.sort(np.asarray(f, int)) for f in frames_per_id])
    assert len(ids) == len(frames)
    assert np.all(np.diff(ids) >= 0)
    return ids, frames


track_frames = st.lists(st.sets(st.integers(0, 60), min_size=1, max_size=40).map(sorted),
                        min_size=1, max_size=6)

# ============================================================
# 1. SEGMENTS AND LAGGED PAIRS
# ============================================================


@given(track_frames)
def test_segments_are_single_id_consecutive_runs(frames_per_id: List[List[int]]) -> None:
    """Every segment holds one id and consecutive frames, and segments cover all rows."""
    ids, frames = _tracks(frames_per_id)
    seg, lengths = EDA.segments(ids, frames)
    assert lengths.sum() == len(ids)
    for s in range(len(lengths)):
        rows = np.flatnonzero(seg == s)
        assert len(np.unique(ids[rows])) == 1
        assert np.all(np.diff(frames[rows]) == 1)
        assert np.all(np.diff(rows) == 1)


@given(track_frames, st.integers(0, 12), st.sampled_from([1, 3, 10]))
@example([[0, 1, 3, 4], [0, 1, 2]], 1, 1)     # the pinned gap/identity control
def test_pairs_equal_brute_force(frames_per_id: List[List[int]], lag: int, stride: int) -> None:
    """Origins are exactly the strided rows with the same track ``lag`` frames later, unbroken."""
    ids, frames = _tracks(frames_per_id)
    seg, _ = EDA.segments(ids, frames)
    got = EDA.pairs(seg, frames, lag, stride).tolist()
    want = [i for i in range(len(ids) - lag)
            if frames[i] % stride == 0 and ids[i + lag] == ids[i]
            and frames[i + lag] - frames[i] == lag]
    assert got == want
    assert all(frames[i + lag] - frames[i] == lag for i in got)

# ============================================================
# 2. DISPLACEMENT MOMENTS AND THE RADIAL VAN HOVE HISTOGRAM
# ============================================================


displacements = arrays(np.float64, st.tuples(st.integers(1, 40), st.just(2)),
                       elements=st.floats(-500, 500, **FINITE))


# Subnormal MSDs square to zero inside the pinned alpha2 (0/0); alpha2 is checked only above 1e-6.
@pytest.mark.filterwarnings("ignore:invalid value encountered:RuntimeWarning")
@given(displacements, st.floats(0.0, 2 * np.pi), st.floats(0.1, 10.0))
def test_displacement_moments_rotation_and_scale(delta: np.ndarray, theta: float,
                                                 scale: float) -> None:
    """MSD is rotation invariant and scales as c**2; alpha2 >= -1/2 and is scale free."""
    base = EDA.displacement_stats(delta)
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    turned = EDA.displacement_stats(delta @ rot)
    scaled = EDA.displacement_stats(scale * delta)
    assert np.isclose(turned["msd"], base["msd"], rtol=1e-9, atol=1e-9)
    assert np.isclose(scaled["msd"], scale**2 * base["msd"], rtol=1e-9, atol=1e-9)
    if base["msd"] > 1e-6:
        assert base["alpha2"] >= -0.5 - 1e-9
        assert np.isclose(scaled["alpha2"], base["alpha2"], rtol=1e-6, atol=1e-6)


def test_displacement_moments_known_answers() -> None:
    """Ballistic alpha2 = -1/2; a 2-D Gaussian has alpha2 = 0 and MSD = 2 sigma**2."""
    ballistic = EDA.displacement_stats(np.tile([3.0, 4.0], (50, 1)))
    gauss = EDA.displacement_stats(np.random.default_rng(1).normal(0, 2, (200_000, 2)))
    assert ballistic["msd"] == 25 and np.isclose(ballistic["alpha2"], -0.5)
    assert abs(gauss["msd"] / 8 - 1) < 0.01
    assert abs(gauss["alpha2"]) < 0.02


@given(arrays(np.float64, st.integers(1, 200), elements=st.floats(0, 20_000, **FINITE)))
@example(np.array([0.0, 0.0, 0.05, 20_000.0]))  # atom at zero and the closed last edge
def test_radial_histogram_counts_everything_and_integrates_to_one(r: np.ndarray) -> None:
    """In-range radii are all counted, and the density integrates to one."""
    hist, pdf = EDA.radial_histogram(r)
    assert hist.sum() == len(r)
    assert np.isclose(np.sum(pdf * np.diff(EDA.RBINS)), 1.0)


def test_radial_histogram_refuses_out_of_range() -> None:
    """A radius past the last edge would be dropped silently, so it raises."""
    with pytest.raises(AssertionError, match="Van Hove"):
        EDA.radial_histogram(np.array([1.0, 20_001.0]))
    assert EDA.RBINS[-1] == pytest.approx(20_000)
    assert EDA.RBINS[-1] > np.hypot(EDA.W, EDA.H)    # any in-frame displacement fits

# ============================================================
# 3. TRANSLATION-CORRECTED PAIR HISTOGRAM
# ============================================================


points = st.integers(2, 12).flatmap(lambda n: st.tuples(
    arrays(np.float64, n, elements=st.floats(0, 7679.0, **FINITE)),
    arrays(np.float64, n, elements=st.floats(0, 4319.0, **FINITE))))


@given(points)
@example((np.array([0.0, 3.0, 6.0]), np.array([0.0, 4.0, 8.0])))   # pinned 3-point control
def test_rectangle_pair_histogram_equals_double_loop(xy: Tuple[np.ndarray, np.ndarray]) -> None:
    """Each unordered pair adds W*H / ((W-|dx|)(H-|dy|)) to the bin of its distance."""
    q = np.column_stack(xy)
    bins = np.array([0.0, 6.0, 11.0, 500.0, 2000.0, 9000.0])
    want = np.zeros(len(bins) - 1)
    for i in range(len(q)):
        for j in range(i + 1, len(q)):
            dx, dy = np.abs(q[i] - q[j])
            k = np.searchsorted(bins, np.hypot(dx, dy), side="right") - 1
            want[k] += EDA.W * EDA.H / ((EDA.W - dx) * (EDA.H - dy))
    got = EDA.rectangle_pair_histogram(q, bins)
    np.testing.assert_allclose(got, want, rtol=1e-9)
    assert got.sum() >= len(q) * (len(q) - 1) / 2 - 1e-9   # bins reach past the diagonal


@given(points)
def test_rectangle_pair_histogram_reflection_and_weights(xy: Tuple[np.ndarray, np.ndarray]) -> None:
    """Mirroring the frame changes nothing, and every weight is at least one."""
    q = np.column_stack(xy)
    mirrored = np.column_stack([EDA.W - 1 - q[:, 0], EDA.H - 1 - q[:, 1]])
    got = EDA.rectangle_pair_histogram(q)
    np.testing.assert_allclose(EDA.rectangle_pair_histogram(mirrored), got, rtol=1e-9)
    unweighted = np.histogram(EDA.pdist(q), EDA.PBINS)[0]
    assert np.all(got >= unweighted - 1e-9)

# ============================================================
# 4. AUTOCORRELATION FUNCTION
# ============================================================


# Integer-valued, so a constant column has exactly zero variance after centring.
series = arrays(np.float64, st.tuples(st.integers(3, 60), st.integers(1, 4)),
                elements=st.integers(-100, 100).map(float))


@given(series, arrays(np.float64, 4, elements=st.integers(-1000, 1000).map(float)),
       st.floats(0.01, 100.0))
def test_acf_offset_and_scale_invariant(x: np.ndarray, offset: np.ndarray, scale: float) -> None:
    """Per-column offsets (static occupancy) and a common scale leave the ACF unchanged."""
    maxlag = len(x) - 1
    a = EDA.acf(x, maxlag)
    b = EDA.acf(scale * x + offset[: x.shape[1]], maxlag)
    if np.isnan(a[0]):                       # constant series: undefined, never 1
        assert np.all(np.isnan(a)) and np.ptp(x, axis=0).max() == 0
        return
    assert np.isclose(a[0], 1.0)
    np.testing.assert_allclose(b, a, rtol=1e-6, atol=1e-6)


def test_acf_white_noise_and_ar1() -> None:
    """White noise decorrelates after lag 0; an AR(1) with phi = 0.8 gives 0.8**k."""
    rng = np.random.default_rng(199)
    noise = rng.normal(size=50_000)
    x = np.empty_like(noise)
    x[0] = noise[0]
    for i in range(1, len(x)):
        x[i] = 0.8 * x[i - 1] + noise[i]
    white = EDA.acf(noise, 10)
    assert np.isclose(white[0], 1) and np.max(np.abs(white[1:])) < 0.02
    np.testing.assert_allclose(EDA.acf(x, 10), 0.8 ** np.arange(11), atol=0.03)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="D-028: lag-k sum over T-k, variance over T; pinned")
@given(series)
@example(np.r_[10.0, np.zeros(8), 10.0][:, None])     # gives 4.0 at lag 9
def test_regression_D028_acf_bounded_by_one(x: np.ndarray) -> None:
    """A correlation estimate should lie in [-1, 1]."""
    a = EDA.acf(x, len(x) - 1)
    assert np.isnan(a[0]) or np.all(np.abs(a) <= 1 + 1e-9), a
    assert len(a) == len(x)

# ============================================================
# 5. BLOCK-RESAMPLED MEAN
# ============================================================


@settings(max_examples=50)
@given(arrays(np.float64, st.integers(1, 300), elements=st.floats(-1e4, 1e4, **FINITE)),
       st.integers(0, 2**32 - 1))
def test_bootstrap_interval_ordered_and_inside_the_data(values: np.ndarray, seed: int) -> None:
    """Every resample is a weighted mean, so the interval lies inside [min, max]."""
    frames = np.linspace(0, EDA.NF - 1, len(values)).astype(int)
    lo, hi = EDA.bootstrap_mean(values, frames, np.random.default_rng(seed))
    assert lo <= hi
    assert values.min() - 1e-6 <= lo and hi <= values.max() + 1e-6


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="D-029: 17th block is a 28-frame sliver; pinned")
def test_regression_D029_blocks_are_whole_minutes() -> None:
    """The resampled blocks should be of comparable length."""
    block = np.minimum((np.arange(EDA.NF) * EDA.DT / 60).astype(int), 16)
    sizes = np.bincount(block)
    assert len(sizes) == 17
    assert sizes.min() > 0.5 * sizes.max(), sizes

# ============================================================
# 6. SPATIAL STATISTICS END TO END
# ============================================================


def _sampled_clouds(rng: np.random.Generator, n: int, x_max: float) -> pd.DataFrame:
    """Independent uniform points in [0, x_max) x [0, H), Poisson(n) per sampled frame."""
    sampled = np.arange(0, EDA.NF, 30)
    frames = np.repeat(sampled, rng.poisson(n, len(sampled)))
    xy = rng.random((len(frames), 2)) * [x_max, EDA.H]
    assert x_max <= EDA.W
    return _observations(np.arange(len(frames)), frames, xy)


@pytest.mark.slow
def test_spatial_uniform_points_give_g_and_ratio_one(tmp_path: Path,
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    """Uniform independent frames: g(r) = 1, time-mixed ratio = 1, no count memory."""
    out = _run_root(tmp_path, monkeypatch)
    EDA.spatial(_sampled_clouds(np.random.default_rng(11), 60, EDA.W), VIDEO, out)
    table = pd.read_csv(out / "tables" / f"{VIDEO}_all_pairs.csv")
    band = table.loc[table.r_lo >= 100]
    weights = band.same_pairs.to_numpy()
    assert np.max(np.abs(band.g_rectangle - 1)) < 0.2
    assert abs(np.average(band.g_rectangle, weights=weights) - 1) < 0.02
    assert abs(np.average(band.same_to_time_mixed, weights=weights) - 1) < 0.02
    acf = pd.read_csv(out / "tables" / f"{VIDEO}_density_acf.csv")
    assert np.max(np.abs(acf.loc[acf.lag_s > 0, "count_acf"])) < 0.15


@pytest.mark.slow
def test_spatial_footprint_raises_g_not_the_mixed_ratio(tmp_path: Path,
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    """Points confined to the left half: g(r) > 1 at short range, the time-mixed ratio stays 1."""
    out = _run_root(tmp_path, monkeypatch)
    EDA.spatial(_sampled_clouds(np.random.default_rng(12), 60, EDA.W / 2), VIDEO, out)
    table = pd.read_csv(out / "tables" / f"{VIDEO}_all_pairs.csv")
    short = table.loc[(table.r_lo >= 200) & (table.r_hi <= 800)]
    assert short.g_rectangle.min() > 1.5           # a uniform-null "clustering" artefact
    assert abs(np.average(short.same_to_time_mixed, weights=short.same_pairs) - 1) < 0.03


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore:invalid value encountered:RuntimeWarning")  # 0/0 summary ratios
def test_spatial_stationary_crabs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Sedentary animals: the time-mixed baseline pairs each with itself (documented),
    and the speed table's neighbour distance is the nearest OTHER detection."""
    out = _run_root(tmp_path, monkeypatch)
    rng = np.random.default_rng(13)
    home = np.array([(x, y) for x in range(300, 7500, 900) for y in range(300, 4300, 1000)], float)
    home += rng.uniform(-100, 100, home.shape)
    frames = np.arange(3000)
    ids = np.repeat(np.arange(len(home)), len(frames))
    xy = np.repeat(home, len(frames), axis=0) + rng.normal(0, 0.5, (len(ids), 2))
    EDA.spatial(_observations(ids, np.tile(frames, len(home)), xy), VIDEO, out)
    land = pd.read_csv(out / "tables" / f"{VIDEO}_land_pairs.csv")
    assert land.same_pairs[0] == 0 and land.mixed_pairs[0] > 0
    assert land.same_to_time_mixed[0] == 0       # a deficit that is self-persistence only
    samples = pd.read_csv(out / "tables" / f"{VIDEO}_density_speed_samples.csv")
    nearest = (EDA.cdist(home, home) + np.diag(np.full(len(home), np.inf))).min(axis=1)
    assert len(samples) == len(home) * 99         # origins at f % 30 == 0 with f + 30 < 3000
    np.testing.assert_allclose(np.sort(samples.nearest_px), np.sort(np.repeat(nearest, 99)),
                               atol=3)

# ============================================================
# 7. MOTION STATISTICS END TO END
# ============================================================


def _motion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
            xy: np.ndarray, n_tracks: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """``motion`` on ``n_tracks`` gap-free tracks; returns its MSD and VACF tables."""
    length = len(xy) // n_tracks
    assert length * n_tracks == len(xy) and length > 1510
    out = _run_root(tmp_path, monkeypatch)
    ids = np.repeat(np.arange(n_tracks), length)
    frames = np.tile(np.arange(length), n_tracks)
    rows, _, vacf, _ = EDA.motion(_observations(ids, frames, xy), VIDEO, "all", out,
                                  np.random.default_rng(0))
    assert (out / "tables" / f"{VIDEO}_all_vacf.csv").is_file()
    return rows, vacf


@pytest.mark.slow
def test_motion_ballistic_tracks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Constant velocity: MSD = v**2 lag**2 exactly and every velocity correlation is one."""
    rng = np.random.default_rng(21)
    n, length, speed = 60, 1600, 0.5
    angle = rng.uniform(0, 2 * np.pi, n)
    velocity = speed * np.column_stack([np.cos(angle), np.sin(angle)])
    start = rng.uniform([1000, 1000], [6600, 3300], (n, 2))
    t = np.arange(length)[None, :, None]
    xy = (start[:, None, :] + t * velocity[:, None, :]).reshape(-1, 2)
    rows, vacf = _motion(tmp_path, monkeypatch, xy, n)
    np.testing.assert_allclose(rows.msd_px2, speed**2 * rows.lag_frames**2, rtol=1e-9)
    np.testing.assert_allclose(rows.alpha2, -0.5, atol=1e-9)
    np.testing.assert_allclose(vacf.vacf, 1.0, rtol=1e-9)
    assert vacf.connected_vacf.min() > 0.99


@pytest.mark.slow
def test_motion_localization_noise_shared_endpoint(tmp_path: Path,
                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    """Stationary crabs plus position noise: back-to-back intervals share an endpoint,
    so the VACF at the 10-frame lag is -1/2 (the bias the report discloses), 0 beyond."""
    rng = np.random.default_rng(22)
    n, length = 200, 1600
    home = rng.uniform([500, 500], [7000, 3800], (n, 2))
    xy = (np.repeat(home, length, axis=0) + rng.normal(0, 1.0, (n * length, 2)))
    rows, vacf = _motion(tmp_path, monkeypatch, xy, n)
    by_lag = vacf.set_index(np.round(vacf.lag_s / EDA.DT).astype(int))
    assert abs(by_lag.connected_vacf[10] + 0.5) < 0.03
    assert np.max(np.abs(by_lag.connected_vacf[[30, 60, 150, 300]])) < 0.03
    np.testing.assert_allclose(rows.msd_px2, 4.0, rtol=0.1)      # 2 sigma**2 per axis
