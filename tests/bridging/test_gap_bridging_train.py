#!/usr/bin/env python3

"""
Tests for training the learned link scorer (data collection, fit, threshold, command).

``labels.label_pairs``, ``labels.dedupe_pairs`` and ``features.feature_matrix``
are replaced by simple deterministic fakes, so that these tests exercise the
trainer alone.

Sam
11/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import argparse
import contextlib
import csv
from dataclasses import replace
import io
import json
from pathlib import Path
import sys
import tempfile
from typing import Dict, List, Sequence, Tuple
import unittest
from unittest import mock

# ----- numerics -----
from hypothesis import given, settings, strategies as st
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

# ----- local modules -----
from gap_bridging import features, holdout, labels, scorer, tables, train  # noqa: E402
from gap_bridging.config import BridgeConfig, load_config  # noqa: E402
from pipeline_common import sha256  # noqa: E402

# ============================================================
# CONSTANTS
# ============================================================

NAMES = features.FEATURE_NAMES
F = len(NAMES)
I_DOR = NAMES.index('dist_over_radius')
I_HAND = NAMES.index('hand_cost')
CONSTRAINED = tuple(n for n in NAMES if features.MONOTONIC.get(n, 0) == -1)
UNCONSTRAINED = tuple(i for i, n in enumerate(NAMES) if features.MONOTONIC.get(n, 0) == 0)
FAST = train.TrainParams(max_iter=40, min_samples_leaf=10)
HORIZONS = (5, 10)
PLANT_GAPS = (2, 4, 8)

# ============================================================
# FAKES
# ============================================================


def fake_feature_matrix(table: pa.Table, names: Sequence[str] = NAMES) -> np.ndarray:
    """Named float columns, nulls as NaN."""
    cols = [np.asarray(table[n].to_numpy(zero_copy_only=False), dtype=float) for n in names]
    return np.column_stack(cols) if cols else np.zeros((table.num_rows, 0))


def fake_fold(original: str) -> str:
    """'test' for originals o000, o001, o005, o006, ...; else 'train'."""
    return 'test' if int(original[1:]) % 5 in (0, 1) else 'train'


def fake_label_pairs(pairs: pa.Table, truth: pa.Table, salt: str = '',
                     test_fraction: float = 0.4) -> pa.Table:
    """Positive when (a, b) is a truth row's (left, right); negative when it touches one."""
    rows = truth.to_pylist()
    by_left = {r['left_id']: r for r in rows}
    by_right = {r['right_id']: r for r in rows}
    out: Dict[str, list] = {n: [] for n in labels.LABELLED_SCHEMA.names}
    for pair in pairs.to_pylist():
        a, b = pair['tracklet_a'], pair['tracklet_b']
        ra, rb = by_left.get(a), by_right.get(b)
        if ra is not None and ra['right_id'] == b:
            label = labels.POSITIVE
        elif ra is not None or rb is not None:
            label = labels.NEGATIVE
        else:
            label = labels.UNLABELLED
        original = (ra or rb or {}).get('original_id')
        for name in pairs.schema.names:
            out[name].append(pair[name])
        out['label'].append(label)
        out['fold'].append('unlabelled' if original is None else fake_fold(original))
        out['role_a'].append(ra['role'] if ra else None)
        out['role_b'].append(rb['role'] if rb else None)
        out['original_a'].append(ra['original_id'] if ra else a)     # every side has an original
        out['original_b'].append(rb['original_id'] if rb else b)
    return pa.Table.from_pydict(out, schema=labels.LABELLED_SCHEMA)


def fake_dedupe_pairs(tables: Sequence[pa.Table], horizons: Sequence[int]) -> pa.Table:
    """Last row per (tracklet_a, tracklet_b) in ascending horizon order."""
    kept: Dict[Tuple[str, str], dict] = {}
    for _, table in sorted(zip(horizons, tables), key=lambda t: t[0]):
        for row in table.to_pylist():
            kept[(row['tracklet_a'], row['tracklet_b'])] = row
    return pa.Table.from_pylist(list(kept.values()), schema=tables[0].schema)


def patched():
    """Context manager stack replacing the three unimplemented functions."""
    stack = mock.patch.multiple(labels, label_pairs=fake_label_pairs,
                                dedupe_pairs=fake_dedupe_pairs)
    return stack, mock.patch.object(features, 'feature_matrix', fake_feature_matrix)


class Patched(unittest.TestCase):
    """Base class: fakes active for every test."""

    def setUp(self):
        for p in patched():
            p.start()
            self.addCleanup(p.stop)
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)


# ============================================================
# HELPERS
# ============================================================


def separable(n: int = 1000, seed: int = 0, nan_fraction: float = 0.1):
    """``(X, y, groups)``: label = dist_over_radius + hand_cost < 1 with a margin;
    NaN in unconstrained columns; groups of 5 rows."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(0.0, 1.0, size=(n, F))
    s = X[:, I_DOR] + X[:, I_HAND]
    keep = np.abs(s - 1.0) > 0.1
    X = X[keep]
    y = (X[:, I_DOR] + X[:, I_HAND] < 1.0).astype(int)
    cols = np.asarray(UNCONSTRAINED)
    mask = rng.uniform(size=(X.shape[0], cols.size)) < nan_fraction
    sub = X[:, cols]
    sub[mask] = np.nan
    X[:, cols] = sub
    groups = np.asarray([f'g{i // 5}' for i in range(X.shape[0])], dtype=object)
    return X, y, groups


def pair_row(rng: np.random.Generator, a: str, b: str, gap: int, positive: bool,
             gate: str) -> dict:
    """One PAIR_FEATURES_SCHEMA row; positives have small distance and hand cost."""
    row = {'video_id': 'v', 'tracklet_a': a, 'tracklet_b': b, 'gap_frames': gap, 'gate': gate}
    values = rng.uniform(0.0, 1.0, F)
    values[rng.uniform(size=F) < 0.1] = np.nan
    values[I_DOR] = rng.uniform(0.0, 0.4) if positive else rng.uniform(0.6, 1.5)
    values[I_HAND] = rng.uniform(0.0, 0.5) if positive else rng.uniform(0.7, 2.0)
    for name, v in zip(NAMES, values):
        row[name] = None if np.isnan(v) else float(v)
    row['gap'] = float(gap)
    return row


def write_bridged(bridged: Path, pairs: pa.Table) -> None:
    """``pair_features.parquet``, a ``links.parquet`` with as many rows and the marker listing both."""
    pq.write_table(pairs, bridged / features.PAIR_FEATURES_NAME)
    links = pa.table({'tracklet_a': pairs['tracklet_a'], 'tracklet_b': pairs['tracklet_b']})
    pq.write_table(links, bridged / train.LINKS_NAME)
    outputs = {name: {'sha256': sha256(bridged / name), 'rows': pairs.num_rows}
               for name in (features.PAIR_FEATURES_NAME, train.LINKS_NAME)}
    (bridged / tables.COMPLETE_NAME).write_text(json.dumps({'outputs': outputs}))


def make_sweep(root: Path, seed: int = 0, n_plants: int = 40, n_decoys: int = 4,
               horizons: Sequence[int] = HORIZONS, write_features: bool = True,
               cfg: BridgeConfig | None = None) -> Path:
    """A fake sweep directory: ``holdout_<h>/`` with truth, pair features, links, the
    bridged marker and ``holdout_<h>.json`` with ``config`` (``cfg`` at ``max_gap = h``).

    Plants ``o000..``: left ``oNNN``, right ``oNNN_r``, gap ``PLANT_GAPS[i % 3]``.
    Per plant: the true pair, two negatives to other plants' right halves (one
    gated out by 'displacement'), one 'max_cost' negative. Decoys: donor right
    halves ``dNNN_r`` linked from a plant's left half (negatives). Plus
    unlabelled pairs between untouched tracklets. Every pair is enumerated at
    every horizon >= its gap with identical features.
    """
    rng = np.random.default_rng(seed)
    truth: List[dict] = []
    pairs: List[dict] = []
    for i in range(n_plants):
        o = f'o{i:03d}'
        truth.append({'left_id': o, 'right_id': f'{o}_r', 'original_id': o,
                      'gap_frames': PLANT_GAPS[i % 3], 'deleted_first_frame': 100,
                      'deleted_last_frame': 100 + PLANT_GAPS[i % 3] - 1, 'role': 'plant',
                      'middle_id': None, 'partner_id': None})
    for i in range(n_plants):
        o, g = f'o{i:03d}', PLANT_GAPS[i % 3]
        other = f'o{(i + 1) % n_plants:03d}_r'
        third = f'o{(i + 7) % n_plants:03d}_r'
        pairs.append(pair_row(rng, o, f'{o}_r', g, True, ''))
        pairs.append(pair_row(rng, o, other, g, False, ''))
        pairs.append(pair_row(rng, o, third, g, False, 'displacement'))
        pairs.append(pair_row(rng, f'u{i:03d}', other, g, False, 'max_cost'))
    for k in range(n_decoys):
        d = f'd{k:03d}'
        truth.append({'left_id': d, 'right_id': f'{d}_r', 'original_id': f'o{900 + k}',
                      'gap_frames': 2, 'deleted_first_frame': 50, 'deleted_last_frame': 51,
                      'role': 'decoy_donor', 'middle_id': None, 'partner_id': f'o{k:03d}'})
        pairs.append(pair_row(rng, f'o{k:03d}', f'{d}_r', 2, False, ''))
    for k in range(5):
        pairs.append(pair_row(rng, f'x{k}', f'y{k}', 2, False, ''))
    truth_table = pa.Table.from_pylist(truth, schema=holdout.TRUTH_SCHEMA)
    sweep = root / f'sweep_{seed}'
    for h in horizons:
        run = sweep / f'holdout_{h}'
        (run / holdout.BRIDGED_DIR).mkdir(parents=True)
        pq.write_table(truth_table, run / holdout.TRUTH_NAME)
        if write_features:
            rows = [r for r in pairs if r['gap_frames'] <= h]
            write_bridged(run / holdout.BRIDGED_DIR,
                          pa.Table.from_pylist(rows, schema=features.PAIR_FEATURES_SCHEMA))
        config = (cfg or BridgeConfig()).to_dict()
        config['max_gap'] = h
        (run / f'holdout_{h}.json').write_text(json.dumps({'config': config}) + '\n')
    (sweep / 'holdout_99').mkdir()          # incomplete: no JSON
    (sweep / 'max_gap_5').mkdir()
    return sweep


def set_profile(sweep: Path, name: str, horizons: Sequence[int] = HORIZONS) -> Path:
    """Record hold-out profile ``name`` in the ``holdout_<h>.json`` of ``horizons``."""
    for h in horizons:
        path = sweep / f'holdout_{h}' / f'holdout_{h}.json'
        d = json.loads(path.read_text())
        d['profile'] = holdout.HalfProfile.from_name(name).to_dict()
        path.write_text(json.dumps(d) + '\n')
    return sweep


# ============================================================
# TESTS: MODEL
# ============================================================


class FitScorerTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.X, cls.y, cls.groups = separable()
        cls.hgb, cls.cal, cls.p_oof = train.fit_scorer(cls.X, cls.y, cls.groups,
                                                       train.TrainParams(max_iter=60))
        cls.scorer = scorer.LinkScorer(cls.hgb, cls.cal, mock.Mock(
            feature_names=NAMES, threshold=0.5))

    def test_oof_auc(self):
        self.assertEqual(self.p_oof.shape, self.y.shape)
        self.assertTrue(np.all((self.p_oof >= 0) & (self.p_oof <= 1)))
        self.assertGreater(train.metrics(self.p_oof, self.y, 0.5)['roc_auc'], 0.99)

    def test_monotonic_constraints_set(self):
        cst = list(self.hgb.monotonic_cst)
        self.assertEqual(cst, [features.MONOTONIC.get(n, 0) for n in NAMES])
        self.assertEqual(sum(c == -1 for c in cst), len(CONSTRAINED))

    @settings(deadline=None, max_examples=40)
    @given(st.integers(0, 10**6), st.sampled_from(CONSTRAINED), st.booleans(),
           st.lists(st.floats(-1.0, 4.0), min_size=2, max_size=15))
    def test_property_non_increasing_in_constrained(self, row, name, nan_rest, grid):
        base = self.X[row % self.X.shape[0]].copy()
        if nan_rest:
            base[np.asarray(UNCONSTRAINED)] = np.nan
        values = np.sort(np.asarray(grid))
        X = np.tile(base, (values.size, 1))
        X[:, NAMES.index(name)] = values
        p = self.scorer.predict_proba(X)
        self.assertTrue(np.all(np.diff(p) <= 1e-12), (name, values, p))

    def test_sigmoid_calibration(self):
        _, cal, p = train.fit_scorer(self.X, self.y, self.groups,
                                     train.TrainParams(max_iter=20, calibration='sigmoid'))
        self.assertIsInstance(cal, scorer.SigmoidCalibrator)
        self.assertGreater(train.metrics(p, self.y, 0.5)['roc_auc'], 0.99)

    def test_split_fallback(self):
        y = np.array([1, 1, 0, 0, 0, 0, 1, 0])
        g = np.array(['a', 'a', 'b', 'b', 'c', 'c', 'c', 'd'])
        self.assertEqual(train.effective_splits(y, g, 5), 2)
        with self.assertRaises(ValueError):
            train.effective_splits(np.zeros(4), np.arange(4), 5)
        with self.assertRaises(ValueError):
            train.effective_splits(np.array([1, 0, 0]), np.array(['a', 'b', 'c']), 5)

    def test_deterministic(self):
        params = train.TrainParams(max_iter=20, seed=3)
        a = train.fit_scorer(self.X, self.y, self.groups, params)
        b = train.fit_scorer(self.X, self.y, self.groups, params)
        np.testing.assert_array_equal(a[2], b[2])
        np.testing.assert_array_equal(a[0].predict_proba(self.X), b[0].predict_proba(self.X))


# ============================================================
# TESTS: THRESHOLD AND METRICS
# ============================================================


class FoldModelTests(unittest.TestCase):
    """v006 review finding 1: the cross-fit models reproduce fit_scorer's splits exactly."""

    def test_fold_models_reproduce_oof_predictions(self):
        X, y, groups = separable(600, seed=3)
        params = replace(FAST, n_splits=3)
        hgb, calibrator, p_oof = train.fit_scorer(X, y, groups, params)
        models, fold_of_group = train.fit_fold_models(X, y, groups, params)
        self.assertEqual(len(models), train.effective_splits(y, groups, 3))
        self.assertEqual(set(fold_of_group), set(map(str, groups)))
        self.assertEqual(set(fold_of_group.values()), set(range(len(models))))
        p_raw = np.full(y.shape[0], np.nan)
        for i, g in enumerate(groups):
            model = models[fold_of_group[str(g)]]
            p_raw[i] = model.predict_proba(X[i:i + 1])[:, 1][0]
        p_cross = np.clip(np.asarray(calibrator.predict(p_raw), dtype=float), 0.0, 1.0)
        np.testing.assert_allclose(p_cross, p_oof, rtol=0, atol=1e-12)
        # the full model differs from every fold model on at least some rows
        p_full = train.calibrated_probability(hgb, calibrator, X)
        self.assertGreater(np.max(np.abs(p_full - p_oof)), 1e-6)
        # a group never appears in the fit rows of its own fold model
        for fit_idx, oof_idx in train._cv_splits(X, y, groups, params):
            self.assertFalse(set(groups[fit_idx]) & set(groups[oof_idx]))

    def test_degenerate_split_gives_none(self):
        X, y, groups = separable(60, seed=1)
        y = y.copy()
        y[:] = 1
        y[:5] = 0
        groups = np.asarray([f'g{i % 2}' for i in range(y.size)], dtype=object)
        with mock.patch.object(train, 'effective_splits', return_value=2):
            models, fold_of_group = train.fit_fold_models(X, y, groups, replace(FAST, n_splits=2))
        self.assertEqual(len(models), 2)
        self.assertEqual(set(fold_of_group.values()), {0, 1})


class ThresholdTests(unittest.TestCase):

    @settings(deadline=None, max_examples=80)
    @given(st.lists(st.tuples(st.sampled_from([0.0, 0.1, 0.25, 0.5, 0.7, 0.9, 1.0]),
                              st.integers(0, 1)), min_size=1, max_size=40),
           st.sampled_from([0.5, 0.8, 0.95, 1.0]))
    def test_property_threshold_meets_target_and_is_minimal(self, data, target):
        p = np.array([d[0] for d in data])
        y = np.array([d[1] for d in data])
        t = train.choose_threshold(p, y, target)

        def precision(u):
            sel = p >= u
            return y[sel].mean() if sel.any() else np.nan

        meets = [u for u in np.unique(p) if precision(u) >= target]
        if not (y == 0).any():
            self.assertEqual(t, p[y == 1].min())
        elif meets:
            self.assertEqual(t, min(meets))
            self.assertGreaterEqual(precision(t), target)
        else:
            self.assertGreater(t, p[y == 0].max())
            self.assertEqual(t, np.nextafter(p[y == 0].max(), np.inf))

    def test_fallback_all_negatives_above_positives(self):
        p = np.array([0.1, 0.2, 0.8, 0.9])
        y = np.array([1, 1, 0, 0])
        self.assertEqual(train.choose_threshold(p, y, 1.0), np.nextafter(0.9, np.inf))

    def test_no_negatives(self):
        self.assertEqual(train.choose_threshold(np.array([0.3, 0.6]), np.array([1, 1]), 1.0), 0.3)

    def test_recall_maximal_on_separable(self):
        p = np.array([0.1, 0.2, 0.3, 0.6, 0.7])
        y = np.array([0, 0, 0, 1, 1])
        self.assertEqual(train.choose_threshold(p, y, 1.0), 0.6)
        self.assertEqual(train.choose_threshold(p, y, 0.6), 0.3)

    def test_metrics_perfect(self):
        p = np.array([0.0, 0.1, 0.9, 1.0])
        y = np.array([0, 0, 1, 1])
        m = train.metrics(p, y, 0.5)
        self.assertEqual((m['n'], m['n_pos']), (4, 2))
        self.assertEqual((m['precision'], m['recall'], m['f1'], m['roc_auc']), (1.0, 1.0, 1.0, 1.0))
        self.assertAlmostEqual(m['brier'], 0.005)
        self.assertLess(m['log_loss'], 0.06)

    def test_metrics_one_class_and_empty(self):
        m = train.metrics(np.array([0.2, 0.3]), np.array([0, 0]), 0.5)
        self.assertTrue(np.isnan(m['roc_auc']) and np.isnan(m['precision']))
        self.assertTrue(np.isnan(m['recall']))
        e = train.metrics(np.zeros(0), np.zeros(0), 0.5)
        self.assertEqual(e['n'], 0)
        self.assertTrue(np.isnan(e['brier']))

    def test_per_gap_metrics(self):
        table = pa.table({'gap_frames': pa.array([2, 2, 2, 5, 5], pa.int64()),
                          'label': pa.array([1, 0, 1, 0, 0], pa.int8())})
        p = np.array([0.9, 0.6, 0.3, 0.2, 0.7])
        rows = train.per_gap_metrics(table, p, 0.5)
        self.assertEqual([r['gap_frames'] for r in rows], [2, 5])
        r2, r5 = rows
        self.assertEqual((r2['n'], r2['n_pos'], r2['precision'], r2['recall']), (3, 2, 0.5, 0.5))
        self.assertAlmostEqual(r2['mean_p_pos'], 0.6)
        self.assertAlmostEqual(r2['mean_p_neg'], 0.6)
        self.assertEqual((r5['n'], r5['n_pos'], r5['precision']), (2, 0, 0.0))
        self.assertTrue(np.isnan(r5['recall']) and np.isnan(r5['mean_p_pos']))
        self.assertAlmostEqual(r5['mean_p_neg'], 0.45)


# ============================================================
# TESTS: DATA
# ============================================================


class DataTests(Patched):

    def test_holdout_dirs_sorted(self):
        sweep = self.tmp / 's'
        for h, done in ((45, True), (5, True), (10, True), (7, False)):
            (sweep / f'holdout_{h}').mkdir(parents=True)
            if done:
                (sweep / f'holdout_{h}' / f'holdout_{h}.json').write_text('{}')
        (sweep / 'max_gap_5').mkdir()
        (sweep / 'holdout_x').mkdir()
        found = train.holdout_dirs(sweep)
        self.assertEqual([h for h, _ in found], [5, 10, 45])
        self.assertEqual([d.name for _, d in found], ['holdout_5', 'holdout_10', 'holdout_45'])
        self.assertEqual(train.holdout_dirs(self.tmp / 'missing'), [])

    def test_collect(self):
        sweep = make_sweep(self.tmp, n_plants=40)
        table, feature_cfg = train.collect_training_rows([sweep], 'salt', 0.4)
        self.assertEqual(feature_cfg, features.feature_config(BridgeConfig()))
        keys = list(zip(table['tracklet_a'].to_pylist(), table['tracklet_b'].to_pylist()))
        self.assertEqual(len(keys), len(set(keys)), "deduplicated across horizons")
        self.assertIn(('o000', 'o000_r'), keys)                      # gap 2, both horizons
        self.assertIn(('o002', 'o002_r'), keys)                      # gap 8, horizon 10 only
        self.assertTrue(set(table['gate'].to_pylist()) <= {'', 'max_cost'})
        self.assertIn('max_cost', table['gate'].to_pylist())
        self.assertNotIn(labels.UNLABELLED, table['label'].to_pylist())
        self.assertFalse(any(a.startswith('x') for a in table['tracklet_a'].to_pylist()))
        self.assertEqual(set(table['sweep'].to_pylist()), {str(sweep)})
        # 40 positives + 40 '' negatives + 40 max_cost negatives + 4 donor negatives
        self.assertEqual(table.num_rows, 124)
        self.assertEqual(sum(table['label'].to_pylist()), 40)
        roles = list(zip(table['label'].to_pylist(), table['role_b'].to_pylist()))
        self.assertEqual(roles.count((0, 'decoy_donor')), 4)
        dropped, _ = train.collect_training_rows([sweep], 'salt', 0.4, drop_donor_negatives=True)
        self.assertEqual(dropped.num_rows, 120)
        self.assertNotIn('decoy_donor', dropped['role_b'].to_pylist())

    def test_collect_two_sweeps(self):
        a, b = make_sweep(self.tmp, seed=0), make_sweep(self.tmp, seed=1)
        table, _ = train.collect_training_rows([a, b], 'salt', 0.4)
        self.assertEqual(set(table['sweep'].to_pylist()), {str(a), str(b)})
        self.assertEqual(table.num_rows, 2 * 124)

    def test_missing_features(self):
        sweep = make_sweep(self.tmp, write_features=False)
        with self.assertRaises(FileNotFoundError) as ctx:
            train.collect_training_rows([sweep], 'salt', 0.4)
        self.assertIn(features.PAIR_FEATURES_NAME, str(ctx.exception))
        self.assertIn('bridge_gaps.py sweep', str(ctx.exception))
        with self.assertRaises(FileNotFoundError):
            train.collect_training_rows([self.tmp / 'empty'], 'salt', 0.4)

    def _bridged(self, sweep: Path, h: int = HORIZONS[0]) -> Path:
        return sweep / f'holdout_{h}' / holdout.BRIDGED_DIR

    def assert_refused(self, sweep: Path, h: int = HORIZONS[0]) -> None:
        with self.assertRaises(ValueError) as ctx:
            train.collect_training_rows([sweep], 'salt', 0.4)
        self.assertIn(str(self._bridged(sweep, h)), str(ctx.exception))

    def test_regression_stale_features_rewritten_after_marker(self):
        """Review finding 4: a pair-features file that is not the marker's is refused."""
        sweep = make_sweep(self.tmp)
        path = self._bridged(sweep) / features.PAIR_FEATURES_NAME
        pq.write_table(pq.read_table(path).slice(1), path)        # stale / tampered content
        self.assert_refused(sweep)

    def test_regression_marker_without_pair_features(self):
        """A later run without feature export leaves the old file; its marker does not list it."""
        sweep = make_sweep(self.tmp)
        marker = self._bridged(sweep) / tables.COMPLETE_NAME
        d = json.loads(marker.read_text())
        del d['outputs'][features.PAIR_FEATURES_NAME]
        marker.write_text(json.dumps(d))
        self.assert_refused(sweep)
        marker.unlink()
        self.assert_refused(sweep)

    def test_regression_row_count_differs_from_links(self):
        sweep = make_sweep(self.tmp)
        links = self._bridged(sweep) / train.LINKS_NAME
        pq.write_table(pq.read_table(links).slice(1), links)
        self.assert_refused(sweep)

    def test_regression_feature_config_must_agree(self):
        """Review finding 6: every sweep and horizon must share the feature keys."""
        a = make_sweep(self.tmp, seed=0)
        b = make_sweep(self.tmp, seed=1, cfg=BridgeConfig(gap_penalty=0.2))
        with self.assertRaisesRegex(ValueError, 'gap_penalty'):
            train.collect_training_rows([a, b], 'salt', 0.4)
        # Within one sweep: one horizon with another prediction horizon.
        path = a / f'holdout_{HORIZONS[1]}' / f'holdout_{HORIZONS[1]}.json'
        d = json.loads(path.read_text())
        d['config']['prediction_horizon_frames'] = 5
        path.write_text(json.dumps(d))
        with self.assertRaisesRegex(ValueError, 'prediction_horizon_frames'):
            train.collect_training_rows([a], 'salt', 0.4)
        path.write_text('{}')
        with self.assertRaisesRegex(ValueError, 'config'):
            train.collect_training_rows([a], 'salt', 0.4)
        # max_gap differs per horizon and is not a feature key.
        _, cfg = train.collect_training_rows([b], 'salt', 0.4)
        self.assertEqual(cfg, features.feature_config(BridgeConfig(gap_penalty=0.2)))

    def test_regression_training_profile_must_agree(self):
        """Standard and short sweeps are not mixed silently (profile provenance)."""
        a = make_sweep(self.tmp, seed=0)
        b = set_profile(make_sweep(self.tmp, seed=1), 'short')
        c = set_profile(make_sweep(self.tmp, seed=2), 'short')
        self.assertEqual(train.training_profile([a]), 'standard')      # JSON without profile
        self.assertEqual(train.training_profile([b, c]), 'short')
        self.assertEqual(train.training_profile([self.tmp / 'empty', b]), 'short')
        self.assertEqual(train.training_profile([self.tmp / 'empty']), 'standard')
        with self.assertRaisesRegex(ValueError, 'disagree on the hold-out profile') as ctx:
            train.training_profile([a, b])
        self.assertIn(str(a), str(ctx.exception))
        self.assertIn(str(b), str(ctx.exception))
        with self.assertRaisesRegex(ValueError, 'hold-out profile'):
            train.collect_training_rows([a, b], 'salt', 0.4)
        table, _ = train.collect_training_rows([b, c], 'salt', 0.4)
        self.assertEqual(table.num_rows, 2 * 124)
        # Within one sweep: one horizon of another profile.
        set_profile(a, 'short', HORIZONS[1:])
        with self.assertRaisesRegex(ValueError, 'hold-out profile'):
            train.training_profile([a])
        with self.assertRaises(ValueError):
            train.training_profile([])

    def test_groups_use_the_planted_side(self):
        table, _ = train.collect_training_rows([make_sweep(self.tmp)], 'salt', 0.4)
        u = table.filter(pc.equal(table['tracklet_a'], 'u001'))
        self.assertEqual(u['original_a'].to_pylist(), ['u001'])     # unplanted END: itself
        self.assertEqual(train._groups(u).tolist(), ['o002'])        # group: planted START's

    def test_split_folds(self):
        table, _ = train.collect_training_rows([make_sweep(self.tmp)], 'salt', 0.4)
        folds = train.split_folds(table)
        self.assertEqual(set(folds), {'train', 'test'})
        n = 0
        for name, (X, y, groups) in folds.items():
            self.assertEqual(X.shape, (y.size, F))
            n += y.size
            self.assertTrue(all(fake_fold(g) == name for g in groups))
        self.assertEqual(n, table.num_rows)
        u = table.filter(pc.equal(table['tracklet_a'], 'u001'))
        self.assertEqual(train.split_folds(u)['train'][2].tolist()
                         + train.split_folds(u)['test'][2].tolist(), ['o002'])

    def test_table_sha256_chunking_invariant(self):
        table, _ = train.collect_training_rows([make_sweep(self.tmp)], 'salt', 0.4)
        chunked = pa.concat_tables([table.slice(0, 10), table.slice(10)])
        self.assertEqual(train.table_sha256(table), train.table_sha256(chunked))
        self.assertNotEqual(train.table_sha256(table), train.table_sha256(table.slice(1)))


# ============================================================
# TESTS: COMMAND
# ============================================================


class TrainCommandTests(Patched):

    def setUp(self):
        super().setUp()
        self.sweeps = [make_sweep(self.tmp, seed=0, n_plants=60),
                       make_sweep(self.tmp, seed=1, n_plants=60)]

    def test_end_to_end(self):
        out = self.tmp / 'models' / 'scorer.joblib'
        overlay = self.tmp / 'cfg' / 'overlay.yaml'
        overlay.parent.mkdir()
        overlay.write_text('# old comment\ncost_model: hand\nlearned_margin: 0.1\n')
        m = train.train_command(self.sweeps, out, FAST, 'salt', 0.4, overlay, force=False)
        self.assertTrue(out.is_file() and scorer.manifest_path(out).is_file())
        self.assertGreater(m.n_test, 0)
        self.assertGreater(m.n_train, 0)
        self.assertEqual(m.n_train + m.n_test, 2 * 184)
        self.assertEqual(m.sweeps, tuple(str(s) for s in self.sweeps))
        self.assertEqual(len(m.training_data_sha256), 64)
        self.assertTrue(0 < m.threshold <= 1)
        self.assertGreaterEqual(m.oof_metrics['precision'], 1.0)
        self.assertIn('roc_auc', m.test_metrics)
        self.assertIn('out-of-fold', m.hyperparameters['note'])
        self.assertTrue(m.hyperparameters['target_reached'])
        self.assertEqual(m.calibration, 'sigmoid')
        self.assertLess(m.threshold, 1.0)
        self.assertEqual(m.feature_config, features.feature_config(BridgeConfig()))
        self.assertEqual(m.training_profile, 'standard')
        loaded = scorer.load_scorer(out)
        self.assertEqual(loaded.manifest.to_json(), m.to_json())
        self.assertEqual(loaded.threshold, m.threshold)
        with open(train.metrics_csv_path(out)) as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(out.with_name('scorer_metrics.csv'), train.metrics_csv_path(out))
        self.assertEqual({r['fold'] for r in rows}, {'test'})
        self.assertEqual(sorted(int(r['gap_frames']) for r in rows), sorted(PLANT_GAPS))
        text = overlay.read_text()
        self.assertTrue(text.startswith('# Written by `bridge_gaps.py train`'))
        self.assertNotIn('old comment', text)
        cfg = load_config(overlay)
        self.assertEqual(cfg.cost_model, 'learned')
        self.assertEqual(cfg.learned_min_probability, m.threshold)
        self.assertEqual(cfg.learned_margin, 0.1)
        self.assertEqual(Path(cfg.scorer_path).resolve(), out.resolve())
        self.assertEqual(yaml.safe_load(text)['scorer_path'], '../models/scorer.joblib')
        self.assertIs(scorer.resolve_scorer(cfg), scorer.resolve_scorer(cfg))
        with self.assertRaises(FileExistsError):
            train.train_command(self.sweeps, out, FAST, 'salt', 0.4, None, force=False)
        train.train_command(self.sweeps, out, FAST, 'salt', 0.4, None, force=True)

    # ----- v006: pipeline threshold rule (threshold module mocked; see
    # tests/test_gap_bridging_threshold.py for the module and test_gap_bridging_sweep.py
    # for the real end-to-end chain) -----

    def _fake_threshold_module(self, chosen: float = 0.3, candidates=(0.1, 0.3, 0.9)):
        """Patch every ``gap_bridging.threshold`` function ``train_command`` uses; records calls."""
        from gap_bridging import threshold as threshold_mod
        calls: Dict[str, list] = {k: [] for k in ('load_scene', 'candidate_thresholds',
                                                  'pipeline_curve', 'choose', 'summary',
                                                  'write_curve', 'crossfit')}
        curve = pa.table({'threshold': [0.1], 'run': ['r'], 'gap_frames': [2], 'planted': [1],
                          'recovered': [1], 'false_link': [0], 'missed': [0]})
        pooled = curve.drop(['run'])

        def load_scene(run_dir, salt, test_fraction):
            calls['load_scene'].append((Path(run_dir), salt, test_fraction))
            return mock.Mock(run_dir=Path(run_dir),
                             truth_train=pa.table({'role': ['plant', 'decoy_donor']}))

        def crossfit_scenes(scene, fold_of_original, n_folds):
            calls['crossfit'].append((scene.run_dir, dict(fold_of_original), n_folds))
            return [mock.Mock(run_dir=Path(f'{scene.run_dir}#fold{k}'),
                              truth_train=scene.truth_train) for k in range(n_folds)]

        def candidate_thresholds(p, y, max_candidates):
            calls['candidate_thresholds'].append((np.asarray(p).shape, np.asarray(y).shape,
                                                  max_candidates))
            return np.asarray(candidates, dtype=float)

        def pipeline_curve(scenes, probes, thresholds, progress=None):
            self.assertIsInstance(probes, list)
            self.assertEqual(len(probes), len(scenes))
            for scene, probe in zip(scenes, probes):
                self.assertTrue(callable(probe.predict_proba))
                self.assertTrue(str(scene.run_dir).endswith(
                    f"#fold{probes.index(probe)}"))      # fold k scene gets fold k model
            calls['pipeline_curve'].append((len(scenes), tuple(probes[0].feature_names),
                                            tuple(float(t) for t in thresholds)))
            if progress:
                progress('curve 1/1')
            return curve

        def choose(pooled_in, through_gap):
            calls['choose'].append(through_gap)
            return chosen

        def summary(pooled_in, chosen_in, through_gap, pair_threshold=None):
            calls['summary'].append((chosen_in, through_gap, pair_threshold))
            return {'n_candidates': len(candidates), 'chosen': chosen_in,
                    'through_gap': through_gap,
                    'at_chosen': {'planted': 1, 'recovered': 1, 'false_link': 0, 'missed': 0},
                    'at_pair_threshold': None}

        def curve_paths(model_path):
            model_path = Path(model_path)
            return (model_path.with_name(model_path.stem + '_threshold_curve.csv'),
                    model_path.with_name(model_path.stem + '_threshold_curve_runs.csv'))

        def write_curve(curve_in, pooled_in, model_path):
            paths = curve_paths(model_path)
            for path in paths:
                path.write_text('threshold\n')
            calls['write_curve'].append(paths)
            return paths

        patcher = mock.patch.multiple(threshold_mod, load_scene=load_scene,
                                      crossfit_scenes=crossfit_scenes,
                                      candidate_thresholds=candidate_thresholds,
                                      pipeline_curve=pipeline_curve,
                                      pool_curve=lambda c: pooled,
                                      choose_pipeline_threshold=choose, summary=summary,
                                      curve_paths=curve_paths, write_curve=write_curve)
        patcher.start()
        self.addCleanup(patcher.stop)
        return calls

    def test_pipeline_rule_plumbing(self):
        """v006: the pipeline rule loads one holdout_<curve_horizon> scene per sweep, runs
        the curve with the fitted model, records the pair-level value, writes the curve
        beside the model and ties the overlay's dummy probability to the threshold."""
        calls = self._fake_threshold_module(chosen=0.3)
        params = replace(FAST, threshold_rule='pipeline', curve_horizon=10, through_gap=8,
                         max_candidates=50)
        out = self.tmp / 'models' / 'p.joblib'
        overlay = self.tmp / 'cfg' / 'p.yaml'
        m = train.train_command(self.sweeps, out, params, 'salt', 0.4, overlay)
        self.assertEqual(m.threshold_rule, 'pipeline')
        self.assertEqual(m.threshold, 0.3)
        self.assertIsNotNone(m.pair_threshold)
        self.assertTrue(0 < m.pair_threshold <= 1)
        self.assertEqual(m.threshold_summary['chosen'], 0.3)
        self.assertEqual(m.hyperparameters['threshold_rule'], 'pipeline')
        self.assertIn('pipeline rule', m.hyperparameters['note'])
        self.assertEqual([c[0] for c in calls['load_scene']],
                         [Path(s) / 'holdout_10' for s in self.sweeps])
        self.assertEqual(calls['load_scene'][0][1:], ('salt', 0.4))
        self.assertEqual(calls['candidate_thresholds'], [((m.n_train,), (m.n_train,), 50)])
        n_folds = m.hyperparameters['n_splits_used']
        self.assertEqual(calls['pipeline_curve'], [(2 * n_folds, NAMES, (0.1, 0.3, 0.9))])
        self.assertEqual([c[2] for c in calls['crossfit']], [n_folds, n_folds])
        self.assertEqual(set(calls['crossfit'][0][1].values()), set(range(n_folds)))
        self.assertEqual(m.hyperparameters['pair_target_reached'], m.hyperparameters['target_reached'])
        self.assertEqual(calls['choose'], [8])
        self.assertEqual(calls['summary'], [(0.3, 8, m.pair_threshold)])
        self.assertEqual(len(calls['write_curve']), 1)
        for path in calls['write_curve'][0]:
            self.assertTrue(path.is_file())
            self.assertEqual(path.parent, out.parent)
        cfg = load_config(overlay)
        self.assertEqual((cfg.learned_min_probability, cfg.learned_unmatched_probability),
                         (0.3, 0.3))
        loaded = scorer.load_scorer(out)
        self.assertEqual(loaded.manifest.to_json(), m.to_json())
        # metrics and the per-gap CSV are reported at the chosen threshold
        table, _ = train.collect_training_rows(self.sweeps, 'salt', 0.4)
        X_test, y_test, _ = train.split_folds(table)['test']
        p_test = train.calibrated_probability(loaded.hgb, loaded.calibrator, X_test)
        self.assertEqual(m.test_metrics, train.metrics(p_test, y_test, 0.3))
        # existing curve files are outputs too: refused without --force, replaced with it
        with self.assertRaises(FileExistsError) as ctx:
            train.train_command(self.sweeps, out, params, 'salt', 0.4, None)
        self.assertIn('threshold_curve', str(ctx.exception))
        train.train_command(self.sweeps, out, params, 'salt', 0.4, None, force=True)

    def test_pipeline_rule_ignores_pair_level_refusals(self):
        """Under the pipeline rule an unreachable pair-level target is recorded, not refused."""
        self._fake_threshold_module(chosen=0.2)
        params = replace(FAST, threshold_rule='pipeline', target_precision=1.0, curve_horizon=10,
                         through_gap=8)
        out = self.tmp / 'models' / 'q.joblib'
        with mock.patch.object(train, 'target_reached', return_value=False):
            m = train.train_command(self.sweeps, out, params, 'salt', 0.4, None)
        self.assertFalse(m.hyperparameters['target_reached'])
        self.assertEqual(m.threshold, 0.2)
        with self.assertRaises(ValueError):
            with mock.patch.object(train, 'target_reached', return_value=False):
                train.train_command(self.sweeps, self.tmp / 'models' / 'r.joblib', FAST,
                                    'salt', 0.4, None)

    def test_pipeline_rule_needs_the_curve_horizon_run(self):
        self._fake_threshold_module()
        params = replace(FAST, threshold_rule='pipeline', curve_horizon=30, through_gap=30)
        with self.assertRaises(FileNotFoundError) as ctx:
            train.train_command(self.sweeps, self.tmp / 'models' / 's.joblib', params,
                                'salt', 0.4, None)
        self.assertIn('holdout_30', str(ctx.exception))
        self.assertIn(str(self.sweeps[0]), str(ctx.exception))
        self.assertFalse((self.tmp / 'models' / 's.joblib').exists())

    def test_pair_oof_rule_unchanged_by_v006(self):
        """Golden: the default rule writes the same overlay keys as before v006 and records
        pair_threshold == threshold, no summary, and never touches the threshold module."""
        from gap_bridging import threshold as threshold_mod
        out = self.tmp / 'models' / 'g.joblib'
        overlay = self.tmp / 'cfg' / 'g.yaml'
        with mock.patch.object(threshold_mod, 'load_scene',
                               side_effect=AssertionError('pair_oof must not load scenes')):
            m = train.train_command(self.sweeps, out, FAST, 'salt', 0.4, overlay)
        self.assertEqual((m.threshold_rule, m.pair_threshold, m.threshold_summary),
                         ('pair_oof', m.threshold, {}))
        self.assertIn('out-of-fold', m.hyperparameters['note'])
        self.assertEqual(set(yaml.safe_load(overlay.read_text())),
                         {'cost_model', 'scorer_path', 'learned_min_probability'})
        self.assertFalse(any(p.exists() for p in threshold_mod.curve_paths(out)))
        # review items 3 and 6: a pair_oof retrain over a pipeline model removes the stale
        # dummy key from the overlay and the stale curve files beside the model
        self._fake_threshold_module(chosen=0.3)
        train.train_command(self.sweeps, out, replace(FAST, threshold_rule='pipeline',
                                                       curve_horizon=10, through_gap=8),
                            'salt', 0.4, overlay, force=True)
        self.assertTrue(all(p.exists() for p in threshold_mod.curve_paths(out)))
        self.assertIn('learned_unmatched_probability', yaml.safe_load(overlay.read_text()))
        with self.assertRaises(FileExistsError):
            train.train_command(self.sweeps, out, FAST, 'salt', 0.4, overlay)
        self.assertTrue(all(p.exists() for p in threshold_mod.curve_paths(out)))
        train.train_command(self.sweeps, out, FAST, 'salt', 0.4, overlay, force=True)
        self.assertFalse(any(p.exists() for p in threshold_mod.curve_paths(out)))
        self.assertNotIn('learned_unmatched_probability', yaml.safe_load(overlay.read_text()))

    def test_regression_defaults_are_sigmoid(self):
        """Review finding 3: isotonic puts the threshold at p = 1 (D-010); sigmoid is the default."""
        self.assertEqual(train.TrainParams().calibration, 'sigmoid')
        self.assertFalse(train.TrainParams().allow_degenerate_threshold)
        parser = argparse.ArgumentParser()
        train.add_arguments(parser)
        args = parser.parse_args(['--sweeps', 'a', '--out', 'm.joblib'])
        self.assertEqual((args.calibration, args.allow_degenerate_threshold), ('sigmoid', False))
        args = parser.parse_args(['--sweeps', 'a', '--out', 'm.joblib',
                                  '--allow-degenerate-threshold'])
        self.assertTrue(args.allow_degenerate_threshold)

    def _quiet(self, fn, *args):
        with contextlib.redirect_stdout(io.StringIO()):
            return fn(*args)

    def test_regression_degenerate_threshold_refused(self):
        out = self.tmp / 'iso.joblib'
        with mock.patch.object(train, 'choose_threshold', lambda p, y, t: 1.5):
            with self.assertRaisesRegex(ValueError, 'degenerate threshold.*--calibration sigmoid'):
                self._quiet(train.train_command, self.sweeps, out, FAST, 'salt', 0.4)
            self.assertFalse(out.exists() or scorer.manifest_path(out).exists())
            allowed = replace(FAST, allow_degenerate_threshold=True)
            m = self._quiet(train.train_command, self.sweeps, out, allowed, 'salt', 0.4)
        self.assertEqual(m.threshold, 1.0)
        self.assertTrue(out.is_file())
        self.assertTrue(m.hyperparameters['allow_degenerate_threshold'])

    def test_isotonic_on_separable_data_is_degenerate(self):
        """The real D-010 path: isotonic calibration of separable OOF scores gives p = 1."""
        iso = replace(FAST, calibration='isotonic')
        with self.assertRaisesRegex(ValueError, 'degenerate threshold 1.0'):
            self._quiet(train.train_command, self.sweeps, self.tmp / 'i.joblib', iso, 'salt', 0.4)
        m = self._quiet(train.train_command, self.sweeps, self.tmp / 'i.joblib',
                        replace(iso, allow_degenerate_threshold=True), 'salt', 0.4)
        self.assertEqual((m.threshold, m.hyperparameters['target_reached']), (1.0, True))
        m = self._quiet(train.train_command, self.sweeps, self.tmp / 's.joblib', FAST, 'salt', 0.4)
        self.assertLess(m.threshold, 1.0)

    def test_regression_unreachable_target_refused(self):
        """Review finding 8: a threshold whose OOF precision misses the target is refused."""
        out = self.tmp / 'low.joblib'
        with mock.patch.object(train, 'choose_threshold', lambda p, y, t: 0.0):
            with self.assertRaisesRegex(ValueError, 'unreachable'):
                self._quiet(train.train_command, self.sweeps, out, FAST, 'salt', 0.4)
            self.assertFalse(out.exists())
            allowed = replace(FAST, allow_degenerate_threshold=True)
            m = self._quiet(train.train_command, self.sweeps, out, allowed, 'salt', 0.4)
        self.assertFalse(m.hyperparameters['target_reached'])
        self.assertLess(m.oof_metrics['precision'], 1.0)

    def test_choose_threshold_fallback_clipped_admits_negative(self):
        """The fallback nextafter(max negative) above 1 clips to 1 and admits that negative."""
        p = np.array([0.2, 1.0])
        y = np.array([1, 0])
        t = min(max(train.choose_threshold(p, y, 1.0), train.THRESHOLD_FLOOR), 1.0)
        self.assertEqual(t, 1.0)
        self.assertFalse(train.target_reached(p, y, t, 1.0))
        self.assertTrue(train.target_reached(np.array([0.2, 0.9]), np.array([0, 1]), 0.9, 1.0))

    def test_no_test_fold(self):
        out = self.tmp / 'oof.joblib'
        with mock.patch.object(sys.modules[__name__], 'fake_fold', lambda original: 'train'):
            m = train.train_command(self.sweeps[:1], out, FAST, 'salt', 0.0, None, False)
        self.assertEqual((m.n_test, m.test_metrics), (0, {}))
        with open(train.metrics_csv_path(out)) as fh:
            self.assertEqual({r['fold'] for r in csv.DictReader(fh)}, {'oof'})
        json.loads(scorer.manifest_path(out).read_text())

    def test_manifest_records_training_profile(self):
        for sweep in self.sweeps:
            set_profile(sweep, 'short')
        out = self.tmp / 'short.joblib'
        m = train.train_command(self.sweeps, out, FAST, 'salt', 0.4, None, False)
        self.assertEqual(m.training_profile, 'short')
        self.assertEqual(json.loads(scorer.manifest_path(out).read_text())['training_profile'],
                         'short')
        self.assertEqual(scorer.load_scorer(out).manifest.training_profile, 'short')
        set_profile(self.sweeps[0], 'standard')
        with self.assertRaisesRegex(ValueError, 'hold-out profile'):
            train.train_command(self.sweeps, self.tmp / 'mixed.joblib', FAST, 'salt', 0.4,
                                None, False)
        self.assertFalse((self.tmp / 'mixed.joblib').exists())

    def test_deterministic(self):
        a = train.train_command(self.sweeps, self.tmp / 'a.joblib', FAST, 'salt', 0.4, None, False)
        b = train.train_command(self.sweeps, self.tmp / 'b.joblib', FAST, 'salt', 0.4, None, False)
        self.assertEqual(a.training_data_sha256, b.training_data_sha256)
        self.assertEqual(a.threshold, b.threshold)
        self.assertEqual(a.oof_metrics, b.oof_metrics)
        X, _, _ = separable(200, seed=4)
        np.testing.assert_array_equal(scorer.load_scorer(self.tmp / 'a.joblib').predict_proba(X),
                                      scorer.load_scorer(self.tmp / 'b.joblib').predict_proba(X))


# ============================================================
# TESTS: FEATURE SUBSETS (v005)
# ============================================================

NO_LENGTH = features.FEATURE_SETS['no_length']


class ThresholdRuleParamsTests(unittest.TestCase):
    """v006: TrainParams threshold-rule fields and the overlay's dummy probability."""

    def test_defaults_and_validation(self):
        d = train.TrainParams()
        self.assertEqual((d.threshold_rule, d.curve_horizon, d.through_gap, d.max_candidates),
                         ('pair_oof', 30, 30, 200))
        replace(d, threshold_rule='pipeline', curve_horizon=45, through_gap=30)
        for bad in (dict(threshold_rule='bogus'), dict(curve_horizon=0), dict(through_gap=0),
                    dict(max_candidates=1), dict(curve_horizon=10, through_gap=11)):
            with self.assertRaises(ValueError, msg=bad):
                replace(d, **bad)

    def test_cli_flags(self):
        parser = argparse.ArgumentParser()
        train.add_arguments(parser)
        args = parser.parse_args(['--sweeps', 'a', '--out', 'm.joblib', '--threshold-rule',
                                  'pipeline', '--curve-horizon', '45', '--through-gap', '30',
                                  '--max-candidates', '50'])
        with mock.patch.object(train, 'train_command') as cmd:
            train.run_from_args(args)
        params = cmd.call_args.args[2]
        self.assertEqual((params.threshold_rule, params.curve_horizon, params.through_gap,
                          params.max_candidates), ('pipeline', 45, 30, 50))
        with self.assertRaises(SystemExit):
            parser.parse_args(['--sweeps', 'a', '--out', 'm', '--threshold-rule', 'bogus'])
        default = parser.parse_args(['--sweeps', 'a', '--out', 'm'])
        self.assertEqual(default.threshold_rule, 'pair_oof')

    def test_overlay_dummy_probability(self):
        with tempfile.TemporaryDirectory() as tmp:
            overlay = Path(tmp) / 'o.yaml'
            model = Path(tmp) / 'm.joblib'
            train.write_overlay(overlay, model, 0.25, 'now')
            self.assertEqual(set(yaml.safe_load(overlay.read_text())),
                             {'cost_model', 'scorer_path', 'learned_min_probability'})
            before = overlay.read_text()
            train.write_overlay(overlay, model, 0.25, 'now', unmatched_probability=None)
            self.assertEqual(overlay.read_text(), before)
            train.write_overlay(overlay, model, 0.25, 'now', unmatched_probability=0.25)
            values = yaml.safe_load(overlay.read_text())
            self.assertEqual((values['learned_min_probability'],
                              values['learned_unmatched_probability']), (0.25, 0.25))
            cfg = load_config(overlay)
            self.assertEqual(cfg.learned_unmatched_probability, 0.25)
            train.write_overlay(overlay, model, 0.9, 'now')       # pair rule: key removed
            self.assertEqual(overlay.read_text(), before.replace('0.25', '0.9'))


class FeatureSubsetParamsTests(unittest.TestCase):

    def test_train_params_features(self):
        self.assertEqual(train.TrainParams().features, 'all')
        self.assertEqual(train.TrainParams().feature_names, NAMES)
        p = train.TrainParams(features='no_length')
        self.assertEqual(p.feature_names, NO_LENGTH)
        self.assertEqual(train.TrainParams(features='hand_cost,gap').feature_names,
                         ('gap', 'hand_cost'))
        self.assertEqual(train.TrainParams(features='hand_cost,gap').features, 'hand_cost,gap')
        json.dumps(train.asdict(p))                        # the spec string stays JSON-ready
        for bad in ('bogus', '', 'gap,gap', ('gap',)):
            with self.assertRaises(ValueError, msg=repr(bad)):
                train.TrainParams(features=bad)

    def test_classifier_constraints_follow_names(self):
        model = train._classifier(FAST, NO_LENGTH)
        self.assertEqual(list(model.monotonic_cst), list(features.monotonic_for(NO_LENGTH)))
        self.assertEqual(list(train._classifier(FAST).monotonic_cst),
                         list(features.monotonic_for(NAMES)))

    def test_fit_scorer_checks_width(self):
        X, y, groups = separable(300)
        sub = features.select_features(X, NO_LENGTH)
        hgb, _, p = train.fit_scorer(sub, y, groups, FAST, NO_LENGTH)
        self.assertEqual(hgb.n_features_in_, 20)
        self.assertEqual(list(hgb.monotonic_cst), list(features.monotonic_for(NO_LENGTH)))
        self.assertEqual(p.shape, y.shape)
        with self.assertRaises(AssertionError):
            train.fit_scorer(X, y, groups, FAST, NO_LENGTH)           # 28 columns for 20 names
        with self.assertRaises(AssertionError):
            train.fit_scorer(sub, y, groups, FAST)                    # 20 columns for 28 names
        with self.assertRaises(ValueError):
            train.fit_scorer(sub, y, groups, FAST, tuple(reversed(NO_LENGTH)))

    def test_cli_features(self):
        parser = argparse.ArgumentParser()
        train.add_arguments(parser)
        base = ['--sweeps', 'a', '--out', 'm.joblib']
        self.assertEqual(parser.parse_args(base).features, 'all')
        args = parser.parse_args(base + ['--features', 'no_length'])
        self.assertEqual(args.features, 'no_length')
        self.assertIn('no_length_no_speed', parser.format_help())
        with mock.patch.object(train, 'train_command') as command:
            train.run_from_args(args)
        params = command.call_args.args[2]
        self.assertEqual((params.features, params.feature_names), ('no_length', NO_LENGTH))
        with self.assertRaises(ValueError):
            train.run_from_args(parser.parse_args(base + ['--features', 'bogus']))


class FeatureSubsetDataTests(Patched):

    def test_split_folds_widths(self):
        table, _ = train.collect_training_rows([make_sweep(self.tmp)], 'salt', 0.4)
        full = train.split_folds(table)
        for names in features.FEATURE_SETS.values():
            folds = train.split_folds(table, names)
            self.assertEqual(set(folds), set(full))
            idx = list(features.check_feature_subset(names))
            for fold, (X, y, groups) in folds.items():
                self.assertEqual(X.shape, (y.size, len(names)))
                np.testing.assert_array_equal(X, full[fold][0][:, idx])
                np.testing.assert_array_equal(y, full[fold][1])
                np.testing.assert_array_equal(groups, full[fold][2])
        empty = train.split_folds(table.slice(0, 0), NO_LENGTH)
        self.assertEqual(empty['train'][0].shape, (0, 20))
        with self.assertRaises(ValueError):
            train.split_folds(table, tuple(reversed(NO_LENGTH)))


class DroppedColumnPropertyTests(unittest.TestCase):
    """A subset model never sees a dropped column: perturbing it leaves the OOF predictions."""

    @classmethod
    def setUpClass(cls):
        cls._patches = list(patched())
        for p in cls._patches:
            p.start()
        cls._tmp = tempfile.TemporaryDirectory()
        cls.table, _ = train.collect_training_rows([make_sweep(Path(cls._tmp.name), n_plants=40)],
                                                   'salt', 0.4)
        cls.params = replace(FAST, max_iter=20)
        cls.base = cls.oof(cls.table)

    @classmethod
    def tearDownClass(cls):
        for p in reversed(cls._patches):
            p.stop()
        cls._tmp.cleanup()

    @classmethod
    def oof(cls, table: pa.Table) -> np.ndarray:
        X, y, groups = train.split_folds(table, NO_LENGTH)['train']
        return train.fit_scorer(X, y, groups, cls.params, NO_LENGTH)[2]

    @settings(deadline=None, max_examples=8)
    @given(st.sampled_from(features.LENGTH_FEATURES), st.integers(0, 2**32 - 1),
           st.floats(0.0, 1.0))
    def test_property_dropped_column_ignored(self, name, seed, nan_fraction):
        rng = np.random.default_rng(seed)
        values = rng.uniform(0.0, 5000.0, self.table.num_rows)
        values[rng.uniform(size=values.size) < nan_fraction] = np.nan
        j = self.table.schema.get_field_index(name)
        column = pa.array([None if np.isnan(v) else float(v) for v in values], pa.float64())
        perturbed = self.table.set_column(j, name, column)
        np.testing.assert_array_equal(self.oof(perturbed), self.base)


class FeatureSubsetCommandTests(Patched):

    def test_end_to_end_no_length(self):
        sweeps = [make_sweep(self.tmp, seed=0, n_plants=60), make_sweep(self.tmp, seed=1, n_plants=60)]
        out = self.tmp / 'nolen' / 'scorer.joblib'
        params = replace(FAST, features='no_length')
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            m = train.train_command(sweeps, out, params, 'salt', 0.4, None, False)
        self.assertIn("features 'no_length' (20)", buf.getvalue())
        self.assertEqual(m.feature_names, NO_LENGTH)
        self.assertEqual(len(m.monotonic_cst), 20)
        self.assertEqual(m.monotonic_cst, features.monotonic_for(NO_LENGTH))
        self.assertEqual(m.feature_set, 'no_length')
        self.assertEqual(m.hyperparameters['features'], 'no_length')
        self.assertEqual(m.n_train + m.n_test, 2 * 184)
        d = json.loads(scorer.manifest_path(out).read_text())
        self.assertEqual((len(d['feature_names']), d['feature_set']), (20, 'no_length'))
        with open(train.metrics_csv_path(out)) as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(sorted(int(r['gap_frames']) for r in rows), sorted(PLANT_GAPS))
        loaded = scorer.load_scorer(out)
        self.assertEqual(loaded.hgb.n_features_in_, 20)
        self.assertEqual(loaded.feature_names, NO_LENGTH)
        self.assertEqual(loaded.column_indices, features.check_feature_subset(NO_LENGTH))
        X, _, _ = separable(50, seed=2)
        p = loaded.predict_proba(features.select_features(X, NO_LENGTH))
        self.assertEqual(p.shape, (X.shape[0],))
        with self.assertRaises(ValueError):
            loaded.predict_proba(X)
        # The default run records 'all' and all 28 names.
        with contextlib.redirect_stdout(io.StringIO()):
            full = train.train_command(sweeps, self.tmp / 'all.joblib', FAST, 'salt', 0.4, None,
                                       False)
        self.assertEqual((full.feature_names, full.feature_set), (NAMES, 'all'))


if __name__ == '__main__':
    unittest.main()
