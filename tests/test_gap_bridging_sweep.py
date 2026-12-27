"""Tests for gap-bridging WP-D: radius fit, horizon sweep, hold-out CSVs and figures."""
from __future__ import annotations

import contextlib
import csv
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

from hypothesis import given, settings, strategies as st
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'tests'))

import bridge_gaps  # noqa: E402
from gap_bridging import figures, fit, holdout, pipeline  # noqa: E402
from gap_bridging.config import BridgeConfig, load_config  # noqa: E402
from gap_bridging_fixtures import make_observations, straight_crab  # noqa: E402

DEMO_DIR = ROOT / 'demo/crab_cam2_2_middle_300'
DEMO = DEMO_DIR / 'observations.parquet'
VIDEO = DEMO_DIR / 'Crab_Cam_2_2.frames_014250_014549.mp4'
YAML = ROOT / 'configs/tracking/gap_bridging_v001.yaml'


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def track_table(tracks: list[np.ndarray], frames: list[np.ndarray] | None = None) -> pa.Table:
    """Minimal observation table: one accepted tracklet per (n,2) position array."""
    columns = {'tracklet_id': [], 'frame': [], 'accepted_for_tracking': [], 'body_x': [],
               'body_y': []}
    for i, xy in enumerate(tracks):
        f = np.arange(len(xy)) if frames is None else frames[i]
        columns['tracklet_id'] += [f't{i:04d}'] * len(xy)
        columns['frame'] += [int(v) for v in f]
        columns['accepted_for_tracking'] += [True] * len(xy)
        columns['body_x'] += xy[:, 0].tolist()
        columns['body_y'] += xy[:, 1].tolist()
    return pa.table(columns)


def read_csv(path: Path) -> list[dict]:
    with open(path, newline='') as handle:
        return list(csv.DictReader(handle))


def sweep_scene() -> pa.Table:
    """Six slow, far-apart straight crabs over 60 frames; crab 1 misses frames 20-23."""
    crabs = [straight_crab(c, 0, 60, (300.0 + 600.0 * c, 400.0 + 300.0 * (c % 2)),
                           (0.4 * (-1) ** c, 0.3)) for c in range(1, 7)]
    return make_observations(crabs, drop_frames={1: [20, 21, 22, 23]})


def nonempty(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


# --------------------------------------------------------------------------- #
# Fit
# --------------------------------------------------------------------------- #
class FitTests(unittest.TestCase):
    """Displacement quantiles and the r0 + k sqrt(dt) fit."""

    @unittest.skipUnless(DEMO.exists(), 'demo parquet not present')
    def test_demo_fit_reproduces_committed_yaml(self):
        quantiles = fit.displacement_quantiles(pq.read_table(DEMO))
        result = fit.fit_radius(quantiles)
        cfg = load_config(YAML)
        self.assertEqual(quantiles.num_rows, 60)
        self.assertEqual(round(result['radius_r0_px'], 2), cfg.radius_r0_px)
        self.assertEqual(round(result['radius_k_px'], 2), cfg.radius_k_px)
        self.assertEqual(round(result['radius_k_px'], 2), BridgeConfig().radius_k_px)

    @unittest.skipUnless(DEMO.exists(), 'demo parquet not present')
    def test_fit_command_writes_loadable_overlay(self):
        with tempfile.TemporaryDirectory() as tmp:
            overlay = Path(tmp) / 'radius.yaml'
            code = bridge_gaps.main(['fit', '--observations', str(DEMO), '--write-yaml',
                                     str(overlay)])
            self.assertEqual(code, 0)
            cfg = load_config(overlay)
        self.assertEqual((cfg.radius_r0_px, cfg.radius_k_px), (0.0, 3.73))

    def test_diffusive_crabs_recover_k(self):
        # 2D Gaussian steps with per-axis sigma: |X(dt)| is Rayleigh with scale
        # sigma sqrt(dt), so its 99th percentile is sigma sqrt(-2 ln 0.01) sqrt(dt).
        sigma, rng = 1.5, np.random.default_rng(3)
        tracks = [np.cumsum(rng.normal(0.0, sigma, (400, 2)), axis=0) for _ in range(60)]
        result = fit.fit_radius(fit.displacement_quantiles(track_table(tracks), max_dt=30))
        k_true = sigma * math.sqrt(-2.0 * math.log(0.01))
        self.assertLess(abs(result['radius_k_px'] - k_true) / k_true, 0.10)
        self.assertLess(result['radius_r0_px'], 0.1 * k_true)

    def test_broken_tracklets_are_ignored(self):
        still = np.zeros((50, 2))
        jumpy = np.c_[np.arange(50.0) * 100.0, np.zeros(50)]
        frames = [np.arange(50), np.r_[np.arange(25), np.arange(26, 51)]]
        quantiles = fit.displacement_quantiles(track_table([still, jumpy], frames), max_dt=5,
                                               min_samples=10)
        self.assertEqual(quantiles['quantile'].to_pylist(), [0.0] * 5)
        self.assertEqual(quantiles['n'].to_pylist(), [50 - dt for dt in range(1, 6)])

    @settings(deadline=None, max_examples=25)
    @given(st.floats(0.0, 10.0), st.floats(0.0, 10.0))
    def test_exact_curve_is_recovered(self, r0, k):
        dt = np.arange(1, 31)
        quantiles = pa.table({'dt': dt, 'quantile': r0 + k * np.sqrt(dt), 'n': [500] * 30},
                             schema=fit.QUANTILE_SCHEMA)
        result = fit.fit_radius(quantiles)
        self.assertAlmostEqual(result['radius_r0_px'], r0, delta=1e-6)
        self.assertAlmostEqual(result['radius_k_px'], k, delta=1e-6)
        self.assertLess(result['rmse'], 1e-6)


# --------------------------------------------------------------------------- #
# Sweep
# --------------------------------------------------------------------------- #
class SweepTests(unittest.TestCase):
    """CLI sweep with hold-out on a synthetic scene at two horizons."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls._tmp.name)
        cls.path = tmp / 'observations.parquet'
        pq.write_table(sweep_scene(), cls.path)
        cls.out = tmp / 'sweep'
        cls.args = ['sweep', '--observations', str(cls.path), '--out', str(cls.out),
                    '--max-gaps', '5,2', '--holdout', '--holdout-gaps', '1,2,3',
                    '--per-gap', '1', '--flicker', '1']
        cls.code = bridge_gaps.main(cls.args)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_directories(self):
        self.assertEqual(self.code, 0)
        for horizon in (2, 5):
            run = self.out / f'max_gap_{horizon}'
            self.assertTrue(nonempty(run / 'GAP_BRIDGING_COMPLETE.json'))
            holdout = self.out / f'holdout_{horizon}'
            self.assertTrue(nonempty(holdout / f'holdout_{horizon}.json'))
            self.assertTrue(nonempty(holdout / 'bridged' / 'links.parquet'))

    def test_summary_rows(self):
        rows = read_csv(self.out / bridge_gaps.SUMMARY_NAME)
        self.assertEqual([int(r['max_gap']) for r in rows], [2, 5])
        self.assertEqual(list(rows[0]), list(bridge_gaps.SUMMARY_COLUMNS))
        short, full = rows
        # The 4-frame gap of crab 1 is bridged only at horizon 5.
        self.assertEqual((int(short['links']), int(full['links'])), (0, 1))
        self.assertEqual((int(short['trajectories']), int(full['trajectories'])), (7, 6))
        self.assertEqual(int(full['interpolated']), 4)
        self.assertEqual(int(full['interpolated_high']), 4)
        # Every planted gap is scored at every horizon (C1): at horizon 2 the
        # 3-frame plant is a miss, not left out.
        self.assertEqual((int(short['holdout_planted']), int(full['holdout_planted'])), (3, 3))
        self.assertAlmostEqual(float(short['holdout_recall']), 2.0 / 3.0)
        self.assertEqual(float(full['holdout_recall']), 1.0)
        for row in rows:
            self.assertEqual(float(row['holdout_precision']), 1.0)
            self.assertEqual(int(row['decision_linked']), int(row['links']))
            # Six 60-frame crabs, all identities; nothing to recover at the ends.
            self.assertEqual((int(row['spurious']), int(row['n_recovered_tail']),
                              int(row['claw_side_refusals'])), (0, 0, 0))
            self.assertEqual(int(row['identity_starts']), int(row['identity_starts_filtered']))
            self.assertEqual(float(row['mean_length_filtered']), float(row['mean_length']))
            self.assertEqual(int(row['holdout_decoy_planted']), 0)
        # Five 60-frame crabs are eligible: the plants take 3, the flicker
        # singletons what is left, best effort; none ends spurious.
        self.assertEqual((int(short['holdout_flicker_planted']),
                          int(full['holdout_flicker_planted'])), (2, 2))
        self.assertEqual(int(full['holdout_flicker_spurious']), 0)
        self.assertEqual(int(short['identity_starts']), 1)    # crab 1's second tracklet

    def test_holdout_by_gap(self):
        rows = read_csv(self.out / bridge_gaps.BY_GAP_NAME)
        self.assertEqual([(int(r['max_gap']), int(r['gap'])) for r in rows],
                         [(2, 1), (2, 2), (2, 3), (5, 1), (5, 2), (5, 3)])
        self.assertEqual(list(rows[0]), list(bridge_gaps.BY_GAP_COLUMNS))
        for row in rows:
            beyond = int(row['gap']) > int(row['max_gap'])        # planted beyond the horizon
            self.assertEqual((int(row['planted']), int(row['recovered']), int(row['missed']),
                              int(row['false_link'])), (1, 0 if beyond else 1, int(beyond), 0))
            self.assertEqual(int(row['flicker_recovered']), int(row['flicker_planted']))
            self.assertEqual(int(row['flicker_spurious']), 0)
        self.assertEqual(sum(int(r['flicker_planted']) for r in rows), 4)

    def test_figures(self):
        fig_dir = self.out / bridge_gaps.FIGURES_DIR
        for name in ('sweep', 'holdout', 'radius_fit', 'start_curve'):
            self.assertTrue(nonempty(fig_dir / f'{name}.pdf'), name)
            self.assertTrue(nonempty(fig_dir / f'{name}.png'), name)
        self.assertEqual(list(fig_dir.glob('bridges_*.png')), [])   # no video for the scene

    def test_refuses_overwrite(self):
        self.assertEqual(bridge_gaps.main(self.args), 1)

    def test_pool_cli(self):
        # Pooling one sweep twice doubles every count; precision stays 1.0 at every
        # gap, so the rule picks the highest horizon.
        out = self.out / 'pooled'
        code = bridge_gaps.main(['pool', '--sweeps', str(self.out), str(self.out),
                                 '--out', str(out)])
        self.assertEqual(code, 0)
        by_gap = read_csv(out / bridge_gaps.POOLED_GAP_NAME)
        single = read_csv(self.out / bridge_gaps.BY_GAP_NAME)
        self.assertEqual(list(by_gap[0]), list(bridge_gaps.POOLED_GAP_COLUMNS))
        for pooled, row in zip(by_gap, single):
            self.assertEqual(int(pooled['planted']), 2 * int(row['planted']))
            self.assertEqual(int(pooled['recovered']), 2 * int(row['recovered']))
        horizons = read_csv(out / bridge_gaps.POOLED_HORIZON_NAME)
        self.assertEqual([(int(r['max_gap']), r['rule_pass']) for r in horizons],
                         [(2, 'True'), (5, 'True')])
        self.assertEqual(bridge_gaps.main(['pool', '--sweeps', str(self.out), '--out', str(out)]),
                         1)                                  # refuses to overwrite
        chosen, _ = bridge_gaps.pool([self.out], out, force=True)
        self.assertEqual(chosen, 5)


class CliCompatibilityTests(unittest.TestCase):
    """The v001 invocation without a subcommand still means ``run``."""

    def test_default_subcommand(self):
        args = bridge_gaps.parse_args(['--observations', 'a.parquet', '--out', 'b', '--max-gap', '3'])
        self.assertEqual((args.command, args.max_gap, args.force), ('run', 3, False))

    def test_explicit_subcommands(self):
        self.assertEqual(bridge_gaps.parse_args(['fit', '--observations', 'a']).max_dt, 60)
        args = bridge_gaps.parse_args(['sweep', '--observations', 'a', '--out', 'b'])
        self.assertEqual(args.max_gaps, [5, 10, 15, 30, 45, 60])
        self.assertEqual(args.holdout_gaps, [1, 2, 3, 5, 10, 15, 20, 30, 45, 60])
        self.assertEqual((args.per_gap, args.seed, args.holdout), (8, 0, False))
        self.assertEqual((args.decoys, args.flicker), (0, 0))
        args = bridge_gaps.parse_args(['sweep', '--observations', 'a', '--out', 'b',
                                       '--decoys', '4', '--flicker', '2'])
        self.assertEqual((args.decoys, args.flicker), (4, 2))
        args = bridge_gaps.parse_args(['export', '--bridged', 'r', '--out', 'w',
                                       '--max-gap-frames', '15'])
        self.assertEqual((args.command, args.max_gap_frames, args.crop_size), ('export', 15, 256))

    def test_export_subcommand(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            path = tmp / 'observations.parquet'
            pq.write_table(sweep_scene(), path)
            self.assertEqual(bridge_gaps.main(['run', '--observations', str(path), '--out',
                                               str(tmp / 'run')]), 0)
            self.assertEqual(bridge_gaps.main(['export', '--bridged', str(tmp / 'run'),
                                               '--out', str(tmp / 'weak')]), 0)
            weak = pq.read_table(tmp / 'weak' / 'weak_labels.parquet')
            self.assertEqual(weak.num_rows, 4)                 # crab 1's 4-frame gap
            self.assertEqual(bridge_gaps.main(['export', '--bridged', str(tmp / 'run'),
                                               '--out', str(tmp / 'weak')]), 1)   # exists
            self.assertEqual(bridge_gaps.main(['export', '--bridged', str(tmp / 'none'),
                                               '--out', str(tmp / 'w2')]), 1)


# --------------------------------------------------------------------------- #
# Rendered bridges
# --------------------------------------------------------------------------- #
@unittest.skipUnless(DEMO.exists() and VIDEO.exists(), 'demo parquet or video not present')
class BridgeFigureTests(unittest.TestCase):
    """fig_bridges renders long demo bridges from the video."""

    def test_demo_pages(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            pipeline.run(DEMO, tmp / 'run', BridgeConfig(max_gap=15))
            pages = figures.fig_bridges(tmp / 'run' / 'observations.parquet', VIDEO,
                                        tmp / 'figures' / 'bridges', n=2, min_gap=10)
            self.assertGreaterEqual(len(pages), 1)
            for page in pages:
                self.assertEqual(page.suffix, '.png')
                self.assertTrue(nonempty(page))
            none = figures.fig_bridges(tmp / 'run' / 'observations.parquet', VIDEO,
                                       tmp / 'figures' / 'none', min_gap=16)
            self.assertEqual(none, [])


if __name__ == '__main__':
    unittest.main()


# --------------------------------------------------------------------------- #
# v004: sweep -> train -> compare -> run (learned) through the CLI
# --------------------------------------------------------------------------- #
def training_scene() -> pa.Table:
    """Sixteen long crabs (80 frames) each shadowed 6 px away by a neighbour broken every
    fourth frame: the hold-out plants gaps in the long crabs and the neighbours' many
    starts supply candidate pairs that are negatives for the scorer."""
    crabs, drops = [], {}
    for p in range(16):
        origin = (300.0 + 450.0 * (p % 4), 400.0 + 400.0 * (p // 4))
        vel = (0.5 * (-1) ** p, 0.3)
        crabs.append(straight_crab(2 * p + 1, 0, 80, origin, vel))
        crabs.append(straight_crab(2 * p + 2, 0, 80, (origin[0], origin[1] + 6.0), vel))
        drops[2 * p + 2] = list(range(3 + (p % 4), 80, 4))
    return make_observations(crabs, drop_frames=drops)


class TrainCompareCliTests(unittest.TestCase):
    """The v004 chain on a synthetic scene: two sweeps with exported features, training,
    comparison on the test fold, and a learned run honouring ``--margin`` (D-005)."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls._tmp.name)
        cls.path = tmp / 'observations.parquet'
        pq.write_table(training_scene(), cls.path)
        cls.sweeps = []
        for seed in (1, 2):
            out = tmp / f'sweep_{seed}'
            code = bridge_gaps.main(['sweep', '--observations', str(cls.path), '--out', str(out),
                                     '--max-gaps', '3,5', '--holdout', '--holdout-gaps', '1,2,3',
                                     '--per-gap', '3', '--flicker', '1', '--seed', str(seed),
                                     '--no-figures'])
            assert code == 0
            cls.sweeps.append(out)
        cls.model = tmp / 'models' / 'scorer.joblib'
        cls.overlay = tmp / 'models' / 'learned.yaml'
        cls.train_code = bridge_gaps.main(['train', '--sweeps', *map(str, cls.sweeps), '--out',
                                           str(cls.model), '--write-config', str(cls.overlay),
                                           '--n-splits', '2', '--min-samples-leaf', '2'])

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_sweep_exports_features_by_default(self):
        for out in self.sweeps:
            for horizon in (3, 5):
                self.assertTrue(nonempty(out / f'holdout_{horizon}' / 'bridged' / 'pair_features.parquet'))

    def test_train_writes_model_manifest_and_overlay(self):
        from gap_bridging import scorer as scorer_mod
        self.assertEqual(self.train_code, 0)
        self.assertTrue(nonempty(self.model))
        manifest = json.loads(scorer_mod.manifest_path(self.model).read_text())
        self.assertEqual(tuple(manifest['feature_names']), tuple(__import__('gap_bridging.features', fromlist=['x']).FEATURE_NAMES))
        cfg = load_config(self.overlay)
        self.assertEqual(cfg.cost_model, 'learned')
        self.assertEqual(Path(cfg.scorer_path), self.model.resolve())
        self.assertAlmostEqual(cfg.learned_min_probability, manifest['threshold'])
        scorer = scorer_mod.load_scorer(self.model)
        self.assertEqual(scorer.threshold, manifest['threshold'])

    def test_compare_cli_writes_tables_and_verdicts(self):
        tmp = Path(self._tmp.name)
        out = tmp / 'compare'
        variant = ','.join(map(str, self.sweeps))
        code = bridge_gaps.main(['compare', '--variant', f'current={variant}',
                                 '--variant', f'again={variant}', '--out', str(out),
                                 '--fold', 'all', '--through-gap', '3',
                                 '--docs', str(out / 'comparison.md')])
        self.assertEqual(code, 0)
        for name in ('comparison_by_gap.csv', 'comparison_by_horizon.csv', 'promotion.json',
                     'comparison.md'):
            self.assertTrue(nonempty(out / name), name)
        verdicts = json.loads((out / 'promotion.json').read_text())
        text = json.dumps(verdicts)
        self.assertIn('"ok": true', text)
        self.assertNotIn('"ok": false', text)
        self.assertIn('again', text)

    def test_regression_D005_margin_sets_learned_margin(self):
        self.assertEqual(self.train_code, 0)
        tmp = Path(self._tmp.name)
        markers = {}
        for margin in (None, '0.7'):
            out = tmp / f'learned_{margin}'
            extra = ['--margin', margin] if margin else []
            code = bridge_gaps.main(['run', '--observations', str(self.path), '--out', str(out),
                                     '--config', str(self.overlay), *extra])
            self.assertEqual(code, 0)
            markers[margin] = json.loads((out / 'GAP_BRIDGING_COMPLETE.json').read_text())
        self.assertEqual(markers[None]['gate']['cost_model'], 'learned')
        self.assertEqual(markers[None]['gate']['minimum_cost_margin'], 0.0)
        self.assertEqual(markers['0.7']['gate']['minimum_cost_margin'], 0.7)
        self.assertEqual(markers['0.7']['config']['learned_margin'], 0.7)
        self.assertEqual(markers['0.7']['config']['minimum_cost_margin_sqrt'],
                         BridgeConfig().minimum_cost_margin_sqrt)


    # ----- v006: pipeline threshold rule through the CLI -----

    def test_train_pipeline_threshold_rule_end_to_end(self):
        """`train --threshold-rule pipeline` scores the train-fold plants of each sweep's
        holdout_<curve-horizon> run through the real linker, writes the curve beside the
        model, records the pair-level value and ties the overlay's dummy probability."""
        import csv
        from gap_bridging import scorer as scorer_mod, threshold as threshold_mod
        tmp = Path(self._tmp.name)
        model = tmp / 'models' / 'pipeline.joblib'
        overlay = tmp / 'models' / 'pipeline.yaml'
        code = bridge_gaps.main(['train', '--sweeps', *map(str, self.sweeps), '--out',
                                 str(model), '--write-config', str(overlay), '--n-splits', '2',
                                 '--min-samples-leaf', '2', '--threshold-rule', 'pipeline',
                                 '--curve-horizon', '5', '--through-gap', '3',
                                 '--max-candidates', '12'])
        self.assertEqual(code, 0)
        manifest = scorer_mod.load_scorer(model).manifest
        self.assertEqual(manifest.threshold_rule, 'pipeline')
        self.assertIsNotNone(manifest.pair_threshold)
        summary = manifest.threshold_summary
        self.assertEqual(summary['chosen'], manifest.threshold)
        self.assertEqual(summary['through_gap'], 3)
        self.assertLessEqual(summary['n_candidates'], 12)
        self.assertEqual(summary['at_chosen']['false_link'], 0)
        self.assertGreater(summary['at_chosen']['recovered'], 0)
        pooled_path, runs_path = threshold_mod.curve_paths(model)
        self.assertTrue(nonempty(pooled_path) and nonempty(runs_path))
        with open(pooled_path) as fh:
            pooled = list(csv.DictReader(fh))
        thresholds = sorted({float(r['threshold']) for r in pooled})
        self.assertIn(manifest.threshold, thresholds)
        self.assertEqual(len(thresholds), summary['n_candidates'])
        # prefix-closed: no false link at any gap <= 3 for the chosen and every larger candidate;
        # precision 1.0 (recovered > 0) at the chosen one
        for r in pooled:
            if float(r['threshold']) >= manifest.threshold and int(r['gap_frames']) <= 3:
                self.assertEqual(int(r['false_link']), 0, r)
            if float(r['threshold']) == manifest.threshold and int(r['gap_frames']) <= 3:
                self.assertGreater(int(r['recovered']), 0, r)
        with open(runs_path) as fh:
            runs = {r['run'] for r in csv.DictReader(fh)}
        # cross-fitted: one run per (sweep, CV fold) holding train-fold plants
        self.assertTrue(all('#fold' in r for r in runs), runs)
        self.assertEqual({r.split('#fold')[0] for r in runs},
                         {str(s / 'holdout_5') for s in self.sweeps})
        cfg = load_config(overlay)
        self.assertEqual(cfg.cost_model, 'learned')
        self.assertEqual(cfg.learned_min_probability, manifest.threshold)
        self.assertEqual(cfg.learned_unmatched_probability, manifest.threshold)
        out = tmp / 'learned_pipeline_run'
        self.assertEqual(bridge_gaps.main(['run', '--observations', str(self.path), '--out',
                                           str(out), '--config', str(overlay)]), 0)
        marker = json.loads((out / 'GAP_BRIDGING_COMPLETE.json').read_text())
        self.assertEqual(marker['config']['learned_unmatched_probability'], manifest.threshold)


# --------------------------------------------------------------------------- #
# v004 fix wave: feature export only under the sqrt gate model
# --------------------------------------------------------------------------- #
class LinearSweepExportTests(unittest.TestCase):
    """``sweep --holdout`` exports pair features by default, but a linear (v001/v002)
    sweep must neither export nor fail (``features.pair_feature_table`` is sqrt-only)."""

    def test_regression_linear_holdout_sweep_runs_without_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            path = tmp / 'observations.parquet'
            pq.write_table(sweep_scene(), path)
            config = tmp / 'linear.yaml'
            config.write_text('gate_model: linear\n')
            out = tmp / 'sweep'
            code = bridge_gaps.main(['sweep', '--observations', str(path), '--out', str(out),
                                     '--config', str(config), '--max-gaps', '3',
                                     '--holdout', '--holdout-gaps', '1,2', '--per-gap', '1',
                                     '--no-figures'])
            self.assertEqual(code, 0)
            self.assertTrue(nonempty(out / 'holdout_3' / 'bridged' / 'links.parquet'))
            self.assertEqual(list(out.rglob('pair_features.parquet')), [])
            marker = json.loads((out / 'holdout_3' / 'bridged'
                                 / 'GAP_BRIDGING_COMPLETE.json').read_text())
            self.assertEqual(marker['gate']['gate_model'], 'linear')
            self.assertFalse(marker['config']['export_pair_features'])
            summary = json.loads((out / 'holdout_3' / 'holdout_3.json').read_text())
            self.assertNotIn('pair_features', summary['outputs'])

    def test_sweep_python_default_exports_like_the_cli(self):
        import inspect
        default = inspect.signature(bridge_gaps.sweep).parameters['export_features'].default
        self.assertIs(default, True)
        self.assertFalse(bridge_gaps.parse_args(['sweep', '--observations', 'o', '--out', 'w',
                                                 '--max-gaps', '3']).no_export_features)


# --------------------------------------------------------------------------- #
# v005: hold-out planting profile on the sweep CLI
# --------------------------------------------------------------------------- #
class SweepProfileTests(unittest.TestCase):
    """``sweep --profile short`` plants short halves; the default stays ``standard``."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls._tmp.name)
        cls.path = tmp / 'observations.parquet'
        pq.write_table(training_scene(), cls.path)
        cls.outs = {}
        for profile in ('standard', 'short'):
            out = tmp / profile
            extra = ['--profile', profile] if profile == 'short' else []
            code = bridge_gaps.main(['sweep', '--observations', str(cls.path), '--out', str(out),
                                     '--max-gaps', '3,5', '--holdout', '--holdout-gaps', '1,2,3',
                                     '--per-gap', '3', '--flicker', '1', '--seed', '1',
                                     '--no-figures', *extra])
            assert code == 0, profile
            cls.outs[profile] = out

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_truth_records_profile_and_csv_columns_unchanged(self):
        for profile, out in self.outs.items():
            truth = pq.read_table(out / 'holdout_5' / 'holdout_truth.parquet')
            self.assertEqual(set(truth['profile'].to_pylist()), {profile})
            summary = json.loads((out / 'holdout_5' / 'holdout_5.json').read_text())
            self.assertEqual(summary['profile']['name'], profile)
            rows = read_csv(out / bridge_gaps.BY_GAP_NAME)
            self.assertEqual(list(rows[0]), list(bridge_gaps.BY_GAP_COLUMNS))

    def test_regression_pool_refuses_mixed_profiles(self):
        # pool read only holdout_by_gap.csv, so seeds of different profiles pooled silently.
        std, short = self.outs['standard'], self.outs['short']
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'pooled'
            err = io.StringIO()
            with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                code = bridge_gaps.main(['pool', '--sweeps', str(std), str(short),
                                         '--out', str(out)])
            self.assertEqual(code, 1)
            self.assertIn('different hold-out profiles', err.getvalue())
            self.assertIn(str(std), err.getvalue())
            self.assertIn(str(short), err.getvalue())
            self.assertFalse(out.exists())
            with self.assertRaisesRegex(ValueError, "'standard'.*'short'"):
                bridge_gaps.pool([std, short], out)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(bridge_gaps.main(['pool', '--sweeps', str(short), str(short),
                                                   '--out', str(out)]), 0)
            self.assertTrue((out / bridge_gaps.POOLED_GAP_NAME).is_file())

    def test_profile_choices_are_holdout_profiles(self):
        parser = bridge_gaps.build_parser()
        sweep = next(a for a in parser._subparsers._group_actions[0].choices['sweep']._actions
                     if a.dest == 'profile')
        self.assertEqual(tuple(sweep.choices), holdout.PROFILES)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            bridge_gaps.parse_args(['sweep', '--observations', 'x', '--out', 'y',
                                    '--profile', 'bogus'])

    def test_short_profile_plants_short_halves(self):
        truth = pq.read_table(self.outs['short'] / 'holdout_5' / 'holdout_truth.parquet').to_pandas()
        plants = truth[truth.role == 'plant']
        self.assertTrue((plants[['left_frames', 'right_frames']].min(axis=1) <= 9).any())
        self.assertTrue(set(plants.category.dropna()) <= set(holdout.CATEGORIES))
        standard = pq.read_table(self.outs['standard'] / 'holdout_5' / 'holdout_truth.parquet').to_pandas()
        self.assertTrue(standard.category.isna().all())
        self.assertTrue((standard[['left_frames', 'right_frames']].min(axis=1) >= 3).all())


def test_regression_D020_sweep_default_holdout_gaps_immutable():
    """D-020: the sweep's default hold-out gaps are a tuple, so no call can mutate them."""
    import inspect
    default = inspect.signature(bridge_gaps.sweep).parameters['holdout_gaps'].default
    assert isinstance(default, tuple)
    assert default == bridge_gaps.DEFAULT_HOLDOUT_GAPS
