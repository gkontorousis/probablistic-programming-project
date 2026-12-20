"""Small deterministic checks that require neither network access nor a model fit."""

import itertools
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.stats import dirichlet_multinomial

from src.allocation import (CAP, acquisition_table, allocate, posterior_table, replay_panels,
                            states, within_corpus)
from src.data import split_premises
from src.investigate import bootstrap_policy, calibration, resample_premises, state_paths
from src.units import mark_scores, read_scores, score_scale


class PredictionTests(unittest.TestCase):
    def test_joint_evidence_weighting(self):
        y = np.array([[3, 1, 0]])
        alpha = np.array([[9., 1., 3.], [2., 8., 1.], [2., 2., 2.]])
        mass = np.array([.05, .8, .15])
        q, joint, _, evidence = posterior_table(y, alpha, mass)
        w = mass * np.array([dirichlet_multinomial.pmf(y[0], a, 4) for a in alpha])
        self.assertAlmostEqual(evidence[0], w.sum())
        means = (alpha + y) / (alpha.sum(axis=1, keepdims=True) + 4)
        np.testing.assert_allclose(q[0], np.average(means, weights=w, axis=0))
        for k in range(3):
            updated = posterior_table(y + np.eye(3)[k], alpha, mass)[0]
            np.testing.assert_allclose(joint[0, k] / q[0, k], updated[0])

    def test_uniform_prediction_with_different_uncertainty(self):
        grid, step = states()
        for a in (1., 10.):
            q, gain, latent, entropy, _ = acquisition_table(grid, step, np.full((1, 3), a), np.ones(1))
            same = (a + 1) / (3 * a + 1)
            expected = same * np.log2(3 * same) + (1 - same) * np.log2(1.5 * (1 - same))
            np.testing.assert_allclose(q[0], 1/3)
            self.assertAlmostEqual(entropy[0], np.log2(3))
            if a == 1:
                self.assertAlmostEqual(latent[0], np.log2(3) - (1/2 + 1/3) / np.log(2))
            self.assertAlmostEqual(gain[0], expected)

    def test_score_units_preserve_probabilities_and_prevent_double_conversion(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "artifacts"
            folder.mkdir()
            path = folder / "calibration.csv"
            pd.DataFrame({"predicted": [np.log(2)], "realized": [-np.log(2)],
                          "probability": [.5]}).to_csv(path, index=False)
            converted = read_scores(path)
            np.testing.assert_allclose(converted.values, [[1., -1., .5]])
            mark_scores(folder)
            converted.to_csv(path, index=False)
            np.testing.assert_allclose(read_scores(path).values, converted.values)
            (folder.parent / "config.json").write_text('{"score_unit":"nats"}')
            with self.assertRaises(ValueError):
                score_scale(folder)

    def test_fifth_vote_integration(self):
        # Four neutral votes leave 96 positions. Enumerate every ordered pair.
        grid, step = states()
        q, gain, *_ = acquisition_table(grid, step, np.array([[2., 3., 4.]]), np.ones(1))
        counts = np.array([[43, 55, 2], [43, 55, 2]])
        with TemporaryDirectory() as tmp:
            calibration(counts, np.array([0, 1]), grid, step,
                        {"m": np.stack([q, q])}, {"m": np.stack([gain, gain])}, Path(tmp))
            frame = pd.read_csv(Path(tmp) / "calibration.csv")
        row = frame.query("source == 0 and prefix == '0-4-0'").iloc[0]
        remaining = np.repeat(np.arange(3), [43, 51, 2])
        idx = np.where((grid == [0, 4, 0]).all(axis=1))[0][0]
        exact = np.mean([np.log2(q[step[idx, a], b] / q[idx, b])
                         for a, b in itertools.permutations(remaining, 2)])
        self.assertAlmostEqual(row.realized, exact)


class AllocationTests(unittest.TestCase):
    def test_grouped_split_and_resampling(self):
        keys = np.repeat([f"p{i}" for i in range(20)], 2)
        source = np.repeat([0, 1], 20)
        train, dev = split_premises(source, keys)
        for mask in (train, dev, ~(train | dev)):
            np.testing.assert_array_equal(mask[::2], mask[1::2])
        weights = resample_premises(keys, source, repetitions=20)
        np.testing.assert_array_equal(weights[:, ::2], weights[:, 1::2])
        for s in (0, 1):
            np.testing.assert_array_equal(weights[:, source == s].sum(axis=1), 20)

    def test_panel_and_quotas(self):
        rng = np.random.default_rng(8)
        counts = rng.multinomial(100, [.3, .6, .1], size=11)
        available, hidden = replay_panels(counts, rng)
        bought = np.stack([(available == k).sum(axis=1) for k in range(3)], axis=1)
        np.testing.assert_array_equal(hidden + bought, counts)
        grid, step = states()
        source = np.repeat([0, 1], [4, 7])
        priorities = rng.random((2, len(grid)))
        for budget, state, depth in within_corpus(available, source, step, priorities, rng.random(11), rng):
            for s in (0, 1):
                self.assertEqual(depth[source == s].mean(), budget)
            np.testing.assert_array_equal(grid[state].sum(axis=1), depth)
            self.assertLessEqual(depth.max(), CAP)

    def test_accelerated_bootstrap_matches_queue_with_ties_and_copies(self):
        rng = np.random.default_rng(44)
        grid, step = states()
        for _ in range(12):
            source = np.repeat([0, 1], [5, 4])
            available = rng.integers(3, size=(len(source), CAP))
            ties = rng.random(len(source))
            scores = rng.integers(4, size=(2, len(grid)))
            paths = state_paths(available, step)
            np.testing.assert_array_equal(state_paths(available[:, :5], step), paths[:, :5])
            loss = rng.random(paths.shape)
            weights = rng.integers(4, size=(5, len(source)), dtype=np.int32)
            values = bootstrap_policy(scores[source[:, None], paths[:, :-1]], ties, loss, weights)
            for copies, value in zip(weights, values):
                ix = np.repeat(np.arange(len(source)), copies)
                ranks = np.argsort(ties[ix], kind="stable").argsort()
                result = allocate(available[ix], source[ix], step, scores, ranks, rng)
                depth = next(d for budget, _, d in result if budget == 5)
                expected = np.mean(loss[ix, depth-1] - loss[ix, 4])
                self.assertAlmostEqual(value, expected)


if __name__ == "__main__":
    unittest.main()

