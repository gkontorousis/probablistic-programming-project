"""Deterministic checks for the report. No network or model fit is needed."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import pymc as pm
from scipy.special import gammaln, logit, logsumexp
from scipy.stats import dirichlet_multinomial

from src.data import split_premises
from src.models import mixture_prior, single_prior
from src.prediction import empirical_prior, fitted_prior, posterior_table, prediction_tables
from src.scoring import compare, pair_losses, partition_panels, resample_premises
from src.units import mark_scores, read_scores, score_scale


class TrainingTests(unittest.TestCase):
    def test_collapsed_likelihoods_match_dirichlet_multinomial(self):
        # Repeated panels, a unanimous panel and both corpora exercise the two
        # different ways the training code groups terms in the likelihood.
        counts = np.array([[100, 0, 0], [31, 44, 25], [0, 42, 58], [31, 44, 25], [15, 40, 45]])
        source = np.array([0, 0, 1, 0, 1])
        log_coefficient = (gammaln(101) - gammaln(counts + 1).sum(axis=1)).sum()

        def log_likelihood(build, point):
            with pm.Model() as model:
                build(counts, source)
                logp = model.compile_logp(vars=model.potentials, mode="FAST_COMPILE")
            # The PyMC potentials omit the data-only factor M(c) from Eq. (5).
            return logp(point) + log_coefficient

        alpha = np.array([[.2, 1.3, .86], [.71, 1.2, .41]])
        actual = log_likelihood(single_prior, {"log_a": np.log(alpha)})
        expected = dirichlet_multinomial.logpmf(counts, alpha[source], 100).sum()
        self.assertAlmostEqual(actual, expected, places=10)

        w = np.array([.17, .67])
        center = np.array([[.32, -1.5], [.4, -.78]])
        gap = np.array([[.22, 1.1], [.72, .16]])
        neutral = np.array([[.25, .91], [.86, .37]])
        actual = log_likelihood(mixture_prior, dict(center=center, neutral=neutral,
                                                    gap_log__=np.log(gap), w_logodds__=logit(w)))
        alpha = np.empty((2, 2, 3))
        for s in (0, 1):
            for z, sign in enumerate([1, -1]):
                b, d, u = center[s, z], gap[s, z], neutral[s, z]
                alpha[s, z] = np.exp([b + sign*d, u, b - sign*d])
        logp = dirichlet_multinomial.logpmf(counts[:, None, :], alpha[source], 100)
        expected = logsumexp(logp, b=np.column_stack([w, 1-w])[source], axis=1).sum()
        self.assertAlmostEqual(actual, expected, places=10)


class PredictionTests(unittest.TestCase):
    def test_single_dirichlet(self):
        y = np.array([[5, 0, 0], [2, 2, 1]])
        alpha = np.array([[1., 3., 2.]])
        q = posterior_table(y, alpha, np.ones(1))
        np.testing.assert_allclose(q, (alpha + y) / 11)

    def test_draws_and_components_reweighted_jointly(self):
        # Two draws with distinct component weights, plus a second corpus.
        a = np.array([[[9., 1., 3.], [2., 8., 1.]], [[2., 2., 2.], [1., 2., 8.]]])
        w = np.array([[.2, .8], [.75, .25]])
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "mixture.npz"
            np.savez(path, alpha=np.stack([a, 2*a], axis=1), mass=np.stack([w, w], axis=1))
            table = prediction_tables({"mixture": fitted_prior(path)})["mixture"]
        for s in (0, 1):
            alpha = (s + 1) * a.reshape(-1, 3)
            for e in range(6):
                for n in range(6 - e):
                    y = np.array([e, n, 5-e-n])
                    weights = w.ravel() * dirichlet_multinomial.pmf(y, alpha, 5)
                    means = (alpha + y) / (alpha.sum(axis=1, keepdims=True) + 5)
                    expected = np.average(means, weights=weights, axis=0)
                    np.testing.assert_allclose(table[s, e, n], expected, rtol=1e-12)

    def test_empirical_prior_is_corpus_specific_and_smoothed(self):
        counts = np.array([[50, 20, 30], [60, 40, 0], [13, 11, 76]])
        priors = empirical_prior(counts, np.array([1, 0, 1]))
        np.testing.assert_array_equal(priors[0][0], [[60.5, 40.5, 0.5]])
        np.testing.assert_array_equal(priors[1][0], counts[[0, 2]] + 0.5)
        np.testing.assert_array_equal(priors[1][1], [1, 1])


class EvaluationTests(unittest.TestCase):
    def test_grouped_split_and_resampling(self):
        keys = np.repeat([f"p{i}" for i in range(20)], 2)
        source = np.repeat([0, 1], 20)
        train, dev = split_premises(source, keys)
        for mask, size in zip((train, dev, ~(train | dev)), (24, 8, 8)):
            np.testing.assert_array_equal(mask[::2], mask[1::2])
            self.assertEqual(mask.sum(), size)
        weights = resample_premises(keys, source, repetitions=20)
        np.testing.assert_array_equal(weights[:, ::2], weights[:, 1::2])
        for s in (0, 1):
            np.testing.assert_array_equal(weights[:, source == s].sum(axis=1), 20)

    def test_partition_uses_first_five_and_last_eighty(self):
        counts = np.array([[24, 51, 25], [30, 10, 60]])
        revealed, hidden = partition_panels(counts, np.random.default_rng(1000))
        rng = np.random.default_rng(1000)
        for i, row in enumerate(counts):
            votes = rng.permutation(np.repeat(np.arange(3), row))
            np.testing.assert_array_equal(revealed[i], np.bincount(votes[:5], minlength=3))
            np.testing.assert_array_equal(hidden[i], np.bincount(votes[20:], minlength=3))
            np.testing.assert_array_equal(row - revealed[i] - hidden[i],
                                          np.bincount(votes[5:20], minlength=3))

    def test_fixed_forecast_in_bits(self):
        table = np.full((2, 6, 6, 3), np.nan)
        table[0, 1, 2] = [.5, .25, .25]
        table[1, 4, 1] = [.125, .125, .75]
        losses = pair_losses(table, np.array([0, 1]), np.array([[1, 2, 2], [4, 1, 0]]),
                             np.array([[40, 40, 0], [80, 0, 0]]))
        np.testing.assert_allclose(losses, [1.5, 3.0])

    def test_paired_bootstrap_matches_literal_copies(self):
        counts = np.array([[50, 20, 30], [30, 35, 35], [60, 20, 20], [5, 70, 25]])
        source = np.array([0, 0, 0, 1])
        keys = np.array(["a", "a", "b", "c"])
        tables = prediction_tables({
            name: [(np.array([alpha]), np.ones(1))] * 2 for name, alpha in
            [("source", [1., 2., 3.]), ("mixture", [2., 1., 1.]), ("empirical", [3., 1., 1.])]
        })
        # Resampling a twice gives five pairs, resampling b twice gives three.
        weights = np.array([[2, 2, 0, 1], [0, 0, 2, 1]])
        with TemporaryDirectory() as tmp, patch("src.scoring.SEEDS", range(3)), \
                patch("src.scoring.resample_premises", return_value=weights):
            compare(counts, source, keys, tables, Path(tmp))
            boot = np.load(Path(tmp) / "bootstrap.npy")
            results = pd.read_csv(Path(tmp) / "intervals.csv")
        for seed in range(3):
            y, h = partition_panels(counts, np.random.default_rng(seed))
            scores = np.array([pair_losses(table, source, y, h) for table in tables.values()])
            for j, copies in enumerate([[0, 1, 2, 3], [0, 1, 0, 1, 3], [2, 2, 3]]):
                np.testing.assert_allclose(boot[seed, j], np.diff(scores[:, copies].mean(axis=1)))
        np.testing.assert_allclose(results.mcse, boot[:, 0].std(axis=0, ddof=1) / np.sqrt(3))
        np.testing.assert_allclose(results[["low", "high"]].values.T,
                                   np.quantile(boot[:, 1:].mean(axis=0), [.025, .975], axis=0))

    def test_units_prevent_double_conversion(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "artifacts"
            folder.mkdir()
            path = folder / "contrasts.csv"
            pd.DataFrame({"loss": [np.log(2)], "snli": [0], "mnli": [2*np.log(2)],
                          "seed": [1000]}).to_csv(path, index=False)
            converted = read_scores(path)
            np.testing.assert_allclose(converted.values, [[1., 0., 2., 1000]])
            mark_scores(folder)
            converted.to_csv(path, index=False)
            np.testing.assert_allclose(read_scores(path).values, converted.values)
            (folder.parent / "config.json").write_text('{"score_unit":"nats"}')
            with self.assertRaises(ValueError):
                score_scale(folder)


if __name__ == "__main__":
    unittest.main()
