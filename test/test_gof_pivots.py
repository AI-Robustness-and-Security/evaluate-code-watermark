"""GoF pivots and scores: Uniform under H0, shifted under H1 (synthetic, no model)."""
from __future__ import annotations

import unittest

import numpy as np
from scipy.stats import kstest

from detection.gof.pivots import (
    binomial_randomized_pit,
    expedit_pivot_matrix,
    interval_randomized_pit,
)
from detection.gof.scoring import SimulatedNull, empirical_log10_pvalue, gof_log10_pvalues, text_score


class RandomizedPitTests(unittest.TestCase):
    def test_binomial_pit_is_uniform_under_h0(self):
        rng = np.random.default_rng(0)
        counts = rng.binomial(30, 0.5, size=20000)
        y = binomial_randomized_pit(counts, 30, rng)
        self.assertGreater(kstest(y, "uniform").pvalue, 0.01)

    def test_binomial_pit_grows_with_the_count(self):
        rng = np.random.default_rng(1)
        low = binomial_randomized_pit(np.full(2000, 12), 30, rng)
        high = binomial_randomized_pit(np.full(2000, 20), 30, rng)
        self.assertLess(low.max(), high.min())

    def test_interval_pit_is_uniform_when_u_is_independent(self):
        rng = np.random.default_rng(2)
        a = rng.uniform(0, 0.9, size=20000)
        b = a + rng.uniform(0, 0.1, size=20000)
        u = rng.uniform(size=20000)
        y = interval_randomized_pit(u, a, b, rng)
        self.assertGreater(kstest(y, "uniform").pvalue, 0.01)

    def test_interval_pit_is_high_when_u_is_inside(self):
        rng = np.random.default_rng(3)
        a = rng.uniform(0, 0.9, size=2000)
        b = a + 0.05
        u = a + rng.uniform(0, 0.05, size=2000)
        y = interval_randomized_pit(u, a, b, rng)
        self.assertGreaterEqual(y.min(), 0.95 - 1e-12)


class ExpEditPivotTests(unittest.TestCase):
    def _sample(self, xi, shift, length, rng):
        tokens = []
        for t in range(length):
            probs = rng.dirichlet(np.full(xi.shape[1], 0.3))
            row = xi[(shift + t) % xi.shape[0]]
            tokens.append(int(np.argmax(row ** (1.0 / probs))))
        return np.array(tokens)

    def test_true_shift_has_the_smallest_p_value(self):
        rng = np.random.default_rng(4)
        xi = rng.uniform(size=(20, 40))
        tokens = self._sample(xi, shift=7, length=60, rng=rng)
        y = expedit_pivot_matrix(xi, tokens)
        self.assertEqual(y.shape[0], 20)
        log10p = gof_log10_pvalues(y, "fisher", SimulatedNull(n_null=500))
        self.assertEqual(int(np.argmin(log10p)), 7)

    def test_repeated_key_entries_are_dropped(self):
        xi = np.random.default_rng(5).uniform(size=(4, 10))
        tokens = np.array([1, 2, 3, 4, 1, 9, 3, 8])  # t=4 and t=6 repeat (row, token) of t=0, t=2
        self.assertEqual(expedit_pivot_matrix(xi, tokens).shape, (4, 6))


class ScoringTests(unittest.TestCase):
    def test_pvalues_are_calibrated_under_h0(self):
        rng = np.random.default_rng(6)
        null = SimulatedNull(n_null=4000, seed=1)
        y = rng.uniform(size=(400, 50))
        for test in ("fisher", "hc", "kuiper"):
            with self.subTest(test=test):
                p = 10 ** gof_log10_pvalues(y, test, null)
                self.assertLess(abs(np.mean(p <= 0.1) - 0.1), 0.05)

    def test_watermark_signal_lowers_pvalues(self):
        rng = np.random.default_rng(7)
        null = SimulatedNull(n_null=2000, seed=1)
        h0 = rng.uniform(size=(200, 60))
        h1 = rng.uniform(size=(200, 60)) ** 0.5  # pushed towards 1
        for test in ("fisher", "hc", "kuiper"):
            with self.subTest(test=test):
                self.assertLess(
                    np.median(gof_log10_pvalues(h1, test, null)),
                    np.median(gof_log10_pvalues(h0, test, null)),
                )

    def test_tail_extrapolation_is_monotone_past_the_null(self):
        null = np.sort(np.random.default_rng(8).exponential(size=5000))
        stats = np.linspace(0, 30, 200)
        log10p = empirical_log10_pvalue(stats, null)
        self.assertTrue(np.all(np.diff(log10p) <= 1e-12))
        self.assertLess(log10p[-1], np.log10(1 / 5001))

    def test_text_score_handles_empty_and_expedit_rows(self):
        null = SimulatedNull(n_null=200)
        self.assertEqual(text_score("SynthID", np.zeros(0), ["fisher"], null), {"fisher": None})
        rows = np.vstack([np.full(10, 0.5), np.full(10, 0.99)])
        score = text_score("EXPEdit", rows, ["fisher"], null)["fisher"]
        self.assertAlmostEqual(score, float(gof_log10_pvalues(rows[1], "fisher", null)[0]))


if __name__ == "__main__":
    unittest.main()
