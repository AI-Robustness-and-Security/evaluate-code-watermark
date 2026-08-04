# Copyright 2024–2025 evaluate-code-watermark.
#
# RQ2 metric polarity, AUROC, and threshold rules.

from __future__ import annotations

import math
import unittest

from evaluation.tools.success_rate_calculator import (
    DynamicThresholdSuccessRateCalculator,
    auroc,
    compute_rq2_metrics,
)


class TestAUROC(unittest.TestCase):
    def test_perfect_separation(self):
        self.assertEqual(auroc([3.0, 4.0, 5.0], [0.0, 1.0, 2.0]), 1.0)

    def test_all_ties(self):
        self.assertEqual(auroc([1.0, 1.0], [1.0, 1.0]), 0.5)

    def test_inverted_ranks_low_auroc(self):
        # Higher score wrongly assigned to unWM
        self.assertLess(auroc([0.0, 1.0], [4.0, 5.0]), 0.2)


class TestDynamicThreshold(unittest.TestCase):
    def test_target_fpr_perfect(self):
        calc = DynamicThresholdSuccessRateCalculator(
            labels=["TPR", "FPR", "F1", "ACC"],
            rule="target_fpr",
            target_fpr=0.01,
        )
        out = calc.calculate([2.0, 3.0, 4.0, 5.0], [0.0, 0.1, 0.2, 0.3])
        self.assertIn("threshold", out)
        self.assertLessEqual(out["FPR"], 0.01 + 1e-9)
        self.assertEqual(out["TPR"], 1.0)

    def test_best_f1_not_primary_semantics(self):
        calc = DynamicThresholdSuccessRateCalculator(
            labels=["TPR", "FPR", "F1"],
            rule="best",
        )
        out = calc.calculate([1.0, 2.0, 3.0], [0.0, 0.5, 2.5])
        self.assertGreaterEqual(out["F1"], 0.0)
        self.assertIn("threshold", out)


class TestPValueShapedScores(unittest.TestCase):
    """Unbiased / EXPEdit / ITSEdit: p-values must be transformed to -log(p)."""

    def test_raw_pvalue_polarity_wrong_gives_high_fpr(self):
        # Historical bug: p-values with higher=WM → FPR can hit 1.0
        p_wm = [10.0, 10.0, 1e-12, 2.0]
        p_un = [10.0, 10.0, 10.0, 7.0]
        calc = DynamicThresholdSuccessRateCalculator(
            labels=["TPR", "FPR"], rule="best"
        )
        bad = calc.calculate(p_wm, p_un)
        self.assertEqual(bad["FPR"], 1.0)

    def test_neglog_p_fixes_auroc_and_target_fpr(self):
        p_wm = [10.0, 10.0, 1e-12, 2.0]
        p_un = [10.0, 10.0, 10.0, 7.0]
        wm = [-math.log(max(p, 1e-300)) for p in p_wm]
        un = [-math.log(max(p, 1e-300)) for p in p_un]
        # Decisions at p_threshold=0.0005
        thr = 0.0005
        wm_dec = [p < thr for p in p_wm]
        un_dec = [p < thr for p in p_un]
        metrics = compute_rq2_metrics(
            wm, un, wm_dec, un_dec, target_fpr=0.01, fixed_threshold=thr
        )
        self.assertGreater(metrics["auroc"], 0.5)
        self.assertEqual(metrics["at_fixed_threshold"]["FPR"], 0.0)
        self.assertLessEqual(metrics["at_target_fpr"]["FPR"], 0.01 + 1e-9)
        # Must not be the inverted "everything positive" regime
        self.assertLess(metrics["at_target_fpr"]["FPR"], 1.0)

    def test_target_fpr_005_and_01(self):
        wm = [3.0, 2.5, 2.0, 1.5, 0.2]
        un = [0.1, 0.0, -0.1, -0.2, 1.2]
        m05 = compute_rq2_metrics(
            wm, un, [True] * 5, [False] * 5, target_fpr=0.05
        )
        m10 = compute_rq2_metrics(
            wm, un, [True] * 5, [False] * 5, target_fpr=0.1
        )
        self.assertEqual(m05["at_target_fpr"]["target_fpr"], 0.05)
        self.assertEqual(m10["at_target_fpr"]["target_fpr"], 0.1)
        self.assertLessEqual(m05["at_target_fpr"]["FPR"], 0.05 + 1e-9)
        self.assertLessEqual(m10["at_target_fpr"]["FPR"], 0.1 + 1e-9)


class TestRQ2Bundle(unittest.TestCase):
    def test_bundle_keys(self):
        m = compute_rq2_metrics(
            [1.0, 2.0],
            [0.0, 0.1],
            [True, True],
            [False, False],
            target_fpr=0.01,
            fixed_threshold=0.5,
            fixed_threshold_source="z_threshold",
        )
        self.assertEqual(m["score_polarity"], "higher_is_watermarked")
        self.assertIn("auroc", m)
        self.assertIn("at_target_fpr", m)
        self.assertIn("at_fixed_threshold", m)
        self.assertIn("at_best_f1", m)
        self.assertEqual(m["at_fixed_threshold"]["threshold_source"], "z_threshold")
        self.assertIn("note", m["at_best_f1"])


if __name__ == "__main__":
    unittest.main()
