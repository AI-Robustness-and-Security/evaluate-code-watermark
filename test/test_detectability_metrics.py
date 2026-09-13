# Copyright 2024–2025 evaluate-code-watermark.
#
# RQ2 metric polarity, AUROC, and threshold rules.

from __future__ import annotations

import math
import unittest

from evaluation.tools.success_rate_calculator import (
    DynamicThresholdSuccessRateCalculator,
    FundamentalSuccessRateCalculator,
    auroc,
    compute_rq2_metrics,
    find_code_start,
    get_roc_auc,
    get_tpr,
)


class TestAUROC(unittest.TestCase):
    def test_perfect_separation(self):
        self.assertEqual(auroc([3.0, 4.0, 5.0], [0.0, 1.0, 2.0]), 1.0)

    def test_all_ties(self):
        self.assertEqual(auroc([1.0, 1.0], [1.0, 1.0]), 0.5)

    def test_inverted_ranks_low_auroc(self):
        # Higher score wrongly assigned to unWM
        self.assertLess(auroc([0.0, 1.0], [4.0, 5.0]), 0.2)


class TestCodeWatermarkROC(unittest.TestCase):
    """Match code-watermark get_roc_auc / get_tpr semantics."""

    def test_get_tpr_at_fpr(self):
        human = [0.0, 0.1, 0.2, 0.3]
        machine = [2.0, 3.0, 4.0, 5.0]
        auc, fpr, tpr, _ = get_roc_auc(human, machine)
        self.assertEqual(auc, 1.0)
        self.assertEqual(get_tpr(fpr, tpr, 0.0), 1.0)
        self.assertEqual(get_tpr(fpr, tpr, 0.01), 1.0)

    def test_dynamic_target_fpr_uses_roc_tpr(self):
        calc = DynamicThresholdSuccessRateCalculator(
            labels=["TPR", "FPR", "F1", "ACC"],
            rule="target_fpr",
            target_fpr=0.01,
        )
        out = calc.calculate([2.0, 3.0, 4.0, 5.0], [0.0, 0.1, 0.2, 0.3])
        self.assertIn("roc_auc", out)
        self.assertEqual(out["roc_auc"], 1.0)
        self.assertLessEqual(out["FPR"], 0.01 + 1e-9)
        self.assertEqual(out["TPR"], 1.0)

    def test_reverse_pvalue_style(self):
        # Lower p = watermarked → reverse=True
        calc = DynamicThresholdSuccessRateCalculator(
            labels=["TPR", "FPR"],
            rule="target_fpr",
            target_fpr=0.01,
            reverse=True,
        )
        out = calc.calculate([1e-6, 1e-5, 1e-4], [0.4, 0.5, 0.6])
        self.assertEqual(out["roc_auc"], 1.0)
        self.assertEqual(out["TPR"], 1.0)
        self.assertLessEqual(out["FPR"], 0.01 + 1e-9)

    def test_fundamental_reverse_threshold(self):
        fund = FundamentalSuccessRateCalculator(
            labels=["TPR", "FPR"], reverse=True
        )
        out = fund.calculate([0.01, 0.02], [0.5, 0.6], threshold=0.1)
        self.assertEqual(out["TPR"], 1.0)
        self.assertEqual(out["FPR"], 0.0)

    def test_find_code_start(self):
        prefix = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
        code = [5, 6, 7, 8, 9, 10, 11, 12, 99]
        self.assertEqual(find_code_start(prefix, code, n=5), 4)
        self.assertEqual(find_code_start(prefix, [99] * 10, n=5), -1)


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


class TestThresholdMode(unittest.TestCase):
    def test_fixed_uses_fundamental_cut(self):
        from argparse import Namespace
        from experiments.run_detectability import compute_detectability_metrics

        args = Namespace(
            threshold_mode="fixed",
            fixed_threshold=0.52,
            rule="best",
            target_fpr=0.01,
        )
        wm = [0.6, 0.55, 0.4]
        un = [0.3, 0.4, 0.51]
        m = compute_detectability_metrics(args, wm, un, watermark=None, reverse=False)
        self.assertEqual(m["threshold_mode"], "fixed")
        self.assertEqual(m["threshold"], 0.52)
        self.assertEqual(m["threshold_source"], "cli")
        self.assertAlmostEqual(m["TPR"], 2 / 3)
        self.assertAlmostEqual(m["FPR"], 0.0)

    def test_dynamic_keeps_rule(self):
        from argparse import Namespace
        from experiments.run_detectability import compute_detectability_metrics

        args = Namespace(
            threshold_mode="dynamic",
            fixed_threshold=None,
            rule="best",
            target_fpr=0.01,
        )
        m = compute_detectability_metrics(
            args, [2.0, 3.0], [0.0, 0.1], watermark=None, reverse=False
        )
        self.assertEqual(m["threshold_mode"], "dynamic")
        self.assertEqual(m["rule"], "best")
        self.assertIn("threshold", m)


class TestDetectabilityJsonFilename(unittest.TestCase):
    def test_includes_model_slug(self):
        from argparse import Namespace
        from experiments.run_detectability import detectability_json_filename

        args = Namespace(
            algorithm="SynthID",
            dataset="humaneval",
            model="Qwen/Qwen2.5-Coder-7B-Instruct",
            attack="none",
            detector="native",
            gof_test="kuiper",
            threshold_mode="fixed",
            rule="best",
            target_fpr=0.01,
            prompt_mode="completion",
            temperature=0.2,
            top_p=0.95,
        )
        name = detectability_json_filename(args, {"threshold": 0.52})
        self.assertEqual(
            name,
            "SynthID_humaneval_Qwen2.5-Coder-7B-Instruct_none_native_fixed0.52.json",
        )

    def test_instruct_suffix_and_hf_id(self):
        from argparse import Namespace
        from experiments.run_detectability import detectability_json_filename

        args = Namespace(
            algorithm="KGW",
            dataset="humaneval",
            model="bigcode/starcoder2-7b",
            attack="none",
            detector="native",
            gof_test="kuiper",
            threshold_mode="dynamic",
            rule="target_fpr",
            target_fpr=0.01,
            prompt_mode="instruct",
        )
        name = detectability_json_filename(args, {})
        self.assertEqual(
            name,
            "KGW_humaneval_starcoder2-7b_none_native_target_fpr0.01_instruct.json",
        )

    def test_includes_humanevalpack_language(self):
        from argparse import Namespace
        from experiments.run_detectability import detectability_json_filename

        args = Namespace(
            algorithm="SynthID",
            dataset="humanevalpack",
            model="bigcode/starcoder2-7b",
            attack="none",
            detector="native",
            gof_test="kuiper",
            threshold_mode="dynamic",
            rule="target_fpr",
            target_fpr=0.01,
            prompt_mode="completion",
            language="cpp",
            library=None,
        )
        name = detectability_json_filename(args, {})
        self.assertEqual(
            name,
            "SynthID_humanevalpack-cpp_starcoder2-7b_none_native_target_fpr0.01.json",
        )

    def test_temperature_suffix_for_non_default(self):
        from argparse import Namespace
        from experiments.run_detectability import detectability_json_filename

        args = Namespace(
            algorithm="EXPEdit",
            dataset="mbpp",
            model="infly/OpenCoder-1.5B-Instruct",
            attack="none",
            detector="native",
            gof_test="kuiper",
            threshold_mode="dynamic",
            rule="target_fpr",
            target_fpr=0.01,
            prompt_mode="completion",
            language=None,
            library=None,
            temperature=1.0,
            top_p=0.95,
        )
        name = detectability_json_filename(args, {})
        self.assertEqual(
            name,
            "EXPEdit_mbpp_OpenCoder-1.5B-Instruct_none_native_target_fpr0.01_T1.json",
        )


class TestDs1000Canonicalize(unittest.TestCase):
    def test_library_keys(self):
        from evaluation.tools.ds1000_harness import canonicalize_library

        self.assertIsNone(canonicalize_library(None))
        self.assertIsNone(canonicalize_library("all"))
        self.assertEqual(canonicalize_library("numpy"), "Numpy")
        with self.assertRaises(ValueError):
            canonicalize_library("seaborn")


class TestOctopackPrep(unittest.TestCase):
    def test_cpp_strips_main_and_adds_includes(self):
        from evaluation.tools.humanevalpack_eval import (
            IMPORT_HELPER_CPP,
            prepare_octopack_programs,
        )

        self.assertNotIn("boost/any.hpp", "\n".join(IMPORT_HELPER_CPP))

        prog = "int add(int a, int b) { return a + b; }\nint main() { return 0; }\n"
        out = prepare_octopack_programs([prog], "cpp")[0]
        self.assertIn("#include<vector>", out)
        self.assertIn("int add", out)
        self.assertNotIn("int main", out)

    def test_java_strips_empty_main_class(self):
        from evaluation.tools.humanevalpack_eval import prepare_octopack_programs

        prog = "class Solution { int x; }\npublic class Main {\n    }\n"
        out = prepare_octopack_programs([prog], "java")[0]
        self.assertNotIn("public class Main", out)


if __name__ == "__main__":
    unittest.main()
