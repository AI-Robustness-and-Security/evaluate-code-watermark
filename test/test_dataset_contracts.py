# Copyright 2024–2025 evaluate-code-watermark.
#
# Contract tests for dataset packing vs code-watermark reference strings.
# Continuous SynthID / Irwin–Hall smoke tests (no GPU model required).

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from detection.gof.irwin_hall import (
    irwin_hall_cdf,
    mean_g_cdf,
    transform_mean_g_to_uniform,
)
from evaluation.dataset import HumanEvalDataset, MBPPDataset
from evaluation.tools.dataset_contract_check import (
    GOLDEN_HUMANEVAL,
    GOLDEN_MBPP,
    assert_humaneval_reference_matches_code_watermark,
    assert_mbpp_reference_matches_code_watermark,
    code_watermark_humaneval_reference,
    code_watermark_mbpp_reference,
)


class TestDatasetContracts(unittest.TestCase):
    def test_humaneval_code_watermark_reference_string(self):
        ref = code_watermark_humaneval_reference(
            GOLDEN_HUMANEVAL["test"], GOLDEN_HUMANEVAL["entry_point"]
        )
        self.assertIn("check(add)", ref)
        self.assertTrue(ref.startswith("\n"))

    def test_humaneval_loader_eval_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "he.jsonl"
            path.write_text(json.dumps(GOLDEN_HUMANEVAL) + "\n", encoding="utf-8")
            ds = HumanEvalDataset(data_source=str(path), max_samples=1, strip_prompt=False)
            reference = ds.get_reference(0)
            self.assertEqual(reference["eval_mode"], "humaneval_check")
            assert_humaneval_reference_matches_code_watermark(reference)

    def test_mbpp_loader_eval_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mbpp.jsonl"
            path.write_text(json.dumps(GOLDEN_MBPP) + "\n", encoding="utf-8")
            ds = MBPPDataset(data_source=str(path), max_samples=1, few_shot=False)
            reference = ds.get_reference(0)
            self.assertEqual(reference["eval_mode"], "mbpp_asserts")
            assert_mbpp_reference_matches_code_watermark(
                reference, GOLDEN_MBPP["test_list"]
            )
            self.assertEqual(
                reference["test"], code_watermark_mbpp_reference(GOLDEN_MBPP["test_list"])
            )


class TestIrwinHallPIT(unittest.TestCase):
    def test_irwin_hall_bounds(self):
        self.assertEqual(irwin_hall_cdf(-1, 30), 0.0)
        self.assertEqual(irwin_hall_cdf(0, 30), 0.0)
        self.assertEqual(irwin_hall_cdf(30, 30), 1.0)
        self.assertEqual(irwin_hall_cdf(100, 30), 1.0)

    def test_mean_g_cdf_bounds(self):
        self.assertEqual(mean_g_cdf(-0.1, 30), 0.0)
        self.assertEqual(mean_g_cdf(0.0, 30), 0.0)
        self.assertEqual(mean_g_cdf(1.0, 30), 1.0)
        mid = mean_g_cdf(0.5, 30)
        self.assertGreater(mid, 0.4)
        self.assertLess(mid, 0.6)

    def test_transform_shape_and_range(self):
        depth = 5
        y = np.random.uniform(0, 1, size=(4, 10))
        u = transform_mean_g_to_uniform(y, depth=depth)
        self.assertEqual(u.shape, y.shape)
        self.assertTrue(np.all(u >= 0.0))
        self.assertTrue(np.all(u <= 1.0))


class TestSynthIDConfigContinuous(unittest.TestCase):
    def test_config_json_defaults(self):
        root = Path(__file__).resolve().parents[1]
        cfg = json.loads((root / "config" / "SynthID.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg.get("g_distribution"), "uniform")
        self.assertEqual(cfg.get("repeat_mask"), 0)
        self.assertEqual(len(cfg["keys"]), 30)


if __name__ == "__main__":
    unittest.main()
