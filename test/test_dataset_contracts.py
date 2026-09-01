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
from evaluation.dataset import DS1000Dataset, HumanEvalDataset, HumanEvalPackDataset, MBPPDataset
from evaluation.tools.dataset_contract_check import (
    GOLDEN_HUMANEVAL,
    GOLDEN_HUMANEVALPACK,
    GOLDEN_HUMANEVALPACK_JAVA,
    GOLDEN_HUMANEVALPACK_JS,
    GOLDEN_MBPP,
    GOLDEN_MBPP_493,
    GOLDEN_MBPP_TRAIN,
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

    def test_humaneval_keeps_doctest_arrows(self):
        """code-watermark keeps >>> doctests; we must not trim them."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "he.jsonl"
            path.write_text(json.dumps(GOLDEN_HUMANEVAL) + "\n", encoding="utf-8")
            ds = HumanEvalDataset(data_source=str(path), max_samples=1, strip_prompt=True)
            prompt = ds.get_prompt(0)
            self.assertIn(">>>", prompt)
            self.assertIn(">>> add(1, 2)", prompt)
            reference = ds.get_reference(0)
            self.assertEqual(reference["eval_mode"], "humaneval_check")
            self.assertEqual(reference["task"], prompt)
            assert_humaneval_reference_matches_code_watermark(reference)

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

    def test_mbpp_few_shot_structure(self):
        with tempfile.TemporaryDirectory() as tmp:
            test_path = Path(tmp) / "mbpp.jsonl"
            train_path = Path(tmp) / "mbpp_train.jsonl"
            test_path.write_text(json.dumps(GOLDEN_MBPP) + "\n", encoding="utf-8")
            train_path.write_text(
                "\n".join(json.dumps(r) for r in GOLDEN_MBPP_TRAIN) + "\n",
                encoding="utf-8",
            )
            ds = MBPPDataset(
                data_source=str(test_path),
                train_data_source=str(train_path),
                max_samples=1,
                few_shot=True,
                few_shot_k=3,
            )
            prompt = ds.get_prompt(0)
            # 3 train shots each contain a closing """\n before code; target has one more.
            self.assertGreaterEqual(prompt.count('Your code should satisfy these tests:'), 4)
            self.assertIn(GOLDEN_MBPP["text"], prompt)
            self.assertIn("def mul", prompt)
            self.assertEqual(ds.get_reference(0)["eval_mode"], "mbpp_asserts")

    def test_mbpp_few_shot_accepts_hf_prompt_field(self):
        """HF mbpp/sanitized uses ``prompt`` instead of ``text``."""
        with tempfile.TemporaryDirectory() as tmp:
            test_row = {
                "task_id": 11,
                "prompt": "Write a function to remove characters.",
                "code": "def remove_Occ(s, ch):\n    return s\n",
                "test_list": ['assert remove_Occ("hello","l") == "heo"'],
            }
            train_rows = [
                {
                    "task_id": 100 + i,
                    "prompt": f"Train problem {i}.",
                    "code": f"def f{i}():\n    return {i}\n",
                    "test_list": [f"assert f{i}() == {i}"],
                }
                for i in range(3)
            ]
            test_path = Path(tmp) / "mbpp.jsonl"
            train_path = Path(tmp) / "mbpp_train.jsonl"
            test_path.write_text(json.dumps(test_row) + "\n", encoding="utf-8")
            train_path.write_text(
                "\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8"
            )
            ds = MBPPDataset(
                data_source=str(test_path),
                train_data_source=str(train_path),
                max_samples=1,
                few_shot=True,
                few_shot_k=3,
            )
            prompt = ds.get_prompt(0)
            self.assertIn(test_row["prompt"], prompt)
            self.assertIn("Train problem", prompt)

    def test_mbpp_task_493_uses_single_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            test_path = Path(tmp) / "mbpp.jsonl"
            test_path.write_text(json.dumps(GOLDEN_MBPP_493) + "\n", encoding="utf-8")
            ds = MBPPDataset(data_source=str(test_path), max_samples=1, few_shot=False)
            prompt = ds.get_prompt(0)
            self.assertIn("assert foo() == 2", prompt)
            self.assertNotIn("assert foo() == 0", prompt)
            self.assertNotIn("assert foo() == 1\n", prompt)
            # Full test_list still in reference for judging
            self.assertEqual(
                ds.get_reference(0)["test"],
                "\n".join(GOLDEN_MBPP_493["test_list"]),
            )

    def test_humanevalpack_requires_language(self):
        with self.assertRaises(ValueError):
            HumanEvalPackDataset(data_source="unused.jsonl", max_samples=1)

    def test_humanevalpack_instruct_vs_bare_task(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "hep.jsonl"
            path.write_text(json.dumps(GOLDEN_HUMANEVALPACK) + "\n", encoding="utf-8")
            ds = HumanEvalPackDataset(
                data_source=str(path), max_samples=1, language="cpp"
            )
            gen = ds.get_prompt(0)
            ref = ds.get_reference(0)
            self.assertNotEqual(gen, ref["task"])
            self.assertEqual(ref["task"], GOLDEN_HUMANEVALPACK["prompt"])
            self.assertTrue(gen.startswith(GOLDEN_HUMANEVALPACK["instruction"].strip()))
            self.assertIn(GOLDEN_HUMANEVALPACK["prompt"], gen)
            self.assertEqual(ref["generation_prompt"], gen)
            self.assertEqual(ref["eval_mode"], "humanevalpack")
            self.assertEqual(ref["language"], "cpp")

    def test_humanevalpack_java_and_js_goldens(self):
        for golden, lang in (
            (GOLDEN_HUMANEVALPACK_JAVA, "java"),
            (GOLDEN_HUMANEVALPACK_JS, "js"),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / f"{lang}.jsonl"
                path.write_text(json.dumps(golden) + "\n", encoding="utf-8")
                ds = HumanEvalPackDataset(
                    data_source=str(path), max_samples=1, language=lang
                )
                ref = ds.get_reference(0)
                self.assertEqual(ref["task"], golden["prompt"])
                self.assertEqual(ref["language"], lang)
                self.assertTrue(
                    ds.get_prompt(0).startswith(golden["instruction"].strip())
                )

    def test_ds1000_judger_passes_completion_only(self):
        from evaluation.tools.text_quality_analyzer import DS1000Judger

        class _FakeProblem:
            def test(self, gen):
                return gen == "ans = 1"

        judger = DS1000Judger({"R": _FakeProblem()})
        ref = {
            "eval_mode": "ds1000_harness",
            "task": "PRE\n",
            "reference_code": "R",
        }
        self.assertEqual(judger.analyze("  ans = 1  ", ref), 1)
        self.assertEqual(judger.analyze("nope", ref), 0)

    def test_ds1000_judger_restores_cwd_after_test_failure(self):
        import os
        import tempfile

        from evaluation.tools.text_quality_analyzer import DS1000Judger

        class _ChdirAndRaise:
            def test(self, _gen):
                os.chdir(tempfile.gettempdir())
                raise RuntimeError("harness failure")

        judger = DS1000Judger({"R": _ChdirAndRaise()})
        ref = {
            "eval_mode": "ds1000_harness",
            "task": "PRE\n",
            "reference_code": "R",
        }
        cwd_before = os.getcwd()
        self.assertEqual(judger.analyze("x", ref), 0)
        self.assertEqual(os.getcwd(), cwd_before)

    def test_ds1000_rejects_jsonl_data_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ds.jsonl"
            path.write_text("{}\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                DS1000Dataset(data_source=str(path), max_samples=1)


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
