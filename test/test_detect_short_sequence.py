# Copyright 2024–2025 evaluate-code-watermark.
#
# Detectors must skip (invalid / score=None) when the hash/n-gram window
# is empty, not crash or invent a dummy score.

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import torch

from watermark.base import min_detect_context_len, unscored_detection
from watermark.exp_edit.exp_edit import EXPEdit
from watermark.its_edit.its_edit import ITSEdit
from watermark.kgw.kgw import KGW
from watermark.pf.pf import PF
from watermark.sweet.sweet import SWEET
from watermark.unbiased.unbiased import UnbiasedWatermark


class _Tok:
    """Tokenizer stub: ``n_tokens`` ids, or empty for blank text."""

    def __init__(self, n_tokens: int):
        self.n_tokens = n_tokens

    def __call__(self, text, return_tensors=None, add_special_tokens=False, **kwargs):
        n = 0 if not (text or "").strip() else self.n_tokens
        ids = torch.arange(n, dtype=torch.long)
        if return_tensors == "pt":
            return {"input_ids": ids.unsqueeze(0)}
        return {"input_ids": ids.tolist()}

    def encode(self, text, return_tensors=None, add_special_tokens=False, **kwargs):
        n = 0 if not (text or "").strip() else self.n_tokens
        ids = torch.arange(n, dtype=torch.long)
        if return_tensors == "pt":
            return ids.unsqueeze(0)
        return ids.tolist()


def _attach(obj, **config_kwargs):
    tok = config_kwargs.pop("tokenizer")
    obj.config = SimpleNamespace(generation_tokenizer=tok, device="cpu", **config_kwargs)
    obj.utils = MagicMock()
    return obj


class TestUnscoredHelper(unittest.TestCase):
    def test_dict_contract(self):
        out = unscored_detection(True)
        self.assertTrue(out["invalid"])
        self.assertIsNone(out["score"])
        self.assertFalse(out["is_watermarked"])

    def test_tuple_contract(self):
        self.assertEqual(unscored_detection(False), (False, None))

    def test_min_detect_context_len(self):
        self.assertEqual(min_detect_context_len(SimpleNamespace(ngram_len=5)), 5)
        self.assertEqual(min_detect_context_len(SimpleNamespace(ngram=8)), 8)
        self.assertEqual(min_detect_context_len(SimpleNamespace(prefix_length=1)), 1)
        self.assertIsNone(min_detect_context_len(SimpleNamespace()))


class TestKGWShortDetect(unittest.TestCase):
    def test_skips_when_len_le_prefix(self):
        kgw = _attach(KGW.__new__(KGW), tokenizer=_Tok(1), prefix_length=1, z_threshold=4.0)
        out = kgw.detect_watermark("x", return_dict=True)
        self.assertTrue(out["invalid"])
        kgw.utils.score_sequence.assert_not_called()

    def test_scores_when_long_enough(self):
        kgw = _attach(KGW.__new__(KGW), tokenizer=_Tok(3), prefix_length=1, z_threshold=4.0)
        kgw.utils.score_sequence.return_value = (1.5, [])
        out = kgw.detect_watermark("hello world", return_dict=True)
        self.assertFalse(out.get("invalid", False))
        self.assertEqual(out["score"], 1.5)
        kgw.utils.score_sequence.assert_called_once()


class TestSWEETShortDetect(unittest.TestCase):
    def test_skips_when_len_le_prefix(self):
        sweet = _attach(
            SWEET.__new__(SWEET),
            tokenizer=_Tok(1),
            prefix_length=1,
            z_threshold=4.0,
            entropy_threshold=0.9,
        )
        sweet.config.generation_model = MagicMock()
        out = sweet.detect_watermark("x", return_dict=True)
        self.assertTrue(out["invalid"])
        sweet.utils.calculate_entropy.assert_not_called()

    def test_skips_when_entropy_filters_all(self):
        sweet = _attach(
            SWEET.__new__(SWEET),
            tokenizer=_Tok(5),
            prefix_length=1,
            z_threshold=4.0,
            entropy_threshold=0.9,
        )
        sweet.config.generation_model = MagicMock()
        sweet.utils.calculate_entropy.return_value = [-10000.0, 0.1, 0.1, 0.1, 0.1]
        out = sweet.detect_watermark("hello world", return_dict=True)
        self.assertTrue(out["invalid"])
        sweet.utils.score_sequence.assert_not_called()


class TestUnbiasedShortDetect(unittest.TestCase):
    def test_skips_when_len_le_prefix(self):
        ub = _attach(
            UnbiasedWatermark.__new__(UnbiasedWatermark),
            tokenizer=_Tok(3),
            prefix_length=5,
            p_threshold=0.05,
        )
        out = ub.detect_watermark("x", return_dict=True)
        self.assertTrue(out["invalid"])
        ub.utils.score_sequence.assert_not_called()
        ub.utils.cc_history.clear.assert_called()


class TestPFShortDetect(unittest.TestCase):
    def test_skips_when_len_le_ngram(self):
        pf = _attach(PF.__new__(PF), tokenizer=_Tok(4), ngram=8)
        out = pf.detect_watermark("x", return_dict=True)
        self.assertTrue(out["invalid"])
        pf.utils.get_scores_by_t.assert_not_called()


class TestEditEmptyDetect(unittest.TestCase):
    def test_expedit_skips_empty(self):
        exp = _attach(EXPEdit.__new__(EXPEdit), tokenizer=_Tok(0))
        out = exp.detect_watermark("   ", return_dict=True)
        self.assertTrue(out["invalid"])
        exp.utils.one_run.assert_not_called()

    def test_itsedit_skips_empty(self):
        its = _attach(ITSEdit.__new__(ITSEdit), tokenizer=_Tok(0), key=0)
        out = its.detect_watermark("", return_dict=True)
        self.assertTrue(out["invalid"])


if __name__ == "__main__":
    unittest.main()
