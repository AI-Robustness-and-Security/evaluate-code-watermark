# Copyright 2024–2025 evaluate-code-watermark.
#
# Short code completions (< ngram_len) must not crash SynthID detection.

from __future__ import annotations

import unittest

import numpy as np
import torch

from watermark.synthid.detector import MeanDetector
from watermark.synthid.synthid import SynthIDLogitsProcessor, SynthIDUtils


class _MinimalSynthIDConfig:
    """Enough fields for SynthIDLogitsProcessor / Utils construction."""

    def __init__(self, g_distribution: str = "bernoulli"):
        self.device = "cpu"
        self.sampling_table_seed = 0
        self.ngram_len = 5
        self.keys = [1, 2, 3, 4]
        self.sampling_table_size = 256
        self.context_history_size = 8
        self.g_distribution = g_distribution
        self.watermark_mode = "non-distortionary"
        self.repeat_mask = 0
        self.num_leaves = 2
        self.top_k = -1
        self.temperature = 1.0


class TestSynthIDShortSequence(unittest.TestCase):
    def _processor(self, g_distribution: str = "bernoulli") -> SynthIDLogitsProcessor:
        cfg = _MinimalSynthIDConfig(g_distribution=g_distribution)
        return SynthIDLogitsProcessor(cfg, SynthIDUtils(cfg))

    def test_compute_g_values_short_bernoulli(self):
        proc = self._processor("bernoulli")
        # 2 tokens < ngram_len=5 (reproduces HumanEval "    pass" style failure)
        ids = torch.tensor([[10, 20]], dtype=torch.long)
        g = proc.compute_g_values(ids)
        self.assertEqual(tuple(g.shape), (1, 0, 4))

    def test_compute_g_values_short_uniform(self):
        proc = self._processor("uniform")
        ids = torch.tensor([[10, 20, 30]], dtype=torch.long)
        g = proc.compute_g_values(ids)
        self.assertEqual(tuple(g.shape), (1, 0, 4))

    def test_compute_g_values_long_enough(self):
        proc = self._processor("bernoulli")
        ids = torch.arange(10, dtype=torch.long).unsqueeze(0)
        g = proc.compute_g_values(ids)
        self.assertEqual(g.shape[0], 1)
        self.assertEqual(g.shape[1], 10 - 5 + 1)
        self.assertEqual(g.shape[2], 4)

    def test_mean_detector_empty_mask(self):
        det = MeanDetector()
        g = np.zeros((2, 0, 3), dtype=np.float64)
        mask = np.zeros((2, 0), dtype=np.float64)
        scores = det.detect(g, mask)
        self.assertEqual(scores.shape, (2,))
        self.assertTrue(np.allclose(scores, 0.5))


if __name__ == "__main__":
    unittest.main()
