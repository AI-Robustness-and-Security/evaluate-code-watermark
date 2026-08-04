# Copyright 2024–2025 evaluate-code-watermark.
#
# Unit tests for chunked continuous SynthID sum_probs_for_lower_g_values.

from __future__ import annotations

import unittest

import torch

from watermark.synthid.synthid import SynthIDUtils


class _DummyConfig:
    """Minimal stand-in so SynthIDUtils can be constructed without a full model."""

    def __init__(self):
        self.device = "cpu"
        self.sampling_table_seed = 0


def _full_matrix_sum_probs(g_values_at_depth: torch.Tensor, probs: torch.Tensor) -> torch.Tensor:
    """Reference: naive vocab×vocab comparison (only for small V)."""
    batch_size, _ = g_values_at_depth.shape
    result = torch.zeros_like(probs)
    for b in range(batch_size):
        g_values_expanded = g_values_at_depth[b].unsqueeze(1)
        g_values_transposed = g_values_at_depth[b].unsqueeze(0)
        comparison_mask = g_values_transposed < g_values_expanded
        result[b] = torch.sum(comparison_mask * probs[b].unsqueeze(0), dim=1)
    return result


class TestSynthIDSumProbs(unittest.TestCase):
    def test_chunked_matches_full_matrix(self):
        utils = SynthIDUtils(_DummyConfig())
        torch.manual_seed(0)
        batch, vocab = 2, 64
        g = torch.rand(batch, vocab)
        probs = torch.softmax(torch.randn(batch, vocab), dim=-1)

        ref = _full_matrix_sum_probs(g, probs)
        # Force multiple chunks
        got = utils.sum_probs_for_lower_g_values(g, probs, chunk_size=7)
        self.assertTrue(torch.allclose(got, ref, atol=1e-6, rtol=1e-5))

    def test_chunked_matches_default_chunk(self):
        utils = SynthIDUtils(_DummyConfig())
        torch.manual_seed(1)
        g = torch.rand(1, 100)
        probs = torch.softmax(torch.randn(1, 100), dim=-1)
        a = utils.sum_probs_for_lower_g_values(g, probs, chunk_size=16)
        b = utils.sum_probs_for_lower_g_values(g, probs, chunk_size=2048)
        self.assertTrue(torch.allclose(a, b, atol=1e-6, rtol=1e-5))


if __name__ == "__main__":
    unittest.main()
