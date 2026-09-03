# Copyright 2024–2025 evaluate-code-watermark.
#
# End-to-end checks that batched `generate` produces distinct samples per
# prompt. These run against a real (tiny) model because the collapse they guard
# against — 20 byte-identical completions from PF and Unbiased — only shows up
# once `num_return_sequences` drives the whole decode.
#
# EXPEdit is covered at the processor level in test_watermark_batching.py
# instead: its key matrix is pseudo_length x vocab_size sampled one Python call
# at a time, which is minutes of setup on a real vocabulary.

from __future__ import annotations

import os
import unittest

import torch

from experiments.common import load_code_model
from watermark.kgw.kgw import KGW
from watermark.pf.pf import PF
from watermark.sweet.sweet import SWEET
from watermark.synthid.synthid import SynthID
from watermark.unbiased.unbiased import UnbiasedWatermark

TINY_MODEL = "gpt2"
N_SAMPLES = 8
MAX_NEW_TOKENS = 48
PROMPT = "def add(a, b):\n    "
# The eval temperature is 0.2, but gpt2 is near-deterministic on this prompt at
# 0.2 — the unwatermarked baseline itself returns 8 identical completions, so a
# watermark matching it would be correct rather than broken. These tests check
# the batching and keying plumbing, which needs a temperature that leaves the
# model some entropy to key against.
TEMPERATURE = 1.0

ALGORITHMS = {
    "PF": PF,
    "Unbiased": UnbiasedWatermark,
    "KGW": KGW,
    "SWEET": SWEET,
    "SynthID": SynthID,
}
# Detectors that score against a fixed key need the generation key back.
RECORDS_KEY_OFFSETS = {"PF", "Unbiased"}


def _tiny_model_available() -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False
    cached = try_to_load_from_cache(TINY_MODEL, "config.json")
    return isinstance(cached, str)


@unittest.skipUnless(
    _tiny_model_available(), f"{TINY_MODEL} is not in the local HF cache"
)
class TestBatchedGeneration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        cls.transformers_config = load_code_model(
            TINY_MODEL,
            device="cpu",
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=TEMPERATURE,
            top_p=0.95,
            dtype="float32",
        )

    def _watermark(self, name):
        return ALGORITHMS[name](f"config/{name}.json", self.transformers_config)

    def test_batch_returns_distinct_samples_for_every_algorithm(self):
        for name in ALGORITHMS:
            with self.subTest(algorithm=name):
                torch.manual_seed(0)
                samples = self._watermark(name).generate_watermarked_batch(
                    PROMPT, N_SAMPLES
                )
                self.assertEqual(len(samples), N_SAMPLES)
                self.assertGreater(
                    len(set(samples)),
                    1,
                    f"{name} returned {N_SAMPLES} identical completions",
                )

    def test_unwatermarked_batch_returns_distinct_samples(self):
        torch.manual_seed(0)
        samples = self._watermark("KGW").generate_unwatermarked_batch(PROMPT, N_SAMPLES)
        self.assertEqual(len(samples), N_SAMPLES)
        self.assertGreater(len(set(samples)), 1)

    def test_key_offsets_are_reported_only_where_detection_needs_them(self):
        for name in ALGORITHMS:
            with self.subTest(algorithm=name):
                watermark = self._watermark(name)
                watermark.generate_watermarked_batch(PROMPT, N_SAMPLES)
                offsets = watermark.last_key_offsets()
                if name in RECORDS_KEY_OFFSETS:
                    self.assertEqual(len(offsets), N_SAMPLES)
                    self.assertEqual(len(set(offsets)), N_SAMPLES)
                else:
                    self.assertIsNone(offsets)

    def test_long_prompt_generates_without_clipping(self):
        # PF used to decode into a fixed max_seq_len buffer and truncate the
        # prompt to fit; `generate` handles the context window itself.
        long_prompt = "# helper\n" * 200 + PROMPT
        torch.manual_seed(0)
        samples = self._watermark("PF").generate_watermarked_batch(long_prompt, 2)
        self.assertEqual(len(samples), 2)

    def test_detection_prefers_the_generating_key(self):
        for name in sorted(RECORDS_KEY_OFFSETS):
            with self.subTest(algorithm=name):
                watermark = self._watermark(name)
                torch.manual_seed(0)
                samples = watermark.generate_watermarked_batch(PROMPT, 4)
                offsets = watermark.last_key_offsets()

                right, wrong = [], []
                for text, offset in zip(samples, offsets):
                    self.assertTrue(text.startswith(PROMPT))
                    completion = text[len(PROMPT):]
                    for key, bucket in ((offset, right), (offset + 1, wrong)):
                        result = watermark.detect_watermark(
                            completion, return_dict=True, key_offset=key
                        )
                        if not result.get("invalid") and result.get("score") is not None:
                            bucket.append(float(result["score"]))

                self.assertTrue(right and len(right) == len(wrong))
                # Unbiased scores are p-values (lower is watermarked); PF sums
                # exponential scores (higher is watermarked).
                if name == "Unbiased":
                    self.assertLess(sum(right) / len(right), sum(wrong) / len(wrong))
                else:
                    self.assertGreater(sum(right) / len(right), sum(wrong) / len(wrong))


if __name__ == "__main__":
    unittest.main()
