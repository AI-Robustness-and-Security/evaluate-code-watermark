# Copyright 2024–2025 evaluate-code-watermark.

from __future__ import annotations

import unittest

import torch

from watermark.pf.pf import PF, clip_prompt_ids


class TestPFClipPromptIds(unittest.TestCase):
    def test_prompt_under_cap_unchanged(self):
        ids, total_len, clipped = clip_prompt_ids(list(range(800)), 200, 1024)
        self.assertEqual(ids, list(range(800)))
        self.assertEqual(total_len, 1000)
        self.assertFalse(clipped)

    def test_prompt_plus_new_clipped_to_cap_keeps_full_prompt(self):
        ids, total_len, clipped = clip_prompt_ids(list(range(900)), 200, 1024)
        self.assertEqual(ids, list(range(900)))
        self.assertEqual(total_len, 1024)
        self.assertFalse(clipped)

    def test_prompt_exceeds_cap_keeps_suffix_and_generation_room(self):
        # MBPP 3-shot on Qwen: 1185 prompt tokens vs cap 1024, max_new 200.
        ids, total_len, clipped = clip_prompt_ids(list(range(1185)), 200, 1024)
        self.assertTrue(clipped)
        self.assertEqual(total_len, 1024)
        self.assertEqual(len(ids), 824)
        self.assertEqual(ids, list(range(1185))[-824:])

    def test_assignment_into_buffer_does_not_overflow(self):
        ids, total_len, _ = clip_prompt_ids(list(range(1185)), 200, 1024)
        buf = torch.full((total_len,), 0).long()
        buf[: len(ids)] = torch.tensor(ids).long()
        self.assertEqual(buf.shape[0], 1024)


class _Tok:
    pad_token_id = 0
    eos_token_id = 999

    def encode(self, prompt, add_special_tokens=False):
        return list(range(20))

    def decode(self, tokens):
        if not tokens:
            return ""
        return "decoded:" + ",".join(str(t) for t in tokens)


class _Model:
    device = torch.device("cpu")


class _Cfg:
    generation_tokenizer = _Tok()
    generation_model = _Model()
    gen_kwargs = {"max_new_tokens": 0}
    max_seq_len = 8
    ngram = 8


class _Utils:
    pad_id = 0
    eos_id = 999


class TestPFGenerateLongPrompt(unittest.TestCase):
    def test_does_not_crash_when_prompt_longer_than_max_seq_len(self):
        pf = PF.__new__(PF)
        pf.config = _Cfg()
        pf.utils = _Utils()
        original = "the-original-prompt"
        out = pf.generate_watermarked_text(original)
        self.assertEqual(out, original)
