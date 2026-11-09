# Copyright 2024–2025 evaluate-code-watermark.
#
# Regression guards for batched, re-keyed, temperature-consistent sampling.
#
# Before batching, PF and Unbiased produced 20 byte-identical samples per
# prompt: their decoders are deterministic given a key, and every sample reused
# the one key in the config. Unbiased and EXPEdit also sampled at T=1.0 because
# HF appends its warpers after custom logits processors, and warping a one-hot
# does nothing.

from __future__ import annotations

import unittest

import torch

from experiments.generation_cache import _batch_sizes
from utils.transformers_config import TransformersConfig
from watermark.exp_edit.exp_edit import EXPEditConfig, EXPEditLogitsProcessor, EXPEditUtils
from watermark.pf.pf import PFConfig, PFLogitsProcessor, PFUtils
from watermark.synthid.synthid import SynthIDConfig, SynthIDLogitsProcessor, SynthIDUtils
from watermark.unbiased.unbiased import (
    UnbiasedConfig,
    UnbiasedLogitsProcessor,
    UnbiasedUtils,
)

VOCAB_SIZE = 64


class _Tok:
    pad_token_id = 0
    eos_token_id = 1
    vocab_size = VOCAB_SIZE

    def __len__(self):
        return self.vocab_size


def _transformers_config(temperature: float = 0.2, top_p: float = 0.95) -> TransformersConfig:
    return TransformersConfig(
        model=None,
        tokenizer=_Tok(),
        vocab_size=VOCAB_SIZE,
        device="cpu",
        max_new_tokens=8,
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
    )


def _pf_processor(temperature: float = 0.2, top_p: float = 0.95) -> PFLogitsProcessor:
    config = PFConfig("config/PF.json", _transformers_config(temperature, top_p))
    return PFLogitsProcessor(config, PFUtils(config))


def _expedit_processor(temperature: float = 0.2, top_p: float = 0.95) -> EXPEditLogitsProcessor:
    config = EXPEditConfig("config/EXPEdit.json", _transformers_config(temperature, top_p))
    return EXPEditLogitsProcessor(config, EXPEditUtils(config))


def _unbiased_processor(temperature: float = 0.2, top_p: float = 0.95) -> UnbiasedLogitsProcessor:
    config = UnbiasedConfig("config/Unbiased.json", _transformers_config(temperature, top_p))
    return UnbiasedLogitsProcessor(config, UnbiasedUtils(config))


def _synthid_processor(temperature: float = 0.2, **overrides) -> SynthIDLogitsProcessor:
    config = SynthIDConfig("config/SynthID.json", _transformers_config(temperature), **overrides)
    return SynthIDLogitsProcessor(config, SynthIDUtils(config))


ONE_HOT_PROCESSORS = {
    "PF": _pf_processor,
    "EXPEdit": _expedit_processor,
    "Unbiased": _unbiased_processor,
}


def _identical_rows(batch_size: int, logits: torch.Tensor):
    """A batch of rows that share the same context and the same next-token logits.

    This is what ``num_return_sequences`` produces on the first step, and it is
    the case where a fixed key makes every sequence collapse onto one output.
    """
    input_ids = torch.arange(16, dtype=torch.long).repeat(batch_size, 1)
    return input_ids, logits.repeat(batch_size, 1)


def _picks(processor, input_ids, scores) -> torch.Tensor:
    out = processor(input_ids, scores)
    return out.argmax(dim=-1)


def _skewed_logits() -> torch.Tensor:
    """Peaked enough that 0.2 and 1.0 give visibly different top-token rates."""
    torch.manual_seed(0)
    return torch.randn(1, VOCAB_SIZE)


def _diverse_logits() -> torch.Tensor:
    """Still has entropy after T=0.2 and top_p=0.95, so key differences show up."""
    return torch.linspace(0.0, 0.4, VOCAB_SIZE).unsqueeze(0)


class TestBatchDiversity(unittest.TestCase):
    """Identical rows must not decode identically once each row is re-keyed."""

    def test_every_one_hot_processor_diverges_across_rows(self):
        logits = _diverse_logits()
        for name, factory in ONE_HOT_PROCESSORS.items():
            with self.subTest(algorithm=name):
                processor = factory()
                torch.manual_seed(7)
                processor.preprocess(20)
                input_ids, scores = _identical_rows(20, logits)
                distinct = len(set(_picks(processor, input_ids, scores).tolist()))
                self.assertGreater(
                    distinct, 1, f"{name} picked the same token for all 20 rows"
                )

    def test_shared_key_collapses_the_batch(self):
        """The bug this guards against: one key for every row."""
        logits = _diverse_logits()
        for name, factory in ONE_HOT_PROCESSORS.items():
            with self.subTest(algorithm=name):
                processor = factory()
                processor.set_key_offsets([11] * 20)
                input_ids, scores = _identical_rows(20, logits)
                picks = _picks(processor, input_ids, scores)
                self.assertEqual(len(set(picks.tolist())), 1)

    def test_offsets_are_recorded_only_where_detection_needs_them(self):
        # EXPEdit's detector minimises over every cyclic alignment of the key,
        # so its offset is recovered by search rather than read back.
        self.assertTrue(_pf_processor().reports_key_offsets)
        self.assertTrue(_unbiased_processor().reports_key_offsets)
        self.assertFalse(_expedit_processor().reports_key_offsets)

    def test_expedit_shifts_stay_inside_the_key_matrix(self):
        processor = _expedit_processor()
        processor.preprocess(32)
        self.assertTrue(bool((processor.key_offsets < processor.config.pseudo_length).all()))
        self.assertTrue(bool((processor.key_offsets >= 0).all()))

    def test_one_hot_processors_never_pick_undecodable_ids(self):
        """OpenCoder/Qwen pad the LM head past SentencePiece; those ids crash decode."""

        class _ShortTok(_Tok):
            vocab_size = 32

        tc = TransformersConfig(
            model=None,
            tokenizer=_ShortTok(),
            vocab_size=VOCAB_SIZE,
            device="cpu",
            max_new_tokens=8,
            do_sample=True,
            temperature=1.0,
            top_p=1.0,
        )
        builders = (
            ("PF", PFConfig, PFLogitsProcessor, PFUtils),
            ("EXPEdit", EXPEditConfig, EXPEditLogitsProcessor, EXPEditUtils),
            ("Unbiased", UnbiasedConfig, UnbiasedLogitsProcessor, UnbiasedUtils),
        )
        logits = torch.full((1, VOCAB_SIZE), -10.0)
        logits[0, 50] = 20.0  # would win if pad ids were allowed
        for name, cfg_cls, proc_cls, utils_cls in builders:
            with self.subTest(algorithm=name):
                config = cfg_cls(f"config/{name}.json", tc)
                processor = proc_cls(config, utils_cls(config))
                processor.preprocess(4)
                input_ids, scores = _identical_rows(4, logits)
                picks = _picks(processor, input_ids, scores)
                self.assertTrue(
                    bool((picks < 32).all()),
                    f"{name} sampled tokenizer-out-of-range ids {picks.tolist()}",
                )


class TestKeyRoundTrip(unittest.TestCase):
    """A recorded offset must reproduce the stream it generated with."""

    def test_replaying_the_offset_reproduces_the_pick(self):
        logits = _diverse_logits()
        for name, factory in ONE_HOT_PROCESSORS.items():
            with self.subTest(algorithm=name):
                processor = factory()
                torch.manual_seed(3)
                processor.preprocess(8)
                input_ids, scores = _identical_rows(8, logits)
                picks = _picks(processor, input_ids, scores)
                offsets = [int(o) for o in processor.key_offsets]

                replay = factory()
                replay.set_key_offsets(offsets)
                self.assertTrue(torch.equal(_picks(replay, input_ids, scores), picks))

    def test_pf_scores_the_generating_key_higher_than_a_wrong_key(self):
        processor = _pf_processor()
        utils = processor.utils
        ngram = list(range(processor.config.ngram))
        offset = 4242

        # The token PF would emit for this context under `offset`.
        rs = utils.key_stream(torch.tensor(ngram), offset)
        token = int(torch.argmax(-rs.log()))

        right = float(utils.score_tok(ngram, token, offset)[0])
        wrong = float(utils.score_tok(ngram, token, offset + 1)[0])
        self.assertGreater(right, wrong)

    def test_unbiased_key_offset_changes_the_seed(self):
        processor = _unbiased_processor()
        context = b"some-context"
        seeds = {processor.utils._get_rng_seed(context, offset) for offset in range(8)}
        self.assertEqual(len(seeds), 8)


class TestSamplingTemperature(unittest.TestCase):
    """One-hot processors must warp before selecting; SynthID must not warp at all."""

    def test_unbiased_delta_reproduces_the_warped_distribution(self):
        # Delta-reweight is inverse-CDF sampling, so its marginal is exactly the
        # distribution it is handed. That makes it the one method where the
        # effective temperature can be read off the empirical frequencies.
        temperature = 0.2
        processor = _unbiased_processor(temperature=temperature, top_p=1.0)
        logits = _skewed_logits()
        batch = 4000
        torch.manual_seed(11)
        processor.preprocess(batch)
        input_ids, scores = _identical_rows(batch, logits)
        picks = _picks(processor, input_ids, scores)

        top_token = int(logits.argmax())
        observed = float((picks == top_token).float().mean())
        warmed = float(torch.softmax(logits[0] / temperature, dim=-1)[top_token])
        unwarmed = float(torch.softmax(logits[0], dim=-1)[top_token])

        self.assertAlmostEqual(observed, warmed, delta=0.03)
        self.assertGreater(abs(observed - unwarmed), 0.1)

    def test_temperature_reaches_every_one_hot_processor(self):
        logits = _skewed_logits()
        batch = 2000
        top_token = int(logits.argmax())
        for name, factory in ONE_HOT_PROCESSORS.items():
            with self.subTest(algorithm=name):
                rates = []
                for temperature in (0.2, 1.0):
                    processor = factory(temperature=temperature, top_p=1.0)
                    torch.manual_seed(5)
                    processor.preprocess(batch)
                    input_ids, scores = _identical_rows(batch, logits)
                    picks = _picks(processor, input_ids, scores)
                    rates.append(float((picks == top_token).float().mean()))
                self.assertGreater(
                    rates[0],
                    rates[1] + 0.1,
                    f"{name} ignores temperature: {rates[0]:.3f} at 0.2 vs "
                    f"{rates[1]:.3f} at 1.0",
                )

    def test_top_p_truncates_the_tail(self):
        logits = _skewed_logits()
        batch = 500
        for name, factory in ONE_HOT_PROCESSORS.items():
            with self.subTest(algorithm=name):
                processor = factory(temperature=1.0, top_p=0.5)
                torch.manual_seed(9)
                processor.preprocess(batch)
                input_ids, scores = _identical_rows(batch, logits)
                picks = set(_picks(processor, input_ids, scores).tolist())

                probs = torch.softmax(logits[0], dim=-1)
                order = torch.argsort(probs, descending=True)
                nucleus = set()
                total = 0.0
                for token in order.tolist():
                    nucleus.add(token)
                    total += float(probs[token])
                    if total >= 0.5:
                        break
                self.assertTrue(picks.issubset(nucleus), f"{name} sampled outside top_p")

    def test_unbiased_detector_warps_like_its_processor(self):
        # score_sequence reweights model logits and compares against the
        # unwatermarked distribution. Warping only on the generation side would
        # make it score a distribution nothing was ever sampled from.
        processor = _unbiased_processor(temperature=0.2, top_p=0.95)
        input_ids = torch.arange(16, dtype=torch.long).unsqueeze(0)
        scores = _skewed_logits()

        warped = processor.utils.warp_logits(input_ids, scores.clone())
        expected = scores.clone()
        for warper in processor.warpers:
            expected = warper(input_ids, expected)
        self.assertTrue(torch.equal(warped, expected))
        self.assertFalse(torch.equal(warped, scores))

    def test_synthid_leaves_temperature_to_transformers(self):
        # SynthID keeps full support, so HF's warper applies normally. Scaling
        # here as well would sharpen the distribution twice.
        input_ids = torch.arange(16, dtype=torch.long).unsqueeze(0)
        scores = _skewed_logits()

        cold = _synthid_processor(temperature=0.2)
        cold.preprocess(1)
        hot = _synthid_processor(temperature=1.0)
        hot.preprocess(1)

        self.assertTrue(
            torch.allclose(cold(input_ids, scores.clone()), hot(input_ids, scores.clone()))
        )

    def test_synthid_config_has_no_temperature_of_its_own(self):
        self.assertFalse(hasattr(_synthid_processor().config, "temperature"))


class TestSynthIDPerSampleKeys(unittest.TestCase):
    """SynthID reweights rather than emitting a one-hot, so a shared key does not
    make samples identical, but it gives every sample of a prompt the same g-values."""

    def test_shared_key_when_per_sample_keys_is_off(self):
        processor = _synthid_processor(per_sample_keys=False)
        processor.preprocess(20)
        self.assertIsNone(processor.key_offsets)

    def test_per_sample_keys_draw_one_offset_per_row(self):
        processor = _synthid_processor(per_sample_keys=True)
        torch.manual_seed(7)
        processor.preprocess(20)
        self.assertEqual(len(processor.key_offsets), 20)
        self.assertGreater(len(set(processor.key_offsets.tolist())), 1)

    def test_rows_get_different_reweighting(self):
        input_ids, scores = _identical_rows(8, _diverse_logits())

        shared = _synthid_processor(per_sample_keys=False)
        shared.preprocess(8)
        out = shared(input_ids, scores.clone())
        self.assertTrue(all(torch.allclose(out[0], row) for row in out))

        keyed = _synthid_processor(per_sample_keys=True)
        torch.manual_seed(7)
        keyed.preprocess(8)
        out = keyed(input_ids, scores.clone())
        self.assertFalse(all(torch.allclose(out[0], row) for row in out))

    def test_offset_zero_reproduces_the_shared_key(self):
        ids = torch.arange(12, dtype=torch.long).unsqueeze(0)
        shared = _synthid_processor(per_sample_keys=False)
        keyed = _synthid_processor(per_sample_keys=True)
        keyed.set_key_offsets([0])
        self.assertTrue(torch.equal(shared.compute_g_values(ids), keyed.compute_g_values(ids)))

    def test_detector_g_values_follow_the_offset(self):
        ids = torch.arange(12, dtype=torch.long).unsqueeze(0)
        processor = _synthid_processor(per_sample_keys=True)
        processor.set_key_offsets([123])
        right = processor.compute_g_values(ids)
        processor.set_key_offsets([456])
        wrong = processor.compute_g_values(ids)
        self.assertFalse(torch.equal(right, wrong))
        processor.set_key_offsets([123])
        self.assertTrue(torch.equal(right, processor.compute_g_values(ids)))


class TestProcessorState(unittest.TestCase):
    def test_synthid_preprocess_clears_state(self):
        processor = _synthid_processor()
        input_ids = torch.arange(16, dtype=torch.long).unsqueeze(0)
        processor(input_ids, _skewed_logits())
        self.assertIsNotNone(processor.state)
        processor.preprocess(4)
        self.assertIsNone(processor.state)

    def test_expedit_counter_walks_the_key_matrix(self):
        processor = _expedit_processor()
        processor.preprocess(2)
        self.assertEqual(processor.counter, 0)
        input_ids, scores = _identical_rows(2, _skewed_logits())
        processor(input_ids, scores)
        processor(input_ids, scores)
        self.assertEqual(processor.counter, 2)

    def test_unbiased_history_is_per_row(self):
        processor = _unbiased_processor()
        processor.preprocess(4)
        self.assertEqual(len(processor.utils.cc_histories), 4)
        self.assertTrue(all(len(h) == 0 for h in processor.utils.cc_histories))

    def test_mismatched_offsets_are_rejected(self):
        processor = _pf_processor()
        processor.preprocess(4)
        with self.assertRaises(ValueError):
            processor.offsets_for(8)


class TestBatchSplitting(unittest.TestCase):
    def test_defaults_to_a_single_call(self):
        self.assertEqual(_batch_sizes(20, None), [20])

    def test_splits_evenly(self):
        self.assertEqual(_batch_sizes(20, 5), [5, 5, 5, 5])

    def test_keeps_the_remainder(self):
        self.assertEqual(_batch_sizes(20, 8), [8, 8, 4])

    def test_never_exceeds_n_samples(self):
        self.assertEqual(_batch_sizes(3, 20), [3])

    def test_rejects_non_positive(self):
        with self.assertRaises(ValueError):
            _batch_sizes(20, -1)


class TestSafeBatchDecode(unittest.TestCase):
    def test_clamps_pad_ids_before_decode(self):
        from watermark.base import clamp_undecodable_token_ids, safe_batch_decode

        class _Tok:
            pad_token_id = 0
            vocab_size = 10

            def __len__(self):
                return 10

            def batch_decode(self, ids, **kwargs):
                for row in ids.tolist():
                    for token_id in row:
                        if token_id >= 10:
                            raise IndexError("OUT_OF_RANGE")
                return ["ok"] * len(ids)

        sequences = torch.tensor([[1, 2, 99, 100], [3, 4, 5, 50]])
        clamped = clamp_undecodable_token_ids(sequences, _Tok())
        self.assertTrue(bool((clamped < 10).all()))
        self.assertEqual(safe_batch_decode(_Tok(), sequences), ["ok", "ok"])


class TestDecodeVocabSize(unittest.TestCase):
    def test_prefers_len_over_sentencepiece_size(self):
        from utils.transformers_config import decode_vocab_size

        class _SP:
            def GetPieceSize(self):
                return 100

        class _Tok:
            sp_model = _SP()
            vocab_size = 100

            def __len__(self):
                return 120

        # OpenCoder-like: added specials above SP size still decode; cutoff is len.
        self.assertEqual(decode_vocab_size(_Tok()), 120)


class TestCacheVersion(unittest.TestCase):
    def test_generate_or_load_rejects_version_1(self):
        import json
        import tempfile
        from pathlib import Path

        from experiments.generation_cache import generate_or_load

        payload = {
            "meta": {
                "cache_version": 1,
                "algorithm": "PF",
                "dataset": "humaneval",
                "n_samples": 2,
                "prompt_mode": "completion",
            },
            "tasks": [],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cache.json"
            path.write_text(json.dumps(payload))
            with self.assertRaises(ValueError) as ctx:
                generate_or_load(
                    watermark=None,
                    dataset=None,
                    algorithm="PF",
                    dataset_name="humaneval",
                    model="x",
                    n_samples=2,
                    generations_path=str(path),
                    reuse_generations=True,
                )
            self.assertIn("Cache version", str(ctx.exception))

    def test_sampling_suffix_and_temperature_mismatch(self):
        import json
        import tempfile
        from pathlib import Path

        from experiments.generation_cache import (
            CACHE_VERSION,
            build_cache_path,
            generate_or_load,
            sampling_filename_suffix,
        )

        self.assertEqual(sampling_filename_suffix(0.2, 0.95), "")
        self.assertEqual(sampling_filename_suffix(1.0, 0.95), "_T1")
        path = build_cache_path(
            "outputs", "EXPEdit", "mbpp", "OpenCoder-1.5B-Instruct", 20,
            temperature=1.0, top_p=0.95,
        )
        self.assertTrue(str(path).endswith("EXPEdit_mbpp_OpenCoder-1.5B-Instruct_n20_T1.json"))

        payload = {
            "meta": {
                "cache_version": CACHE_VERSION,
                "algorithm": "EXPEdit",
                "dataset": "mbpp",
                "n_samples": 2,
                "prompt_mode": "completion",
                "temperature": 0.2,
                "top_p": 0.95,
            },
            "tasks": [],
        }
        with tempfile.TemporaryDirectory() as tmp:
            cpath = Path(tmp) / "cache.json"
            cpath.write_text(json.dumps(payload))
            with self.assertRaises(ValueError) as ctx:
                generate_or_load(
                    watermark=None,
                    dataset=None,
                    algorithm="EXPEdit",
                    dataset_name="mbpp",
                    model="x",
                    n_samples=2,
                    generations_path=str(cpath),
                    reuse_generations=True,
                    temperature=1.0,
                    top_p=0.95,
                )
            self.assertIn("sampling T=", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
