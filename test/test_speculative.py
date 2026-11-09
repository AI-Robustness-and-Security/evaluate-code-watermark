"""Speculative sampling with watermarks: lossless acceptance, state rollback, HF parity.

Uses tiny randomly initialised GPT-2 models, so nothing is downloaded.
"""
from __future__ import annotations

import unittest

import torch
from transformers import GPT2Config, GPT2LMHeadModel, LogitsProcessor, LogitsProcessorList

from utils.transformers_config import TransformersConfig
from watermark.exp_edit.exp_edit import EXPEditConfig, EXPEditLogitsProcessor, EXPEditUtils
from watermark.kgw.kgw import KGWConfig, KGWLogitsProcessor, KGWUtils
from watermark.speculative import WatermarkStepper, accept_and_resample, build_logits_pipeline, speculative_sample
from watermark.speculative.stepper import clone_processor
from watermark.synthid.synthid import SynthIDConfig, SynthIDLogitsProcessor, SynthIDUtils
from watermark.unbiased.unbiased import UnbiasedConfig, UnbiasedLogitsProcessor, UnbiasedUtils

VOCAB = 64


class _Tok:
    pad_token_id = 0
    eos_token_id = 1
    vocab_size = VOCAB

    def __len__(self):
        return VOCAB


def _tc() -> TransformersConfig:
    return TransformersConfig(model=None, tokenizer=_Tok(), vocab_size=VOCAB, device="cpu",
                              max_new_tokens=8, do_sample=True, temperature=1.0, top_p=0.95)


def _processors():
    tc = _tc()
    kgw = KGWConfig("config/KGW.json", tc)
    synthid = SynthIDConfig("config/SynthID.json", tc)
    expedit = EXPEditConfig("config/EXPEdit.json", tc)
    unbiased = UnbiasedConfig("config/Unbiased.json", tc)
    return {
        "KGW": KGWLogitsProcessor(kgw, KGWUtils(kgw)),
        "SynthID": SynthIDLogitsProcessor(synthid, SynthIDUtils(synthid)),
        "EXPEdit": EXPEditLogitsProcessor(expedit, EXPEditUtils(expedit)),
        "Unbiased": UnbiasedLogitsProcessor(unbiased, UnbiasedUtils(unbiased)),
    }


def _tiny_model(seed: int) -> GPT2LMHeadModel:
    torch.manual_seed(seed)
    config = GPT2Config(vocab_size=VOCAB, n_positions=128, n_embd=32, n_layer=2, n_head=2,
                        bos_token_id=0, eos_token_id=1)
    return GPT2LMHeadModel(config).eval()


class _ArgmaxWatermark(LogitsProcessor):
    """Deterministic one-hot 'watermark': picks the argmax of the incoming scores."""

    def __call__(self, input_ids, scores):
        out = torch.full_like(scores, float("-inf"))
        return out.scatter(1, scores.argmax(dim=-1, keepdim=True), 0.0)


class _AddBias(LogitsProcessor):
    def __call__(self, input_ids, scores):
        bias = torch.zeros_like(scores)
        bias[:, ::3] = 2.0
        return scores + bias


class AcceptanceTests(unittest.TestCase):
    def _emitted_distribution(self, p, q, trials=30000, seed=0):
        gen = torch.Generator().manual_seed(seed)
        counts = torch.zeros_like(p)
        for _ in range(trials):
            draft = int(torch.multinomial(q, 1, generator=gen))
            n, token = accept_and_resample([p, p], [q], [draft], gen)
            counts[draft if n == 1 else token] += 1
        return counts / trials

    def test_output_follows_the_target(self):
        torch.manual_seed(1)
        p = torch.distributions.Dirichlet(torch.ones(6)).sample()
        q = torch.distributions.Dirichlet(torch.ones(6)).sample()
        emitted = self._emitted_distribution(p, q)
        self.assertLess(0.5 * (emitted - p).abs().sum().item(), 0.02)

    def test_one_hot_target_is_reproduced_exactly(self):
        p = torch.zeros(6)
        p[4] = 1.0
        q = torch.distributions.Dirichlet(torch.ones(6)).sample()
        emitted = self._emitted_distribution(p, q, trials=3000)
        self.assertEqual(emitted[4].item(), 1.0)


class StepperRollbackTests(unittest.TestCase):
    """Scoring with speculative rollbacks must match scoring the accepted path once."""

    def _run(self, name, rollback):
        processor = _processors()[name]
        stepper = WatermarkStepper(LogitsProcessorList([processor]), processor)
        torch.manual_seed(5)
        rows = torch.randn(8, VOCAB)
        prefix = torch.arange(10).unsqueeze(0)
        torch.manual_seed(9)
        stepper.begin_sample()
        outputs = []
        i = 0
        while i < 8:
            if rollback and i in (2, 5):
                saved = stepper.snapshot()
                stepper.scores(prefix, rows[i][None])  # speculative position, rejected
                stepper.scores(torch.cat([prefix, torch.tensor([[7]])], 1), rows[i + 1][None])
                stepper.restore(saved)
            scores = stepper.scores(prefix, rows[i][None])
            outputs.append(scores)
            prefix = torch.cat([prefix, scores.argmax(-1, keepdim=True)], dim=1)
            i += 1
        stepper.end_sample()
        return outputs

    def test_every_watermark_survives_rollback(self):
        for name in ("KGW", "SynthID", "EXPEdit", "Unbiased"):
            with self.subTest(watermark=name):
                straight = self._run(name, rollback=False)
                rolled = self._run(name, rollback=True)
                for a, b in zip(straight, rolled):
                    self.assertTrue(torch.equal(a, b))


class PipelineParityTests(unittest.TestCase):
    def test_stepper_matches_generate_scores(self):
        model = _tiny_model(0)
        gen_kwargs = dict(do_sample=True, temperature=0.7, top_p=0.9, max_new_tokens=5, pad_token_id=0)
        prompt = torch.tensor([[2, 3, 4, 5]])
        torch.manual_seed(3)
        out = model.generate(prompt, logits_processor=LogitsProcessorList([_AddBias()]),
                             output_scores=True, return_dict_in_generate=True, **gen_kwargs)
        stepper = WatermarkStepper.for_model(model, gen_kwargs, _AddBias())
        for i, expected in enumerate(out.scores):
            prefix = out.sequences[:, : prompt.shape[1] + i]
            with torch.no_grad():
                logits = model(prefix).logits[:, -1].float()
            got = stepper.scores(prefix, logits)
            self.assertTrue(torch.equal(torch.isinf(got), torch.isinf(expected)))
            finite = torch.isfinite(expected)
            self.assertTrue(torch.allclose(got[finite], expected[finite], atol=1e-4))


class SpeculativeSampleTests(unittest.TestCase):
    gen_kwargs = dict(do_sample=True, temperature=0.8, top_p=0.95, max_new_tokens=24, pad_token_id=0)

    def test_one_hot_watermark_reproduces_plain_decoding(self):
        """Any draft: SpS must emit the target's watermarked (here greedy) tokens."""
        target, draft = _tiny_model(0), _tiny_model(1)
        prompt = torch.tensor([[2, 3, 4, 5, 6]])
        expected = prompt
        with torch.no_grad():
            for _ in range(24):
                nxt = target(expected).logits[:, -1].argmax(-1, keepdim=True)
                expected = torch.cat([expected, nxt], dim=1)
        stepper = WatermarkStepper.for_model(target, self.gen_kwargs, _ArgmaxWatermark())
        draft_pipeline = build_logits_pipeline(draft, self.gen_kwargs)
        for gamma in (1, 3, 6):
            with self.subTest(gamma=gamma):
                seq, stats = speculative_sample(target, draft, prompt, stepper, draft_pipeline,
                                                gamma=gamma, max_new_tokens=24,
                                                generator=torch.Generator().manual_seed(gamma))
                self.assertTrue(torch.equal(seq, expected))
                self.assertEqual(stats.new_tokens, 24)
                self.assertLess(stats.target_calls, 24 + 1)

    def test_cached_logits_match_a_full_forward(self):
        """Every position the watermark scores, rejected ones included, sees correct logits."""

        class _Record(LogitsProcessor):
            def __init__(self):
                self.calls = []

            def __call__(self, input_ids, scores):
                self.calls.append((input_ids.clone(), scores.clone()))
                return scores

        target, draft = _tiny_model(0), _tiny_model(1)
        record = _Record()
        stepper = WatermarkStepper(LogitsProcessorList([record]), None)
        speculative_sample(target, draft, torch.tensor([[2, 3, 4, 5, 6]]), stepper,
                           build_logits_pipeline(draft, self.gen_kwargs), gamma=4,
                           max_new_tokens=24, generator=torch.Generator().manual_seed(0))
        self.assertGreater(len(record.calls), 24)
        with torch.no_grad():
            for prefix, scores in record.calls:
                full = target(prefix).logits[:, -1].float()
                self.assertTrue(torch.allclose(scores, full, atol=1e-4))

    def test_same_model_as_draft_accepts_almost_everything(self):
        model = _tiny_model(0)
        stepper = WatermarkStepper.for_model(model, self.gen_kwargs)
        pipeline = build_logits_pipeline(model, self.gen_kwargs)
        _, stats = speculative_sample(model, model, torch.tensor([[2, 3, 4]]), stepper, pipeline,
                                      gamma=4, max_new_tokens=24, generator=torch.Generator().manual_seed(0))
        self.assertGreater(stats.accepted / stats.proposed, 0.95)

    def test_eos_stops_generation(self):
        model = _tiny_model(0)

        class _ForceEos(LogitsProcessor):
            def __call__(self, input_ids, scores):
                out = torch.full_like(scores, float("-inf"))
                out[:, 1] = 0.0
                return out

        stepper = WatermarkStepper.for_model(model, self.gen_kwargs, _ForceEos())
        seq, stats = speculative_sample(model, _tiny_model(1), torch.tensor([[2, 3]]), stepper,
                                        build_logits_pipeline(model, self.gen_kwargs),
                                        gamma=3, max_new_tokens=24, eos_token_id=1,
                                        generator=torch.Generator().manual_seed(0))
        self.assertEqual(seq[0, -1].item(), 1)
        self.assertEqual(stats.new_tokens, 1)


class DraftWatermarkTests(unittest.TestCase):
    """Draft watermarked with the target's code (Hu & Huang, 2024)."""

    gen_kwargs = dict(do_sample=True, temperature=0.8, top_p=0.95, max_new_tokens=24, pad_token_id=0)
    prompt = torch.tensor([[2, 3, 4, 5, 6]])

    def test_clone_shares_the_code_but_not_the_state(self):
        for name in ("KGW", "SynthID", "EXPEdit", "Unbiased"):
            with self.subTest(watermark=name):
                processor = _processors()[name]
                target = WatermarkStepper(LogitsProcessorList([processor]), processor)
                draft_processor = clone_processor(processor)
                draft = WatermarkStepper(LogitsProcessorList([draft_processor]), draft_processor)
                torch.manual_seed(4)
                rows = torch.randn(4, VOCAB)
                prefix = torch.arange(2, 10).unsqueeze(0)
                target.begin_sample()
                draft.restore(target.snapshot())
                first = draft.scores(prefix, rows[0][None])
                for i in range(1, 4):
                    draft.scores(torch.cat([prefix, torch.tensor([[i]])], 1), rows[i][None])
                self.assertTrue(torch.equal(target.scores(prefix, rows[0][None]), first))

    def _sample(self, name, target, draft, draft_watermark, seed=11):
        processor = _processors()[name]
        stepper = WatermarkStepper.for_model(target, self.gen_kwargs, processor)
        draft_side = (stepper.for_draft(draft, self.gen_kwargs) if draft_watermark
                      else build_logits_pipeline(draft, self.gen_kwargs))
        torch.manual_seed(seed)  # key offset drawn in begin_sample
        return speculative_sample(target, draft, self.prompt, stepper, draft_side, gamma=4,
                                  max_new_tokens=24, generator=torch.Generator().manual_seed(seed))

    def test_one_hot_watermarks_emit_the_same_tokens(self):
        target, draft = _tiny_model(0), _tiny_model(1)
        for name in ("EXPEdit", "Unbiased"):
            with self.subTest(watermark=name):
                plain, _ = self._sample(name, target, draft, draft_watermark=False)
                marked, _ = self._sample(name, target, draft, draft_watermark=True)
                self.assertTrue(torch.equal(plain, marked))

    def test_target_as_its_own_draft_is_accepted(self):
        model = _tiny_model(0)
        for name in ("KGW", "SynthID", "EXPEdit", "Unbiased"):
            with self.subTest(watermark=name):
                _, stats = self._sample(name, model, model, draft_watermark=True)
                self.assertGreater(stats.accepted / stats.proposed, 0.95)
        for name in ("EXPEdit", "Unbiased"):
            with self.subTest(watermark=name, draft="plain"):
                _, stats = self._sample(name, model, model, draft_watermark=False)
                self.assertLess(stats.accepted / stats.proposed, 0.5)


class MaintainSamplingEfficiencyTests(unittest.TestCase):
    """Watermarked draft verified against the plain P and Q (Hu & Huang, 2024, Eq. 21)."""

    # Same temperature and top-p as the processors' config (_tc), no HF top-k, so
    # the unwatermarked SpS baseline samples the distribution the watermarks reweight.
    gen_kwargs = dict(do_sample=True, temperature=1.0, top_p=0.95, top_k=0, max_new_tokens=24, pad_token_id=0)
    prompt = DraftWatermarkTests.prompt

    def test_unbiased_one_hot_draft_reproduces_p_at_full_efficiency(self):
        torch.manual_seed(2)
        p = torch.distributions.Dirichlet(torch.ones(6)).sample()
        q = torch.distributions.Dirichlet(torch.ones(6)).sample()
        gen = torch.Generator().manual_seed(0)
        counts, accepted, trials = torch.zeros(6), 0, 30000
        for _ in range(trials):
            u = torch.rand((), generator=gen)  # the watermark code: inverse-CDF one-hot of q
            draft = min(int(torch.searchsorted(torch.cumsum(q, 0), u, right=True)), 5)
            n, token = accept_and_resample([p, p], [q], [draft], gen)
            accepted += n
            counts[draft if n == 1 else token] += 1
        self.assertLess(0.5 * (counts / trials - p).abs().sum().item(), 0.02)
        self.assertAlmostEqual(accepted / trials, torch.minimum(p, q).sum().item(), delta=0.02)

    def _run(self, name, target, draft, verify_plain, draft_watermark=True, seed=0):
        processor = _processors()[name]
        stepper = WatermarkStepper.for_model(target, self.gen_kwargs, processor)
        draft_side = (stepper.for_draft(draft, self.gen_kwargs) if draft_watermark
                      else build_logits_pipeline(draft, self.gen_kwargs))
        torch.manual_seed(seed)
        return speculative_sample(target, draft, self.prompt, stepper, draft_side, gamma=4,
                                  max_new_tokens=24, generator=torch.Generator().manual_seed(seed),
                                  verify_plain=verify_plain)

    def test_target_as_its_own_draft_is_accepted(self):
        model = _tiny_model(0)
        for name in ("SynthID", "EXPEdit", "Unbiased"):
            with self.subTest(watermark=name):
                _, stats = self._run(name, model, model, verify_plain=True)
                self.assertGreater(stats.accepted / stats.proposed, 0.95)

    def test_acceptance_matches_unwatermarked_sps(self):
        target, draft = _tiny_model(0), _tiny_model(1)

        def rate(name, **kwargs):
            runs = [self._run(name, target, draft, seed=s, **kwargs)[1] for s in range(12)]
            return sum(s.accepted for s in runs) / sum(s.proposed for s in runs)

        plain = rate("EXPEdit", verify_plain=True, draft_watermark=False)  # no watermark at all
        for name in ("EXPEdit", "Unbiased"):
            with self.subTest(watermark=name):
                mse = rate(name, verify_plain=True)
                mws = rate(name, verify_plain=False)
                self.assertAlmostEqual(mse, plain, delta=0.12)
                self.assertGreater(mse, mws)

    def test_runner_rejects_biased_watermarks(self):
        from experiments.run_speculative import build_parser, run

        args = build_parser().parse_args(["--algorithm", "KGW", "--dataset", "humaneval", "--mse"])
        with self.assertRaises(SystemExit):
            run(args)


if __name__ == "__main__":
    unittest.main()
