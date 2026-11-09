# Copyright 2024–2025 evaluate-code-watermark.
#
# Speculative sampling, Algorithm 1 of Leviathan et al. (2023), "Fast Inference
# from Transformers via Speculative Decoding" (same procedure as Chen et al.,
# 2023). Batch size 1.
#
# Each step the draft model proposes ``gamma`` tokens from its own distribution q,
# the target model scores all of them in one forward pass, and token i is kept
# with probability min(1, p_i / q_i), where p is the target's *watermarked*
# distribution from a WatermarkStepper. At the first rejection a token is drawn
# from norm(max(0, p - q)); if every draft is kept, one more token is drawn from
# p. The output follows p exactly, so watermark and quality are as with normal
# decoding and only the number of target calls changes.
#
# q is either the draft's plain sampling distribution or the draft watermarked
# with the target's code (Hu & Huang, NeurIPS 2024, "maintain watermark
# strength"); the latter raises acceptance and leaves the output distribution
# unchanged.
#
# With ``verify_plain`` the draft token is still drawn from the watermarked draft,
# but it is verified against the plain P and Q (Hu & Huang, "maintain sampling
# efficiency", Eq. 21): accept with min(1, P/Q), resample from norm(max(0, P - Q)),
# and draw the bonus token from P. For an unbiased watermark the draft token is
# distributed as Q over keys, so acceptance equals unwatermarked SpS and the
# output is unbiased; only accepted draft tokens carry the watermark.

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import List, Optional, Tuple, Union

import torch
from transformers import LogitsProcessorList

from watermark.speculative.stepper import WatermarkStepper


@dataclass
class SpSStats:
    proposed: int = 0
    accepted: int = 0
    target_calls: int = 0
    draft_calls: int = 0
    new_tokens: int = 0
    seconds: float = 0.0

    def as_dict(self) -> dict:
        return asdict(self)


def accept_and_resample(
    p_rows: List[torch.Tensor],
    q_rows: List[torch.Tensor],
    drafts: List[int],
    generator: Optional[torch.Generator] = None,
) -> Tuple[int, int]:
    """Number of accepted drafts and the token that follows them.

    ``p_rows`` has one more row than ``drafts``: the target distribution after
    every accepted prefix, including the one after the last draft.
    """
    n = 0
    for i, token in enumerate(drafts):
        p_x = p_rows[i][token]
        q_x = q_rows[i][token]
        r = torch.rand((), generator=generator, device=p_rows[i].device)
        if r * q_x < p_x:  # r < p/q without dividing by zero
            n += 1
        else:
            break
    if n < len(drafts):
        residual = torch.clamp(p_rows[n] - q_rows[n], min=0.0)
        total = residual.sum()
        dist = residual / total if total > 0 else p_rows[n]
    else:
        dist = p_rows[n]
    token = int(torch.multinomial(dist, 1, generator=generator))
    return n, token


def _forward(model, input_ids: torch.LongTensor, cache):
    out = model(input_ids=input_ids, past_key_values=cache, use_cache=True)
    return out.logits[0].float(), out.past_key_values


def _drop_last(cache, n_tokens: int) -> None:
    # Negative counts remove tokens from the end; positive counts mean "keep this
    # many" in the deprecated legacy API, so the result is checked below.
    if n_tokens > 0:
        expected = cache.get_seq_length() - n_tokens
        cache.crop(-n_tokens)
        if cache.get_seq_length() != expected:
            raise RuntimeError(
                f"KV cache crop left {cache.get_seq_length()} tokens, expected {expected}"
            )


def _sync(device) -> None:
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def speculative_sample(
    target,
    draft,
    prompt_ids: torch.LongTensor,
    stepper: WatermarkStepper,
    draft_pipeline: Union[LogitsProcessorList, WatermarkStepper],
    *,
    gamma: int = 4,
    max_new_tokens: int = 200,
    stopping_criteria=None,
    eos_token_id: Optional[int] = None,
    generator: Optional[torch.Generator] = None,
    verify_plain: bool = False,
) -> Tuple[torch.LongTensor, SpSStats]:
    """Generate one sequence; returns (prompt + new tokens, stats).

    ``draft_pipeline`` is the draft's processor list (plain draft) or
    ``stepper.for_draft(draft, gen_kwargs)`` (draft watermarked with the
    target's code; its state is kept in step with ``stepper`` here).
    ``verify_plain`` verifies against the unwatermarked P and Q instead of the
    watermarked ones (maintain sampling efficiency); the watermark state still
    advances on every emitted position.
    """
    if prompt_ids.shape[0] != 1:
        raise ValueError("speculative_sample handles one sequence at a time")
    draft_stepper = (
        draft_pipeline if isinstance(draft_pipeline, WatermarkStepper)
        else WatermarkStepper(draft_pipeline)
    )
    device = prompt_ids.device
    _sync(device)
    started = time.perf_counter()

    stats = SpSStats()
    prompt_len = prompt_ids.shape[1]
    seq = prompt_ids
    target_cache = draft_cache = None
    target_len = draft_len = 0  # tokens of ``seq`` already in each KV cache
    stepper.begin_sample()
    # Same key offset and fresh state as the target, not a newly drawn offset.
    draft_stepper.restore(stepper.snapshot())

    while seq.shape[1] - prompt_len < max_new_tokens:
        remaining = max_new_tokens - (seq.shape[1] - prompt_len)
        k = min(gamma, remaining - 1)

        # Draft k tokens from q.
        drafts: List[int] = []
        q_rows: List[torch.Tensor] = []
        cur = seq
        for _ in range(k):
            logits, draft_cache = _forward(draft, cur[:, draft_len:], draft_cache)
            draft_len = cur.shape[1]
            stats.draft_calls += 1
            q = torch.softmax(draft_stepper.scores(cur, logits[-1:]), dim=-1)[0]
            token = int(torch.multinomial(q, 1, generator=generator))
            drafts.append(token)
            if verify_plain:
                q = torch.softmax(draft_stepper.plain_scores(cur, logits[-1:]), dim=-1)[0]
            q_rows.append(q)
            cur = torch.cat([cur, torch.tensor([[token]], device=device)], dim=1)

        # Score every draft position with the target in one call.
        logits, target_cache = _forward(target, cur[:, target_len:], target_cache)
        stats.target_calls += 1
        first_row = seq.shape[1] - target_len - 1
        p_rows: List[torch.Tensor] = []
        snapshots = []
        for i in range(k + 1):
            prefix, row = cur[:, : seq.shape[1] + i], logits[first_row + i][None]
            scores = stepper.scores(prefix, row)
            if verify_plain:
                scores = stepper.plain_scores(prefix, row)
            p_rows.append(torch.softmax(scores, dim=-1)[0])
            snapshots.append(stepper.snapshot())

        n, token = accept_and_resample(p_rows, q_rows, drafts, generator)
        stats.proposed += k
        stats.accepted += n
        # State after the n + 1 positions that were actually emitted.
        stepper.restore(snapshots[n])
        draft_stepper.restore(snapshots[n])

        new = drafts[:n] + [token]
        if eos_token_id is not None and eos_token_id in new:
            new = new[: new.index(eos_token_id) + 1]
        old_len = seq.shape[1]
        seq = torch.cat([seq, torch.tensor([new], device=device)], dim=1)

        # Keep only cache entries for tokens that stayed; the last token is fed next step.
        keep = seq.shape[1] - 1
        _drop_last(target_cache, cur.shape[1] - keep)
        target_len = keep
        if draft_cache is not None:
            draft_keep = min(draft_len, old_len + n)
            _drop_last(draft_cache, draft_len - draft_keep)
            draft_len = draft_keep

        if eos_token_id is not None and new[-1] == eos_token_id:
            break
        if stopping_criteria is not None and bool(stopping_criteria(seq, None)):
            break

    stepper.end_sample()
    draft_stepper.end_sample()
    _sync(device)
    stats.new_tokens = seq.shape[1] - prompt_len
    stats.seconds = time.perf_counter() - started
    return seq, stats
