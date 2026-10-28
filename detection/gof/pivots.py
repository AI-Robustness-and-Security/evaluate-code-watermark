# Copyright 2024–2025 evaluate-code-watermark.
#
# Per-token pivots for goodness-of-fit (GoF) watermark detection.
#
# Every extractor returns values in [0, 1] that are i.i.d. Uniform(0, 1) on
# unwatermarked text and pushed towards 1 on watermarked text, the orientation
# of the "EXP" tests in detection/gof/detect_utils.py. They only read the
# watermark objects; nothing here changes generation or native detection.
#
#   SynthID   randomized PIT of the per-token g-value sum (Bernoulli g) or the
#             Irwin–Hall PIT of the mean (uniform g), after the same repeated-
#             context and EOS masks the native detector applies.
#   EXPEdit   Gumbel-max pivot xi[(shift + t) mod n, token_t] for every key
#             shift, because the generation shift is not recorded.
#   Unbiased  delta-reweight is inverse-transform sampling with one uniform u
#             per step, so u alone is uniform with or without a watermark. The
#             pivot uses the model's CDF interval [a, b) of the observed token:
#             a watermark puts u inside it, otherwise u is independent of it.

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
import torch
from scipy.stats import binom

from detection.gof.irwin_hall import transform_mean_g_to_uniform
from watermark.base import mask_undecodable_token_ids

GOF_PIVOT_ALGORITHMS = ("SynthID", "EXPEdit", "Unbiased")

_EMPTY = np.zeros(0, dtype=np.float64)


# ---------------------------------------------------------------------------
# Randomized probability-integral transforms
# ---------------------------------------------------------------------------

def binomial_randomized_pit(
    counts: np.ndarray, n: int, rng: np.random.Generator, p: float = 0.5
) -> np.ndarray:
    """Map Binomial(n, p) counts to exact Uniform(0, 1) under H0.

    ``U = F(S - 1) + V * P(S = s)`` with ``V ~ U(0, 1)``; larger counts map to
    larger values.
    """
    counts = np.asarray(counts, dtype=np.int64)
    lower = binom.cdf(counts - 1, n, p)
    mass = binom.pmf(counts, n, p)
    return lower + rng.uniform(size=counts.shape) * mass


def interval_randomized_pit(
    u: np.ndarray, a: np.ndarray, b: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Pivot for inverse-transform sampling: is ``u`` inside ``[a, b]``?

    ``D`` is the distance from ``u`` to the interval. For ``u ~ U(0, 1)``
    independent of the interval, ``P(D = 0) = b - a`` and, for ``d > 0``,
    ``P(D <= d) = min(1, b + d) - max(0, a - d)``. The randomized CDF of ``D``
    is therefore exactly uniform. Returns ``1 - CDF`` so that ``u`` landing in
    the interval (what delta-reweight guarantees) gives values near 1.
    """
    u = np.asarray(u, dtype=np.float64)
    a = np.clip(np.asarray(a, dtype=np.float64), 0.0, 1.0)
    b = np.clip(np.asarray(b, dtype=np.float64), 0.0, 1.0)
    width = np.maximum(b - a, 0.0)
    inside = (u >= a) & (u <= b)
    d = np.where(u < a, a - u, u - b)
    cdf_outside = np.minimum(1.0, b + d) - np.maximum(0.0, a - d)
    cdf = np.where(inside, rng.uniform(size=u.shape) * width, cdf_outside)
    return 1.0 - np.clip(cdf, 0.0, 1.0)


# ---------------------------------------------------------------------------
# SynthID
# ---------------------------------------------------------------------------

def synthid_pivots(watermark, text: str, rng: np.random.Generator) -> np.ndarray:
    """Masked per-token pivots for SynthID, using the current key offset."""
    cfg = watermark.config
    processor = watermark.logits_processor
    ids = cfg.generation_tokenizer(
        text, return_tensors="pt", add_special_tokens=False
    )["input_ids"].to(cfg.device)
    if ids.shape[-1] <= cfg.ngram_len:
        return _EMPTY

    g_values = processor.compute_g_values(ids)  # (1, L - ngram_len + 1, depth)
    mask = processor.compute_eos_token_mask(
        input_ids=ids, eos_token_id=cfg.generation_tokenizer.eos_token_id
    )[:, cfg.ngram_len - 1:]
    if cfg.watermark_mode == "non-distortionary":
        # Repeated contexts reuse the same g-values, which would make the
        # pivots dependent; the native detector drops them too.
        mask = processor.compute_context_repetition_mask(input_ids=ids) * mask
    keep = mask[0].bool()
    g = g_values[0][keep].float().cpu().numpy()
    if g.shape[0] == 0:
        return _EMPTY

    depth = g.shape[-1]
    if cfg.g_distribution == "uniform":
        return transform_mean_g_to_uniform(g.mean(axis=-1), depth=depth)
    return binomial_randomized_pit(np.rint(g.sum(axis=-1)).astype(np.int64), depth, rng)


# ---------------------------------------------------------------------------
# EXPEdit
# ---------------------------------------------------------------------------

def expedit_token_ids(watermark, text: str) -> np.ndarray:
    return np.asarray(
        watermark.config.generation_tokenizer.encode(text, add_special_tokens=False),
        dtype=np.int64,
    )


def expedit_pivot_matrix(xi: np.ndarray, token_ids: np.ndarray) -> np.ndarray:
    """Pivots for every key shift: row ``s`` is ``xi[(s + t) % n, token_t]``.

    Positions that revisit a (key row, token) pair already used read the same
    key entry, so only the first visit is kept. Whether ``t`` and ``t'`` share a
    key row does not depend on the shift, so the matrix stays rectangular.
    """
    token_ids = np.asarray(token_ids, dtype=np.int64)
    n = xi.shape[0]
    m = token_ids.shape[0]
    if m == 0:
        return np.zeros((n, 0), dtype=np.float64)
    pairs = (np.arange(m) % n) * xi.shape[1] + token_ids
    _, first = np.unique(pairs, return_index=True)
    positions = np.sort(first)
    rows = (np.arange(n)[:, None] + positions[None, :]) % n
    return xi[rows, token_ids[positions][None, :]].astype(np.float64)


def expedit_pivots(watermark, text: str) -> np.ndarray:
    xi = watermark.utils.xi.numpy()
    return expedit_pivot_matrix(xi, expedit_token_ids(watermark, text))


# ---------------------------------------------------------------------------
# Unbiased (delta-reweight)
# ---------------------------------------------------------------------------

@torch.no_grad()
def unbiased_pivots(
    watermark,
    text: str,
    rng: np.random.Generator,
    key_offset: Optional[int] = None,
    prompt: Optional[str] = None,
) -> np.ndarray:
    """Model-based pivots for Unbiased delta-reweight.

    By default the model sees the completion alone, like the native detector.
    Passing ``prompt`` conditions on prompt + completion, which is what
    generation saw, so the CDF intervals match the sampled ones more closely.
    """
    cfg = watermark.config
    utils = watermark.utils
    if not utils.strategy.collapses_distribution:
        raise ValueError("Unbiased GoF pivots are defined for delta-reweight only (config type='delta').")
    tokenizer = cfg.generation_tokenizer
    completion_ids: List[int] = tokenizer(text, add_special_tokens=False)["input_ids"]
    context_ids: List[int] = tokenizer(prompt, add_special_tokens=True)["input_ids"] if prompt else []
    ids = list(context_ids) + list(completion_ids)
    first = max(len(context_ids), cfg.prefix_length)
    if len(ids) <= first:
        return _EMPTY

    offset = watermark._resolve_key_offset(key_offset)
    model = cfg.generation_model
    input_ids = torch.tensor([ids], device=model.device)
    logits = model(input_ids=input_ids, use_cache=False).logits[0].float()

    seen = set()
    u_vals, lows, highs = [], [], []
    for pos in range(first, len(ids)):
        context = input_ids[:, :pos]
        code = utils._extract_context_code(context[0])
        if code in seen:
            continue  # same context, same u: keep the first occurrence only
        seen.add(code)
        scores = mask_undecodable_token_ids(logits[pos - 1][None], tokenizer)
        probs = torch.softmax(utils.warp_logits(context, scores), dim=-1)[0]
        token = ids[pos]
        high = float(torch.cumsum(probs, dim=-1)[token])
        _, seeds = utils.get_seed_for_cipher(context, [offset])
        generator = torch.Generator(device=logits.device).manual_seed(seeds[0])
        u = float(utils.strategy.from_random([generator], probs.shape[-1])[0])
        u_vals.append(u)
        lows.append(high - float(probs[token]))
        highs.append(high)
    utils.clear_history()
    if not u_vals:
        return _EMPTY
    return interval_randomized_pit(np.array(u_vals), np.array(lows), np.array(highs), rng)


def extract_pivots(
    algorithm: str,
    watermark,
    text: str,
    rng: np.random.Generator,
    key_offset: Optional[int] = None,
    prompt: Optional[str] = None,
) -> np.ndarray:
    """1-D pivots (SynthID, Unbiased) or a (shifts, tokens) matrix (EXPEdit)."""
    if algorithm == "SynthID":
        return synthid_pivots(watermark, text, rng)
    if algorithm == "EXPEdit":
        return expedit_pivots(watermark, text)
    if algorithm == "Unbiased":
        return unbiased_pivots(watermark, text, rng, key_offset=key_offset, prompt=prompt)
    raise ValueError(f"No GoF pivots for {algorithm}; choose from {GOF_PIVOT_ALGORITHMS}.")
