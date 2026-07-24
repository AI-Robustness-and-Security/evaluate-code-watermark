# Copyright 2024–2025 evaluate-code-watermark / adapted from GoF-for-Watermark-Detection.
#
# Irwin–Hall probability-integral transform for continuous SynthID mean g-values.
# Under H0, each layer g ~ U[0,1]; mean over depth d is Y = S/d with S ~ Irwin–Hall(d).
# F_Y(y) maps Y to Uniform[0,1] for GoF tests that assume Uniform pivots (algorithm='EXP').

from __future__ import annotations

import math
from math import comb, floor
from typing import Union

import numpy as np


def irwin_hall_cdf(s: float, n: int) -> float:
    """
    CDF of Irwin–Hall(n): sum of n i.i.d. Uniform(0,1).

    F_S(s) = (1 / n!) * sum_{k=0}^{floor(s)} (-1)^k * C(n,k) * (s - k)^n
    for 0 <= s <= n.
    """
    if s <= 0:
        return 0.0
    if s >= n:
        return 1.0

    cdf_val = 0.0
    k_upper = floor(s)
    for k in range(k_upper + 1):
        term = ((-1) ** k) * comb(n, k) * max(s - k, 0) ** n
        cdf_val += term
    return cdf_val / math.factorial(n)


def mean_g_cdf(y: float, depth: int) -> float:
    """CDF of Y = (X_1 + ... + X_depth) / depth with X_i ~ U[0,1]."""
    if y <= 0:
        return 0.0
    if y >= 1:
        return 1.0
    return irwin_hall_cdf(depth * y, n=depth)


def transform_mean_g_to_uniform(
    y_array: np.ndarray,
    depth: int,
) -> np.ndarray:
    """
    Apply PIT so mean-over-depth SynthID pivots become Uniform under H0.

    Parameters
    ----------
    y_array : np.ndarray
        Shape (num_samples, num_tokens) or (num_tokens,) of mean g-values.
    depth : int
        SynthID watermarking depth (len(keys)), not a hard-coded constant.

    Returns
    -------
    np.ndarray
        Same shape, values in [0, 1] approximately Uniform under the null.
    """
    if depth < 1:
        raise ValueError(f"depth must be >= 1, got {depth}")

    def _cdf(y: float) -> float:
        return mean_g_cdf(float(y), depth)

    vectorized = np.vectorize(_cdf, otypes=[float])
    return vectorized(y_array)


def pad_pivots_to_matrix(
    pivots: list[np.ndarray],
    max_tokens: Union[int, None] = None,
) -> np.ndarray:
    """
    Stack variable-length 1d pivot arrays into (n_samples, L) by truncating
    to a common length (min length, or max_tokens if smaller).
    """
    if not pivots:
        raise ValueError("No pivots to pad")
    lengths = [int(np.asarray(p).reshape(-1).shape[0]) for p in pivots]
    L = min(lengths)
    if max_tokens is not None:
        L = min(L, int(max_tokens))
    if L < 1:
        raise ValueError("Pivot sequences are empty after truncation")
    rows = [np.asarray(p, dtype=float).reshape(-1)[:L] for p in pivots]
    return np.stack(rows, axis=0)
