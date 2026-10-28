# Copyright 2024–2025 evaluate-code-watermark.
#
# Per-text GoF p-values from Uniform-under-H0 pivots (detection/gof/pivots.py).
#
# The scores are log10 p-values, so texts of different lengths are comparable
# and lower means "more watermarked" (use reverse=True in the success-rate
# calculator).
#
#   fisher  Fisher / Aaronson sum: -2 * sum(log(1 - Y)) ~ chi2(2m). Exact.
#   hc      phi-divergence with s=2 (higher criticism), the adaptive test of the
#           GoF watermark-detection paper. Sparse-signal oriented.
#   kuiper  Kuiper's V = D+ + D- against Uniform(0, 1).
#
# hc and kuiper have no closed-form null, so they are calibrated against a
# simulated Uniform null of the same length. Beyond the null's 99th percentile
# the tail is extrapolated exponentially (peaks over threshold), which keeps
# strong signals from tying at the simulation floor.

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
from scipy.stats import chi2

from detection.gof.detect_utils import PhiDivergenceTest

GOF_TESTS = ("fisher", "hc", "kuiper")
_TAIL_QUANTILE = 0.99


def _as_rows(pivots: np.ndarray) -> np.ndarray:
    y = np.asarray(pivots, dtype=np.float64)
    return y[None, :] if y.ndim == 1 else y


def fisher_log10_pvalue(pivots: np.ndarray) -> np.ndarray:
    y = _as_rows(pivots)
    m = y.shape[-1]
    stat = -2.0 * np.sum(np.log(np.clip(1.0 - y, 1e-300, 1.0)), axis=-1)
    return chi2.logsf(stat, 2 * m) / np.log(10.0)


def hc_statistic(pivots: np.ndarray) -> np.ndarray:
    return PhiDivergenceTest(s=2, mask=True).compute_score(_as_rows(pivots))


def kuiper_statistic(pivots: np.ndarray) -> np.ndarray:
    y = np.sort(_as_rows(pivots), axis=-1)
    m = y.shape[-1]
    ranks = np.arange(1, m + 1) / m
    d_plus = np.max(ranks - y, axis=-1)
    d_minus = np.max(y - (ranks - 1.0 / m), axis=-1)
    return d_plus + d_minus


_STATISTICS = {"hc": hc_statistic, "kuiper": kuiper_statistic}


class SimulatedNull:
    """Sorted null statistics per (test, length), simulated once and cached on disk."""

    def __init__(self, n_null: int = 20000, seed: int = 0, cache_dir: Optional[str] = None) -> None:
        self.n_null = int(n_null)
        self.seed = int(seed)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self._memo: Dict[tuple, np.ndarray] = {}

    def sorted_null(self, test: str, m: int) -> np.ndarray:
        key = (test, int(m))
        if key in self._memo:
            return self._memo[key]
        path = None
        if self.cache_dir is not None:
            path = self.cache_dir / f"{test}_m{m}_n{self.n_null}_seed{self.seed}.npy"
            if path.exists():
                self._memo[key] = np.load(path)
                return self._memo[key]
        rng = np.random.default_rng([self.seed, m, sum(map(ord, test))])
        stats = np.empty(self.n_null, dtype=np.float64)
        chunk = max(1, 2_000_000 // max(m, 1))
        for start in range(0, self.n_null, chunk):
            stop = min(self.n_null, start + chunk)
            stats[start:stop] = _STATISTICS[test](rng.uniform(size=(stop - start, m)))
        stats.sort()
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, stats)
        self._memo[key] = stats
        return stats


def empirical_log10_pvalue(stats: np.ndarray, sorted_null: np.ndarray) -> np.ndarray:
    """log10 P(null >= stat) with an exponential tail past the 99th percentile."""
    stats = np.atleast_1d(np.asarray(stats, dtype=np.float64))
    n = sorted_null.shape[0]
    exceed = n - np.searchsorted(sorted_null, stats, side="left")
    p = (exceed + 1.0) / (n + 1.0)
    q = float(np.quantile(sorted_null, _TAIL_QUANTILE))
    excess = sorted_null[sorted_null > q] - q
    scale = float(excess.mean()) if excess.size else 0.0
    log10p = np.log10(p)
    if scale > 0:
        tail = stats > q
        log10p[tail] = np.log10(1.0 - _TAIL_QUANTILE) - (stats[tail] - q) / scale / np.log(10.0)
    return log10p


def gof_log10_pvalues(pivots: np.ndarray, test: str, null: SimulatedNull) -> np.ndarray:
    """One log10 p-value per row of ``pivots`` (a 1-D array is one row)."""
    y = _as_rows(pivots)
    if y.shape[-1] == 0:
        return np.full(y.shape[0], np.nan)
    if test == "fisher":
        return fisher_log10_pvalue(y)
    if test not in _STATISTICS:
        raise ValueError(f"Unknown GoF test {test!r}; choose from {GOF_TESTS}.")
    return empirical_log10_pvalue(_STATISTICS[test](y), null.sorted_null(test, y.shape[-1]))


def text_score(
    algorithm: str, pivots: np.ndarray, tests: Sequence[str], null: SimulatedNull
) -> Dict[str, Optional[float]]:
    """Per-test log10 p-value for one text; None when there is nothing to score.

    EXPEdit pivots come as one row per key shift; the text score is the best
    shift. Multiplying by the number of shifts would calibrate it but does not
    change any ranking, so AUROC and TPR at a target FPR are unaffected.
    """
    y = np.asarray(pivots)
    if y.size == 0 or y.shape[-1] == 0:
        return {t: None for t in tests}
    out: Dict[str, Optional[float]] = {}
    for test in tests:
        values = gof_log10_pvalues(y, test, null)
        out[test] = float(np.min(values)) if algorithm == "EXPEdit" else float(values[0])
    return out
