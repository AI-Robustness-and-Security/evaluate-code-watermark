# Copyright 2024–2025 evaluate-code-watermark.
#
# Thin adapter from MarkLLM watermarks → GoF pivotal stats → per-text scores
# compatible with existing detection pipelines / success-rate calculators.
#
# Primary support: continuous SynthID (g_distribution=uniform) via get_pivotal + PIT.
# EXPEdit / ITSEdit: documented stubs until token-level Y export is wired.

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

from detection.gof.detect_utils import ConfigManager, StatisticalTests
from detection.gof.irwin_hall import pad_pivots_to_matrix, transform_mean_g_to_uniform

GOF_SUPPORTED_ALGORITHMS = {"SynthID"}
GOF_STUB_ALGORITHMS = {"EXPEdit", "ITSEdit"}

DEFAULT_GOF_TESTS = ("kuiper", "phi_divergence", "sum_based")


class GoFDetector:
    """
    Goodness-of-fit detector wrapping StatisticalTests.

    For RQ2 pipelines that expect one float score per text:
      - score = final-length test statistic
      - is_watermarked = (stat >= null critical value at alpha)
    """

    def __init__(
        self,
        test_name: str = "kuiper",
        alpha: float = 0.01,
        algorithm_tag: str = "EXP",
        simulation_size: int = 10000,
        print_out: bool = False,
    ) -> None:
        self.test_name = test_name
        self.alpha = alpha
        self.algorithm_tag = algorithm_tag
        self.simulation_size = simulation_size
        self.print_out = print_out

        self.config_manager = ConfigManager()
        if test_name in self.config_manager.configs:
            self.config_manager.set_config(test_name, alpha=alpha, print_out=print_out)
        else:
            raise ValueError(
                f"Unknown GoF test '{test_name}'. "
                f"Available: {sorted(self.config_manager.configs.keys())}"
            )

    def extract_pivots(
        self,
        watermark: Any,
        texts: Sequence[str],
        max_tokens: Optional[int] = None,
    ) -> np.ndarray:
        """
        Extract Uniform-under-H0 pivotal matrix of shape (n_samples, n_tokens).

        SynthID (continuous): mean g-values → Irwin–Hall PIT.
        """
        alg_name = getattr(watermark, "config", None)
        name = getattr(alg_name, "algorithm_name", None)
        if callable(name):
            name = name  # property on some configs
        # BaseConfig uses @property algorithm_name on the config class
        try:
            algorithm = watermark.config.algorithm_name
        except Exception:
            algorithm = type(watermark).__name__

        if algorithm in GOF_STUB_ALGORITHMS:
            raise NotImplementedError(
                f"GoF pivot export for {algorithm} is not wired yet. "
                "Align with GoF-for-Watermark-Detection Gumbel&Transform (EXPEdit Y) "
                "or ITSEdit transform_Y, then feed StatisticalTests with "
                f"algorithm_tag='{'ITSEdit' if algorithm == 'ITSEdit' else 'EXP'}'."
            )

        if algorithm not in GOF_SUPPORTED_ALGORITHMS:
            raise ValueError(
                f"GoF detector does not support algorithm '{algorithm}'. "
                f"Supported now: {sorted(GOF_SUPPORTED_ALGORITHMS)}. "
                f"Stubs (need pivots): {sorted(GOF_STUB_ALGORITHMS)}. "
                "KGW/SWEET/Unbiased/PF should use --detector native."
            )

        g_dist = getattr(watermark.config, "g_distribution", "bernoulli")
        if g_dist != "uniform":
            raise ValueError(
                "GoF SynthID detection requires continuous g-values "
                "(config g_distribution='uniform'). "
                f"Current g_distribution={g_dist!r}."
            )

        if not hasattr(watermark, "get_pivotal"):
            raise AttributeError("SynthID instance missing get_pivotal(text)")

        depth = int(getattr(watermark, "watermarking_depth", len(watermark.config.keys)))
        raw_pivots: List[np.ndarray] = []
        for text in texts:
            pivotal, _g = watermark.get_pivotal(text)
            pivotal = np.asarray(pivotal, dtype=float).reshape(-1)
            if pivotal.size == 0:
                # Shorter than ngram_len — omit (do not fail the run).
                continue
            raw_pivots.append(pivotal)

        if not raw_pivots:
            # All texts too short: empty matrix; detect_watermark maps this to invalid.
            return np.zeros((0, 0), dtype=float)

        matrix = pad_pivots_to_matrix(raw_pivots, max_tokens=max_tokens)
        return transform_mean_g_to_uniform(matrix, depth=depth)

    def score_matrix(
        self,
        pivots_uniform: np.ndarray,
    ) -> Dict[str, Any]:
        """
        Run one GoF test on a (n_samples, n_tokens) Uniform pivot matrix.

        Returns power curve (mean rejects by length), per-sample final stats,
        critical value at final length, and binary decisions.
        """
        if pivots_uniform.ndim != 2:
            raise ValueError(f"Expected 2d pivots, got shape {pivots_uniform.shape}")

        tests = StatisticalTests(
            pivots_uniform,
            self.config_manager,
            self.algorithm_tag,
            simulation_size=self.simulation_size,
        )
        power_by_length, stats_from_data = tests.perform_statistical_test(self.test_name)
        # Final-length statistic and critical value via null quantile of same test:
        final_stats = stats_from_data[:, -1]
        # Recompute critical value at final length from the last column of null sims
        # by reusing the rejection mask: power = mean(stat >= c), recover c approximately
        # from sorting — prefer direct: reject iff stats >= quantile from perform_* internals.
        # StatisticalTests does not return quantile; recover via one-sample null at final L.
        critical = self._final_critical_value(pivots_uniform.shape[1])
        decisions = final_stats >= critical
        return {
            "power_by_length": np.asarray(power_by_length).tolist(),
            "scores": final_stats.astype(float).tolist(),
            "is_watermarked": [bool(x) for x in decisions],
            "critical_value": float(critical),
            "test_name": self.test_name,
            "alpha": self.alpha,
        }

    def _final_critical_value(self, text_len: int) -> float:
        """Null (1-alpha) quantile of the chosen test statistic at length text_len."""
        # Simulate Uniform null and run the same test; use final-length stats quantile.
        null_data = np.random.uniform(0, 1, size=(self.simulation_size, text_len))
        null_tests = StatisticalTests(
            null_data,
            self.config_manager,
            self.algorithm_tag,
            simulation_size=self.simulation_size,
        )
        # Temporarily silence
        cfg = self.config_manager.get_config(self.test_name)
        prev_print = cfg.get("print_out", True)
        self.config_manager.set_config(self.test_name, print_out=False)
        try:
            _, null_stats = null_tests.perform_statistical_test(self.test_name)
        finally:
            self.config_manager.set_config(self.test_name, print_out=prev_print)
        return float(np.quantile(null_stats[:, -1], 1 - self.alpha))

    def detect_texts(
        self,
        watermark: Any,
        texts: Sequence[str],
        max_tokens: Optional[int] = None,
    ) -> List[Dict[str, Union[bool, float]]]:
        """Return [{is_watermarked, score}, ...] for each text (batch-aligned length)."""
        pivots = self.extract_pivots(watermark, texts, max_tokens=max_tokens)
        if pivots.size == 0:
            return [
                {"is_watermarked": False, "score": None, "invalid": True}
                for _ in texts
            ]
        result = self.score_matrix(pivots)
        out: List[Dict[str, Union[bool, float]]] = []
        for score, flagged in zip(result["scores"], result["is_watermarked"]):
            out.append({"is_watermarked": bool(flagged), "score": float(score)})
        return out

    def detect_watermark(
        self,
        watermark: Any,
        text: str,
        return_dict: bool = True,
        max_tokens: Optional[int] = None,
    ):
        """Single-text API mirroring BaseWatermark.detect_watermark."""
        results = self.detect_texts(watermark, [text], max_tokens=max_tokens)
        item = results[0]
        if return_dict:
            return item
        return (item["is_watermarked"], item["score"])
