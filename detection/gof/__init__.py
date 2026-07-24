"""Goodness-of-fit watermark detection (He et al., NeurIPS 2025)."""

from detection.gof.adapter import GoFDetector, GOF_SUPPORTED_ALGORITHMS
from detection.gof.irwin_hall import transform_mean_g_to_uniform

__all__ = [
    "GoFDetector",
    "GOF_SUPPORTED_ALGORITHMS",
    "transform_mean_g_to_uniform",
]
