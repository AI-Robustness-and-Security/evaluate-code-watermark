"""Speculative sampling (Leviathan et al., 2023) with watermarked target distributions."""

from watermark.speculative.sps import SpSStats, accept_and_resample, speculative_sample
from watermark.speculative.stepper import WatermarkStepper, build_logits_pipeline

__all__ = [
    "SpSStats",
    "WatermarkStepper",
    "accept_and_resample",
    "build_logits_pipeline",
    "speculative_sample",
]
