# Copyright 2024–2025 evaluate-code-watermark.
#
# Proxy that keeps watermark generation but routes detect_watermark through GoF.

from __future__ import annotations

from typing import Any, Optional

from detection.gof.adapter import GoFDetector


class WatermarkWithGoFDetection:
    """Wrap a BaseWatermark so pipelines call GoF for detect_watermark."""

    def __init__(
        self,
        watermark: Any,
        gof_detector: Optional[GoFDetector] = None,
        test_name: str = "kuiper",
        alpha: float = 0.01,
        max_tokens: Optional[int] = None,
    ) -> None:
        self._watermark = watermark
        self._gof = gof_detector or GoFDetector(test_name=test_name, alpha=alpha)
        self._max_tokens = max_tokens

    @property
    def config(self):
        return self._watermark.config

    def __getattr__(self, name: str):
        return getattr(self._watermark, name)

    def generate_watermarked_text(self, prompt: str, *args, **kwargs) -> str:
        return self._watermark.generate_watermarked_text(prompt, *args, **kwargs)

    def generate_unwatermarked_text(self, prompt: str, *args, **kwargs) -> str:
        return self._watermark.generate_unwatermarked_text(prompt, *args, **kwargs)

    def detect_watermark(self, text: str, return_dict: bool = True, *args, **kwargs):
        # Skip short SynthID texts at detection time (no exception).
        ngram_len = getattr(self._watermark.config, "ngram_len", None)
        tokenizer = getattr(self._watermark.config, "generation_tokenizer", None)
        if ngram_len is not None and tokenizer is not None:
            ids = tokenizer(text, add_special_tokens=False)["input_ids"]
            if ids and isinstance(ids[0], list):
                ids = ids[0]
            if len(ids) <= int(ngram_len):
                if return_dict:
                    return {"is_watermarked": False, "score": None, "invalid": True}
                return (False, None)

        return self._gof.detect_watermark(
            self._watermark,
            text,
            return_dict=return_dict,
            max_tokens=self._max_tokens,
        )
