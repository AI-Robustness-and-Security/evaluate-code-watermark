# Copyright 2024–2025 evaluate-code-watermark.
#
# Position-wise watermarked distributions for speculative sampling.
#
# Normal generation hands the watermark processor to ``model.generate``, which
# runs it once per decoding step, followed by HF's sampling warpers. Speculative
# sampling evaluates several positions per target call and may reject some of
# them, so the processor's per-step state (SynthID's rolling context, EXPEdit's
# step counter, Unbiased's history) must be rolled back to the last accepted
# position. WatermarkStepper does that around the unmodified processor.
#
# The draft model can be watermarked with the same code as the target (Hu & Huang,
# NeurIPS 2024, "maintain watermark strength"): ``for_draft`` gives a stepper whose
# processor shares the target's keys and tables, and the SpS loop copies the
# target's per-step state into it, so both score a position with the same key,
# key offset, context and counter. For one-hot watermarks (EXPEdit, Unbiased
# delta) a draft token is then accepted exactly when both pick the same token.

from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional

import torch
from transformers import LogitsProcessorList

# Attributes that change from one decoding step to the next. Everything else on
# the processors (keys, tables, configs) is fixed for the whole run.
_PROCESSOR_STATE = ("state", "counter", "key_offsets")
_UTILS_STATE = ("cc_histories", "state_indicator")


def _state_holders(processor):
    if processor is None:
        return []
    holders = [(processor, _PROCESSOR_STATE)]
    utils = getattr(processor, "utils", None)
    if utils is not None:
        holders.append((utils, _UTILS_STATE))
    return holders


def clone_processor(processor):
    """A processor with the same keys and tables as ``processor`` but its own step state."""
    if processor is None:
        return None
    clone = copy.copy(processor)
    utils = getattr(processor, "utils", None)
    if utils is not None:
        clone.utils = copy.copy(utils)
    for obj, names in _state_holders(clone):
        for name in names:
            if hasattr(obj, name):
                setattr(obj, name, copy.deepcopy(getattr(obj, name)))
    return clone


def build_logits_pipeline(
    model,
    gen_kwargs: Dict[str, Any],
    processor=None,
    input_ids: Optional[torch.LongTensor] = None,
) -> LogitsProcessorList:
    """The processor list ``model.generate(**gen_kwargs, logits_processor=[processor])`` uses.

    Built with HF's own helpers so defaults (e.g. top_k=50 when unset) and the
    order (custom processors, then temperature, top-k, top-p) are identical.
    """
    kwargs = {k: v for k, v in gen_kwargs.items() if k != "stopping_criteria"}
    generation_config, model_kwargs = model._prepare_generation_config(None, **kwargs)
    device = model.device
    model._prepare_special_tokens(generation_config, True, device=device)
    custom = LogitsProcessorList([processor]) if processor is not None else LogitsProcessorList()
    return model._get_logits_processor(
        generation_config=generation_config,
        input_ids_seq_length=0 if input_ids is None else int(input_ids.shape[-1]),
        encoder_input_ids=input_ids,
        logits_processor=custom,
        device=device,
        model_kwargs=model_kwargs,
    )


class WatermarkStepper:
    """Processed (watermarked) scores for one position at a time, with rollback.

    ``processor`` is the watermark's sampling processor (None for unwatermarked
    sampling); ``pipeline`` is the full list built by ``build_logits_pipeline``
    with that processor in it.
    """

    def __init__(self, pipeline: LogitsProcessorList, processor=None) -> None:
        self.pipeline = pipeline
        self.processor = processor
        # The same sampling warpers without the watermark: the model's plain distribution.
        self.plain_pipeline = LogitsProcessorList([p for p in pipeline if p is not processor])

    @classmethod
    def for_model(cls, model, gen_kwargs: Dict[str, Any], processor=None) -> "WatermarkStepper":
        return cls(build_logits_pipeline(model, gen_kwargs, processor), processor)

    def for_draft(self, draft_model, gen_kwargs: Dict[str, Any]) -> "WatermarkStepper":
        """Stepper for ``draft_model`` with this stepper's watermark code.

        Its state must be copied from this stepper (``restore(self.snapshot())``)
        before it scores a position; ``speculative_sample`` does that.
        """
        return WatermarkStepper.for_model(draft_model, gen_kwargs, clone_processor(self.processor))

    def _holders(self):
        return _state_holders(self.processor)

    def begin_sample(self) -> None:
        """Fresh per-sample state, drawing the sample's key offset like generate does."""
        if self.processor is not None and hasattr(self.processor, "preprocess"):
            self.processor.preprocess(1)

    def end_sample(self) -> None:
        utils = getattr(self.processor, "utils", None)
        if utils is not None and hasattr(utils, "clear_history"):
            utils.clear_history()

    def snapshot(self) -> List[Dict[str, Any]]:
        return [
            {name: copy.deepcopy(getattr(obj, name)) for name in names if hasattr(obj, name)}
            for obj, names in self._holders()
        ]

    def restore(self, snapshot: List[Dict[str, Any]]) -> None:
        for (obj, _), saved in zip(self._holders(), snapshot):
            for name, value in saved.items():
                setattr(obj, name, copy.deepcopy(value))

    def scores(self, prefix_ids: torch.LongTensor, logits: torch.FloatTensor) -> torch.FloatTensor:
        """Processed scores for the token after ``prefix_ids`` (both batch size 1).

        Advances the processor state by one step, exactly as one call inside
        ``generate`` would. Gets a float32 copy, like ``generate``: some
        processors (KGW) edit the scores in place.
        """
        return self.pipeline(prefix_ids, logits.to(dtype=torch.float32, copy=True))

    def plain_scores(self, prefix_ids: torch.LongTensor, logits: torch.FloatTensor) -> torch.FloatTensor:
        """Scores of the distribution the watermark is unbiased for; state is untouched.

        One-hot processors warp internally and make HF's warpers no-ops, so their
        ``reference_scores`` defines it; otherwise it is the pipeline without the
        watermark.
        """
        logits = logits.to(dtype=torch.float32, copy=True)
        reference = getattr(self.processor, "reference_scores", None)
        if reference is not None:
            scores = reference(prefix_ids, logits)
            if scores is not None:
                return scores
        return self.plain_pipeline(prefix_ids, logits)

    def key_offsets(self) -> Optional[List[int]]:
        """Key offset of the current sample, for processors whose detector needs it."""
        offsets = getattr(self.processor, "key_offsets", None)
        if offsets is None or not getattr(self.processor, "reports_key_offsets", False):
            return None
        return [int(o) for o in offsets]
