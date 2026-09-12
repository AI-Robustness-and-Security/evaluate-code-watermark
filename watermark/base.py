# Copyright 2024 THU-BPM MarkLLM.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# ===============================================================
# base.py
# Description: This is a generic watermark class that will be 
#              inherited by the watermark classes of the library.
# ===============================================================

from typing import List, Optional, Sequence, Union

import torch
from transformers import (
    LogitsProcessorList,
    TemperatureLogitsWarper,
    TopPLogitsWarper,
)

from utils.utils import load_config_file
from utils.transformers_config import TransformersConfig, decode_vocab_size
from visualize.data_for_visualization import DataForVisualization

# Per-sample watermark key offsets are drawn from [0, KEY_OFFSET_SPACE).
KEY_OFFSET_SPACE = 2 ** 31 - 1


def build_sampling_warpers(config) -> List:
    """Temperature + top-p warpers for processors that emit a one-hot distribution.

    HF appends its own warpers *after* custom logits processors, so a processor
    that collapses the distribution to a single token turns them into no-ops
    (``-inf / T`` is still ``-inf``). Such processors must warp the logits
    themselves before picking a token, otherwise they sample at T=1.0 while the
    unwatermarked baseline samples at the requested temperature.
    """
    transformers_config = getattr(config, "transformers_config", None)
    temperature = float(getattr(transformers_config, "temperature", 1.0) or 1.0)
    top_p = float(getattr(transformers_config, "top_p", 1.0) or 1.0)
    warpers = []
    if temperature != 1.0:
        warpers.append(TemperatureLogitsWarper(temperature))
    if 0.0 < top_p < 1.0:
        warpers.append(TopPLogitsWarper(top_p))
    return warpers


def mask_undecodable_token_ids(scores: torch.FloatTensor, tokenizer) -> torch.FloatTensor:
    """Set logits for tokenizer-out-of-range ids to ``-inf``.

    Watermark tables are sized to the model's logit dimension (see
    ``_model_vocab_size``). One-hot decoders (PF, EXPEdit, Unbiased-delta)
    can otherwise pick a padded id, after which OpenCoder's SentencePiece
    tokenizer crashes in ``EndOfFunctionCriteria`` / ``batch_decode``.
    """
    cutoff = decode_vocab_size(tokenizer)
    if cutoff is None or cutoff >= scores.shape[-1]:
        return scores
    scores = scores.clone()
    scores[..., cutoff:] = float("-inf")
    return scores


def clamp_undecodable_token_ids(
    sequences: torch.Tensor,
    tokenizer,
) -> torch.Tensor:
    """Replace tokenizer-out-of-range ids with ``pad_token_id`` before decode.

    Belt-and-suspenders for OpenCoder/Qwen: even when logits are masked,
    ``batch_decode`` must not call ``IdToPiece`` on LM-head pad ids.
    """
    cutoff = decode_vocab_size(tokenizer)
    if cutoff is None:
        return sequences
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", None)
    if pad_id is None:
        pad_id = 0
    if not torch.any(sequences >= cutoff):
        return sequences
    clamped = sequences.clone()
    clamped[clamped >= cutoff] = int(pad_id)
    return clamped


def safe_batch_decode(tokenizer, sequences: torch.Tensor, **kwargs):
    """``batch_decode`` after clamping LM-head pad ids that crash SentencePiece."""
    return tokenizer.batch_decode(
        clamp_undecodable_token_ids(sequences, tokenizer), **kwargs
    )


def draw_key_offsets(batch_size: int, space: int = KEY_OFFSET_SPACE) -> torch.LongTensor:
    """Draw one independent watermark key offset per sequence in the batch.

    Deterministic keyed decoders (PF, EXPEdit, Unbiased delta-reweight) replace
    the sampling randomness with keyed pseudorandomness, so a fixed key yields
    the same completion every call. Distortion-freeness only holds in
    expectation over the key, which means n samples require n keys.
    """
    return torch.randint(int(space), (int(batch_size),))


class KeyedProcessorMixin:
    """Per-sequence key offsets for logits processors that emit a one-hot.

    ``preprocess(batch_size)`` is called once before each ``generate``; row ``b``
    then derives its pseudorandomness from ``key_offsets[b]`` so the sequences in
    a batch decode differently. Offset 0 reproduces the un-shifted key, which
    keeps single-sample behaviour identical to the pre-batching implementation.
    """

    key_offset_space: int = KEY_OFFSET_SPACE
    # False when the detector recovers the offset by search (EXPEdit), in which
    # case the harness does not need to record it.
    reports_key_offsets: bool = True

    def preprocess(self, batch_size: int) -> None:
        self.counter = 0
        self.key_offsets = draw_key_offsets(batch_size, self.key_offset_space)

    def set_key_offsets(self, offsets: Optional[Sequence[int]]) -> None:
        self.counter = 0
        if offsets is None:
            self.key_offsets = None
        else:
            self.key_offsets = torch.as_tensor(list(offsets), dtype=torch.long)

    def offsets_for(self, batch_size: int) -> torch.LongTensor:
        """Offsets aligned to the current batch; zeros when unset."""
        offsets = getattr(self, "key_offsets", None)
        if offsets is None:
            return torch.zeros(batch_size, dtype=torch.long)
        if len(offsets) == batch_size:
            return offsets
        if len(offsets) == 1:
            return offsets.repeat(batch_size)
        raise ValueError(
            f"key_offsets holds {len(offsets)} entries but the batch has "
            f"{batch_size} rows; call preprocess(batch_size) before generate()."
        )


def unscored_detection(return_dict: bool = True) -> Union[dict, tuple]:
    """RQ2 skip contract: text cannot be scored (too short / empty window).

    Runners (`run_detectability`, `run_detectability_ckpt`) omit
    ``invalid`` / ``score is None`` pairs from TPR/FPR instead of treating
    them as 0.5 / z=0 / p=1.
    """
    if return_dict:
        return {"is_watermarked": False, "score": None, "invalid": True}
    return (False, None)


def min_detect_context_len(config) -> Optional[int]:
    """Hash / n-gram window length, or ``None`` if the detector scores the whole sequence."""
    for attr in ("ngram_len", "ngram", "prefix_length"):
        value = getattr(config, attr, None)
        if value is not None:
            return int(value)
    return None


class BaseConfig:
    """Base configuration class for watermark algorithms."""

    def __init__(self, algorithm_config_path: str, transformers_config: TransformersConfig, *args, **kwargs) -> None:
        """
        Initialize the base configuration.

        Parameters:
            algorithm_config (str): Path to the algorithm configuration file.
            transformers_config (TransformersConfig): Configuration for the transformers model.
            **kwargs: Additional parameters to override config values
        """
        # Load config file
        self.config_dict = load_config_file(f'config/{self.algorithm_name()}.json') if algorithm_config_path is None else load_config_file(algorithm_config_path)
            
        # Update config with kwargs
        if kwargs:
            self.config_dict.update(kwargs)
            
        # Load model-related configurations
        self.generation_model = transformers_config.model
        self.generation_tokenizer = transformers_config.tokenizer
        self.vocab_size = transformers_config.vocab_size
        self.device = transformers_config.device
        self.gen_kwargs = transformers_config.gen_kwargs
        self.transformers_config = transformers_config
        
        # Initialize algorithm-specific parameters
        self.initialize_parameters()
        
    def initialize_parameters(self) -> None:
        """Initialize algorithm-specific parameters. Should be overridden by subclasses."""
        raise NotImplementedError
    
    @property
    def algorithm_name(self) -> str:
        """Return the algorithm name. Should be overridden by subclasses."""
        raise NotImplementedError



class BaseWatermark:
    def __init__(self, algorithm_config: str | BaseConfig, transformers_config: TransformersConfig, *args, **kwargs) -> None:
        pass

    def generate_watermarked_text(self, prompt: str, *args, **kwargs) -> str: 
        pass

    def generate_unwatermarked_text(self, prompt: str, *args, **kwargs) -> str:
        """Generate unwatermarked text."""
        return self.generate_unwatermarked_batch(prompt, 1)[0]

    # ------------------------------------------------------------------
    # Batched generation
    #
    # One ``generate`` call with ``num_return_sequences=n`` replaces n
    # sequential calls. Besides being ~n times faster, it is the point at
    # which each sequence can be given its own watermark key: processors that
    # define ``preprocess(batch_size)`` draw one offset per row there.
    # ------------------------------------------------------------------

    @property
    def sampling_processor(self):
        """The LogitsProcessor driving watermarked sampling, or None."""
        return getattr(self, "logits_processor", None)

    def _encode_prompt(self, prompt: str):
        return self.config.generation_tokenizer(
            prompt, return_tensors="pt", add_special_tokens=True
        ).to(self.config.device)

    def generate_watermarked_batch(self, prompt: str, n_samples: int = 1) -> List[str]:
        """Generate ``n_samples`` watermarked completions in a single call."""
        processor = self.sampling_processor
        if processor is None:
            # Custom-loop methods without a processor (e.g. ITSEdit).
            return [self.generate_watermarked_text(prompt) for _ in range(n_samples)]

        if hasattr(processor, "preprocess"):
            processor.preprocess(n_samples)

        encoded_prompt = self._encode_prompt(prompt)
        generate_kwargs = dict(self.config.gen_kwargs)
        pad_token_id = self.config.generation_tokenizer.pad_token_id
        if pad_token_id is not None:
            generate_kwargs.setdefault("pad_token_id", pad_token_id)
        encoded = self.config.generation_model.generate(
            **encoded_prompt,
            logits_processor=LogitsProcessorList([processor]),
            num_return_sequences=n_samples,
            **generate_kwargs,
        )
        return safe_batch_decode(
            self.config.generation_tokenizer, encoded, skip_special_tokens=True
        )

    def generate_unwatermarked_batch(self, prompt: str, n_samples: int = 1) -> List[str]:
        """Generate ``n_samples`` unwatermarked completions in a single call."""
        encoded_prompt = self._encode_prompt(prompt)
        generate_kwargs = dict(self.config.gen_kwargs)
        pad_token_id = self.config.generation_tokenizer.pad_token_id
        if pad_token_id is not None:
            generate_kwargs.setdefault("pad_token_id", pad_token_id)
        encoded = self.config.generation_model.generate(
            **encoded_prompt,
            num_return_sequences=n_samples,
            **generate_kwargs,
        )
        return safe_batch_decode(
            self.config.generation_tokenizer, encoded, skip_special_tokens=True
        )

    # ------------------------------------------------------------------
    # Per-sample key offsets
    #
    # Only needed by detectors that score against a fixed key. EXPEdit
    # recovers its offset by searching every alignment, so it reports none.
    # ------------------------------------------------------------------

    def last_key_offsets(self) -> Optional[List[int]]:
        """Key offsets used by the most recent watermarked batch, if recorded."""
        processor = self.sampling_processor
        offsets = getattr(processor, "key_offsets", None)
        if offsets is None or not getattr(processor, "reports_key_offsets", False):
            return None
        return [int(o) for o in offsets]

    def set_key_offset(self, offset: Optional[int]) -> None:
        """Re-key the detector to score a sample generated with ``offset``."""
        processor = self.sampling_processor
        if processor is not None and hasattr(processor, "set_key_offsets"):
            processor.set_key_offsets(None if offset is None else [offset])

    def _resolve_key_offset(self, key_offset: Optional[int] = None) -> int:
        """Offset to score with: the explicit one, else whatever was last set."""
        if key_offset is not None:
            return int(key_offset)
        processor = self.sampling_processor
        if processor is None or not hasattr(processor, "offsets_for"):
            return 0
        return int(processor.offsets_for(1)[0])

    def detect_watermark(self, text:str, return_dict: bool=True, *args, **kwargs) -> Union[tuple, dict]:
        pass

    def get_data_for_visualize(self, text, *args, **kwargs) -> DataForVisualization:
        pass



