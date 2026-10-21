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

# ============================================
# synthid.py
# Description: Implementation of SynthID algorithm
# ============================================

import torch
import numpy as np
from math import sqrt
from functools import partial
from ..base import BaseWatermark, BaseConfig, KeyedProcessorMixin, unscored_detection
from .detector import get_detector
from utils.utils import load_config_file
from utils.transformers_config import TransformersConfig
from transformers import LogitsProcessor, LogitsProcessorList
from visualize.data_for_visualization import DataForVisualization
from exceptions.exceptions import AlgorithmNameMismatchError, InvalidWatermarkModeError


class SynthIDConfig(BaseConfig):
    """Config class for SynthID algorithm, load config file and initialize parameters."""
    
    def initialize_parameters(self) -> None:
        """Initialize algorithm-specific parameters."""
        self.ngram_len = self.config_dict['ngram_len']
        self.keys = self.config_dict['keys']
        self.sampling_table_size = self.config_dict['sampling_table_size']
        self.sampling_table_seed = self.config_dict['sampling_table_seed']
        self.context_history_size = self.config_dict['context_history_size']
        self.detector_name = self.config_dict['detector_type']
        self.threshold = self.config_dict['threshold']
        self.watermark_mode = self.config_dict['watermark_mode']
        self.num_leaves = self.config_dict['num_leaves']
        # Continuous U[0,1] g-values (GoF paper) vs discrete Bernoulli(0.5) (MarkLLM default).
        self.g_distribution = self.config_dict.get('g_distribution', 'bernoulli')
        # One key offset per sampled sequence. With a single shared key, every
        # sample of a prompt is reweighted by the same g-values, so repeated
        # samples collapse onto the same tokens.
        self.per_sample_keys = bool(self.config_dict.get('per_sample_keys', False))

        # Validate detect mode
        if self.watermark_mode not in ['distortionary', 'non-distortionary']:
            raise InvalidWatermarkModeError(self.watermark_mode)
        if self.g_distribution not in ['uniform', 'bernoulli']:
            raise ValueError(
                f"Invalid g_distribution: {self.g_distribution}. "
                "Expected 'uniform' (continuous) or 'bernoulli' (discrete)."
            )
        
        # top_k bounds the tournament candidate set. The continuous (uniform) g-value
        # path compares every candidate against every other in
        # SynthIDUtils.sum_probs_for_lower_g_values, which allocates a
        # (top_k x top_k) mask per layer — O(vocab^2) and multi-GB if left unbounded
        # (151936^2 x 4B = 92GB on Qwen2.5). Prefer the algorithm config, then
        # transformers_config, then unbounded.
        self.top_k = self.config_dict.get(
            'top_k', getattr(self.transformers_config, 'top_k', -1)
        )
        if self.g_distribution == 'uniform' and self.top_k <= 0:
            raise ValueError(
                "Continuous SynthID (g_distribution='uniform') requires a positive "
                "top_k: the tournament comparison is O(top_k^2) per layer and will "
                "exhaust memory over a full vocabulary. Set 'top_k' in "
                "config/SynthID.json (e.g. 40)."
            )
        
    @property
    def algorithm_name(self) -> str:
        """Return the algorithm name."""
        return 'SynthID'

class SynthIDUtils:
    """Utility class for SynthID algorithm, contains helper functions."""

    def __init__(self, config: SynthIDConfig, *args, **kwargs) -> None:
        self.config = config
        self.rng = torch.Generator(device=self.config.device)
        self.rng.manual_seed(self.config.sampling_table_seed)
        
    def accumulate_hash(
        self,
        current_hash: torch.LongTensor,
        data: torch.LongTensor,
        multiplier: int = 6364136223846793005,
        increment: int = 1,
    ) -> torch.LongTensor:
        """Accumulate hash of data on current hash.

        Method uses adapted linear congruential generator with newlib/musl parameters.

        This function has following property -
        f(x, data[T]) = f(f(x, data[:T - 1]), data[T])

        This function expects current_hash.shape and data.shape[:-1] to
        match/broadcastable.

        Args:
            current_hash: (shape,)
            data: (shape, tensor_len)
            multiplier: (int) multiplier of linear congruential generator
            increment: (int) increment of linear congruential generator

        Returns:
            updated hash (shape,)
        """
        for i in range(data.shape[-1]):
            current_hash = torch.add(current_hash, data[..., i])
            current_hash = torch.mul(current_hash, multiplier)
            current_hash = torch.add(current_hash, increment)
        return current_hash

    def sum_probs_for_lower_g_values(self, g_values_at_depth, probs):
        """Sum of probabilities for tokens with g-values less than each token's g-value."""
        batch_size, _ = g_values_at_depth.shape
        result = torch.zeros_like(probs)

        for b in range(batch_size):
            g_values_expanded = g_values_at_depth[b].unsqueeze(1)
            g_values_transposed = g_values_at_depth[b].unsqueeze(0)
            comparison_mask = g_values_transposed < g_values_expanded
            result[b] = torch.sum(comparison_mask * probs[b].unsqueeze(0), dim=1)

        return result

    def update_scores(
        self,
        g_distribution: str,
        scores: torch.FloatTensor,
        g_values: torch.FloatTensor,
    ) -> torch.FloatTensor:
        """Updates scores using the g values.

        We assume that the scores are in the log space.
        Args:
            g_distribution: 'uniform' (continuous) or 'bernoulli' (discrete).
            scores: Scores (batch_size, vocab_size).
            g_values: G values (batch_size, vocab_size, depth).

        Returns:
            Updated scores (batch_size, vocab_size).
        """
        _, _, depth = g_values.shape
        device = scores.device

        probs = torch.softmax(scores, dim=1)

        if g_distribution == 'uniform':
            for i in range(depth):
                g_values_at_depth = g_values[:, :, i]
                prob_lower_g_values = self.sum_probs_for_lower_g_values(g_values_at_depth, probs)
                probs = probs * (probs + 2 * prob_lower_g_values)
                probs = probs / torch.sum(probs, dim=1, keepdim=True)
        else:
            for i in range(depth):
                g_values_at_depth = g_values[:, :, i]
                g_mass_at_depth = (g_values_at_depth * probs).sum(axis=1, keepdims=True)
                probs = probs * (1 + g_values_at_depth - g_mass_at_depth)

        log_probs = torch.log(probs)
        log_probs = torch.where(
            torch.isfinite(log_probs), log_probs, torch.tensor(-1e12, device=device)
        )
        return log_probs

    def update_scores_distortionary(
        self,
        scores: torch.FloatTensor,
        g_values: torch.FloatTensor,
        num_leaves: int,
    ) -> torch.FloatTensor:
        """Update scores using the g values for distortionary tournament watermarking.

        We assume that the scores are in the log space.
        Args:
            scores: Scores (batch_size, vocab_size).
            g_values: G values (batch_size, vocab_size, depth).
            num_leaves: Number of leaves per node in the tournament tree.

        Returns:
            Updated scores (batch_size, vocab_size).
        """
        _, _, depth = g_values.shape
        device = scores.device

        probs = torch.softmax(scores, dim=1)

        for i in range(depth):
            g_values_at_depth = g_values[:, :, i]
            g_mass_at_depth = (g_values_at_depth * probs).sum(axis=1, keepdims=True)
            coeff_not_in_g = (1 - g_mass_at_depth)**(num_leaves - 1)
            coeff_in_g = (1 - (1 - g_mass_at_depth)**(num_leaves)) / g_mass_at_depth
            coeffs = torch.where(
                torch.logical_and(g_values_at_depth == 1, probs > 0),
                coeff_in_g, coeff_not_in_g)
            probs = probs * coeffs

        log_probs = torch.log(probs)
        log_probs = torch.where(
            torch.isfinite(log_probs), log_probs, torch.tensor(-1e12, device=device)
        )
        return log_probs
    
    def mean_score_numpy(self, g_values, mask):
        """
        Args:
            g_values: shape [batch_size, seq_len, watermarking_depth]
            mask: shape [batch_size, seq_len]
        Returns:
            scores: shape [batch_size]
        """
        watermarking_depth = g_values.shape[-1]
        num_unmasked = np.sum(mask, axis=1)  # shape [batch_size]
        return np.sum(g_values * np.expand_dims(mask, 2), axis=(1, 2)) / (
                watermarking_depth * num_unmasked
        )
    
    def weighted_mean_score_numpy(
        self,
        g_values: np.ndarray,
        mask: np.ndarray,
        weights: np.ndarray = None,
    ) -> np.ndarray:
        """Computes the Weighted Mean score.

        Args:
            g_values: g-values of shape [batch_size, seq_len, watermarking_depth]
            mask: A binary array shape [batch_size, seq_len] indicating which g-values
                should be used. g-values with mask value 0 are discarded
            weights: array of non-negative floats, shape [watermarking_depth]. The
                weights to be applied to the g-values. If not supplied, defaults to
                linearly decreasing weights from 10 to 1

        Returns:
            Weighted Mean scores, of shape [batch_size]. This is the mean of the
            unmasked g-values, re-weighted using weights.
        """
        watermarking_depth = g_values.shape[-1]

        if weights is None:
            weights = np.linspace(start=10, stop=1, num=watermarking_depth)

        # Normalise weights so they sum to watermarking_depth
        weights *= watermarking_depth / np.sum(weights)

        # Apply weights to g-values
        g_values = g_values * np.expand_dims(weights, axis=(0, 1))

        num_unmasked = np.sum(mask, axis=1)  # shape [batch_size]
        return np.sum(g_values * np.expand_dims(mask, 2), axis=(1, 2)) / (
            watermarking_depth * num_unmasked
        )


class SynthIDState:
  """SynthID watermarking state."""

  def __init__(
      self,
      batch_size: int,
      ngram_len: int,
      context_history_size: int,
      device: torch.device,
  ):
    """Initializes the state.

    Args:
      batch_size: Batch size.
      ngram_len: Ngram length.
      context_history_size: Size of the tensor to keep track of seen contexts.
      device: Device to use.
    """
    self.context = torch.zeros(
        (batch_size, ngram_len - 1),
        dtype=torch.int64,
        device=device,
    )
    self.context_history = torch.zeros(
        (batch_size, context_history_size),
        dtype=torch.int64,
        device=device,
    )
    self.num_calls = 0


class SynthIDLogitsProcessor(KeyedProcessorMixin, LogitsProcessor):
    """LogitsProcessor for SynthID algorithm, process logits to add watermark."""

    def __init__(self, config: SynthIDConfig, utils: SynthIDUtils, *args, **kwargs) -> None:
        self.config = config
        self.utils = utils
        self.state = None
        self.key_offsets = None
        
        # Initialize parameters from config
        self.ngram_len = config.ngram_len
        self.keys = torch.tensor(config.keys, device=config.device)
        self.sampling_table_size = config.sampling_table_size
        self.context_history_size = config.context_history_size
        self.device = config.device
        
        # Initialize sampling table: continuous U[0,1] or discrete Bernoulli(0.5)
        if self.config.g_distribution == 'uniform':
            self.sampling_table = torch.rand(
                size=(self.sampling_table_size,),
                generator=self.utils.rng,
                device=self.device,
            )
        else:
            self.sampling_table = torch.randint(
                low=0,
                high=2,
                size=(self.sampling_table_size,),
                generator=self.utils.rng,
                device=self.device,
            )

    def preprocess(self, batch_size: int) -> None:
        """Reset per-sequence state before a new ``generate`` call.

        ``state`` is sized by the batch on first use and carries the rolling
        context window, so reusing it across calls would leak the previous
        batch's context (and mismatch its width when the batch size changes).
        """
        self.state = None
        if self.config.per_sample_keys:
            super().preprocess(batch_size)
        else:
            self.key_offsets = None

    def _batch_keys(self, batch_size: int) -> torch.LongTensor:
        """Watermarking keys per row, shape (batch_size, 1, depth, 1)."""
        offsets = self.offsets_for(batch_size).to(device=self.keys.device)
        return (self.keys[None, :] + offsets[:, None])[:, None, :, None]

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        """Process logits to add watermark."""
        # Tournament reweighting must run on the *sampling* distribution
        # (after temperature). HF applies TemperatureLogitsWarper *after*
        # LogitsProcessors, so we temper here, reweight, then multiply by T
        # again: warper's ``scores / T`` recovers ``log(reweighted_probs)``.
        # (Leaving reweighting on raw T=1 logits was crushing natural mass,
        # e.g. ``def``≈0.92 → ~0 in favor of ``#`` / ``import``.)
        temperature = float(
            getattr(getattr(self.config, "transformers_config", None), "temperature", 1.0)
            or 1.0
        )
        if temperature <= 0:
            temperature = 1.0
        scores_processed = scores.float() / temperature
        batch_size, vocab_size = scores.shape

        if self.config.top_k > 0:
            top_k_result = torch.topk(scores_processed, k=self.config.top_k, dim=1)
            scores_top_k = top_k_result.values
            # scores_top_k shape [batch_size, top_k]
            top_k_indices = top_k_result.indices
            # top_k_indices shape [batch_size, top_k]
        else:
            scores_top_k = scores_processed
            top_k_indices = torch.stack([
                torch.arange(vocab_size, device=self.device)
                for _ in range(batch_size)
            ])
        
        # Initialize state if needed. Seed the n-gram window from the prompt:
        # zeros keyed the first watermarked tokens off a fake empty context.
        if self.state is None:
            ctx_len = self.ngram_len - 1
            if input_ids.shape[1] >= ctx_len:
                context = input_ids[:, -ctx_len:].to(dtype=torch.int64)
            else:
                pad = torch.zeros(
                    (batch_size, ctx_len - input_ids.shape[1]),
                    dtype=torch.int64,
                    device=self.device,
                )
                context = torch.cat(
                    (pad, input_ids.to(dtype=torch.int64)), dim=1
                )
            self.state = {
                "context": context.clone(),
                "context_history": torch.zeros(
                    (batch_size, self.context_history_size),
                    dtype=torch.int64,
                    device=self.device,
                ),
                "num_calls": 0,
            }
        
        # Update context with last input token
        if self.state["num_calls"] > 0:
            self.state["context"] = torch.cat((self.state["context"], input_ids[:, -1:]), dim=1)
            self.state["context"] = self.state["context"][:, 1:]
        
        self.state["num_calls"] += 1
        
        # Generate ngram keys and sample g values
        ngram_keys, hash_context = self._compute_keys(self.state["context"], top_k_indices)
        g_values = self.sample_g_values(ngram_keys)
        
        if self.config.watermark_mode == "non-distortionary":
            # Update scores based on g values
            updated_scores = self.utils.update_scores(
                self.config.g_distribution, scores_top_k, g_values
            )

            hash_context = hash_context[:, None]
            is_repeated = (self.state["context_history"] == hash_context).any(dim=1, keepdim=True)
            self.state["context_history"] = torch.cat(
                (hash_context, self.state["context_history"]), dim=1
            )[:, :-1]

        elif self.config.watermark_mode == "distortionary":
            # Update scores based on g values
            updated_scores = self.utils.update_scores_distortionary(
                scores_top_k, g_values, self.config.num_leaves
            )
            is_repeated = torch.tensor([False] * batch_size, device=self.device)

        # updated_scores are log(reweighted_probs) over the candidate set.
        # Scale by T so HF's TemperatureLogitsWarper yields those log-probs.
        updated_scores = updated_scores * temperature

        # Repeated contexts skip the watermark: keep raw logits (HF will /T).
        original_top_k = torch.gather(scores, 1, top_k_indices)
        chosen_top_k = torch.where(is_repeated, original_top_k, updated_scores)

        if self.config.top_k > 0:
            # Scatter the candidate scores back over the full vocabulary. Tokens outside
            # the top-k set are masked out, which is what top-k sampling means; without
            # this the processor returns a (batch, top_k) tensor and generate() fails on
            # the shape mismatch against (batch, vocab_size).
            result = torch.full_like(scores, float("-inf"))
            return result.scatter(1, top_k_indices, chosen_top_k)

        return chosen_top_k

    def _compute_keys(self, context: torch.LongTensor, top_k_indices: torch.LongTensor) -> tuple[torch.LongTensor, torch.LongTensor]:
        """Compute ngram keys for given context and possible next tokens."""
        batch_size = context.shape[0]
        
        # Initial hash of context
        hash_result = torch.ones(batch_size, device=self.device, dtype=torch.long)
        hash_context = self.utils.accumulate_hash(hash_result, context)
        
        # Compute hash for each possible continuation
        hash_result = torch.vmap(self.utils.accumulate_hash, in_dims=(None, 1), out_dims=1)(
            hash_context, top_k_indices[:, :, None]
        )
        
        # Add watermarking keys
        keys = self._batch_keys(batch_size)
        hash_result = torch.vmap(self.utils.accumulate_hash, in_dims=(None, 2), out_dims=2)(
            hash_result, keys
        )
        
        return hash_result, hash_context

    def sample_g_values(self, ngram_keys: torch.LongTensor) -> torch.LongTensor:
        """Sample g values from pre-computed sampling table."""
        ngram_keys = ngram_keys % self.sampling_table_size
        sampling_table = self.sampling_table.reshape((1, 1, self.sampling_table_size))
        return torch.take_along_dim(sampling_table, indices=ngram_keys, dim=2)
    
    def compute_g_values(
        self,
        input_ids: torch.LongTensor,
    ) -> torch.LongTensor:
        """Computes g values for each ngram from the given sequence of tokens.

        Args:
            input_ids: Input token ids (batch_size, input_len).

        Returns:
            G values (batch_size, input_len - (ngram_len - 1), depth).
        """
        batch_size, input_len = input_ids.shape
        depth = len(self.config.keys)
        if input_len < self.ngram_len:
            return torch.zeros(
                (batch_size, 0, depth),
                device=input_ids.device,
                dtype=torch.float32,
            )
        ngrams = input_ids.unfold(dimension=1, size=self.ngram_len, step=1)
        ngram_keys = self.compute_ngram_keys(ngrams)
        return self.sample_g_values(ngram_keys)
    
    def compute_ngram_keys(
      self,
        ngrams: torch.LongTensor,
    ) -> torch.LongTensor:
        """Computes random keys for each ngram and depth.

        Args:
            ngrams: Ngrams (batch_size, num_ngrams, ngram_len).

        Returns:
            ngram keys (batch_size, num_ngrams, depth).
        """
        if len(ngrams.shape) != 3:
            raise ValueError(
                "Ngrams should be of shape (batch_size, num_ngrams, ngram_len), but"
                f" is {ngrams.shape}"
        )
        if ngrams.shape[2] != self.ngram_len:
            raise ValueError(
                "Ngrams should be of shape (batch_size, num_ngrams, ngram_len),"
                f" where ngram_len is {self.ngram_len}, but is {ngrams.shape}"
            )
        batch_size, _, _ = ngrams.shape

        hash_result = torch.ones(batch_size, device=self.device, dtype=torch.long)
        # hash_result shape [batch_size,]
        # ngrams shape [batch_size, num_ngrams, ngram_len]
        hash_result = torch.vmap(
            self.utils.accumulate_hash, in_dims=(None, 1), out_dims=1
        )(hash_result, ngrams)
        # hash_result shape [batch_size, num_ngrams]

        keys = self._batch_keys(batch_size)
        # hash_result shape [batch_size, num_ngrams]
        # keys shape [batch_size, 1, depth, 1]
        hash_result = torch.vmap(
            self.utils.accumulate_hash, in_dims=(None, 2), out_dims=2
        )(hash_result, keys)
        # hash_result shape [batch_size, num_ngrams, depth]

        return hash_result

    def compute_eos_token_mask(
        self,
        input_ids: torch.LongTensor,
        eos_token_id: int,
    ) -> torch.LongTensor:
        """Computes repetitions mask.

        1 stands for ngrams that don't contain EOS tokens and vice versa.

        Args:
            input_ids: Input token ids (batch_size, input_len).
            eos_token_id: EOS token ID.

        Returns:
            EOS token mask (batch_size, input_len).
        """
        noneos_masks = []
        all_eos_equated = input_ids == eos_token_id
        for eos_equated in all_eos_equated:
            nonzero_idx = torch.nonzero(eos_equated)
            noneos_mask = torch.ones_like(eos_equated)
            if nonzero_idx.shape[0] != 0:
                noneos_mask[nonzero_idx[0][0]:] = 0
            noneos_masks.append(noneos_mask)
        return torch.stack(noneos_masks, dim=0)

    def compute_context_repetition_mask(
        self,
        input_ids: torch.LongTensor,
    ) -> torch.LongTensor:
        """Computes repetition mask.

        0 and 1 stand for repeated and not repeated context n-1 grams respectively.

        Args:
            input_ids: Input token ids (batch_size, input_len).

        Returns:
            Repetitions mask (batch_size, input_len - (ngram_len - 1)).
        """
        batch_size, input_len = input_ids.shape
        if input_len < self.ngram_len:
            return torch.zeros(
                (batch_size, 0),
                device=input_ids.device,
                dtype=torch.long,
            )
        state = SynthIDState(
            batch_size=batch_size,
            ngram_len=self.ngram_len,
            context_history_size=self.context_history_size,
            device=self.device,
        )
        contexts = input_ids[:, :-1].unfold(
            dimension=1,
            size=self.ngram_len - 1,
            step=1,
        )
        _, num_contexts, _ = contexts.shape

        are_repeated_contexts = []
        for i in range(num_contexts):
            context = contexts[:, i, :]
            hash_result = torch.ones(batch_size, device=self.device, dtype=torch.long)
            context_hash = self.utils.accumulate_hash(hash_result, context)[
                :, None
            ]
            is_repeated_context = (state.context_history == context_hash).any(
                dim=1,
                keepdim=True,
            )
            are_repeated_contexts.append(is_repeated_context)
            state.context_history = torch.concat(
                (context_hash, state.context_history),
                dim=1,
            )[:, :-1]
        are_repeated_contexts = torch.concat(are_repeated_contexts, dim=1)

        return torch.logical_not(are_repeated_contexts)


class SynthID(BaseWatermark):
    """Top-level class for SynthID algorithm."""

    def __init__(self, algorithm_config: str | SynthIDConfig, transformers_config: TransformersConfig | None = None, *args, **kwargs) -> None:
        if isinstance(algorithm_config, str):
            self.config = SynthIDConfig(algorithm_config, transformers_config)
        elif isinstance(algorithm_config, SynthIDConfig):
            self.config = algorithm_config
        else:
            raise TypeError("algorithm_config must be either a path string or a SynthIDConfig instance")
        
        self.utils = SynthIDUtils(self.config)
        self.logits_processor = SynthIDLogitsProcessor(self.config, self.utils)
        self.detector = get_detector(self.config.detector_name, self.logits_processor)
    
    def generate_watermarked_text(self, prompt: str, *args, **kwargs) -> str:
        """Generate watermarked text."""
        return self.generate_watermarked_batch(prompt, 1)[0]
    
    def get_pivotal(self, text: str):
        """Return per-token mean g-values (pivotal stats) and raw g-values.

        Used by GoF detection: under continuous uniform g-values, the mean over
        depth is Irwin–Hall / depth and is transformed to Uniform via PIT.

        Returns:
            pivotal: np.ndarray shape (seq_len_after_ngram,)
            g_values: np.ndarray shape (seq_len_after_ngram, depth)
            For texts of length ``<= ngram_len``, returns empty arrays (caller skips).
        """
        encoded_text = self.config.generation_tokenizer(
            text,
            return_tensors="pt",
            add_special_tokens=False,
        )["input_ids"].to(self.config.device)
        if encoded_text.shape[-1] <= self.config.ngram_len:
            empty = np.array([], dtype=np.float64)
            return empty, np.zeros((0, self.watermarking_depth), dtype=np.float64)
        g_values = self.logits_processor.compute_g_values(encoded_text)
        pivotal = torch.mean(g_values.float(), dim=-1)
        return pivotal.squeeze().cpu().numpy(), g_values.squeeze().cpu().numpy()

    @property
    def watermarking_depth(self) -> int:
        """Number of tournament layers (= len(keys))."""
        return len(self.config.keys)

    def detect_watermark(self, text: str, return_dict: bool = True, *args, **kwargs):
        """Detect watermark in the text.
        
        Args:
            text (str): Text to detect watermark in
            return_dict (bool): Whether to return results as dictionary
            
        Returns:
            Union[Dict[str, Union[bool, float]], Tuple[bool, float]]: Detection results.
            Texts of length ``<= ngram_len`` are not scored: dict form sets
            ``invalid=True`` and ``score=None`` so callers can skip them.
        """
        # Encode text to token ids
        encoded_text = self.config.generation_tokenizer(
            text, 
            return_tensors="pt", 
            add_special_tokens=False
        )["input_ids"].to(self.config.device)

        # Too short for an n-gram: skip (do not invent a neutral score).
        if encoded_text.shape[-1] <= self.config.ngram_len:
            return unscored_detection(return_dict)
        
        # Compute g-values for the text
        g_values = self.logits_processor.compute_g_values(encoded_text)
        
        # Create eos mask
        eos_mask = self.logits_processor.compute_eos_token_mask(
            input_ids=encoded_text,
            eos_token_id=self.config.generation_tokenizer.eos_token_id
        )[:, self.config.ngram_len - 1:]
        
        if self.config.watermark_mode == "non-distortionary":
            context_repetition_mask = self.logits_processor.compute_context_repetition_mask(
                input_ids=encoded_text
            )
            combined_mask = context_repetition_mask * eos_mask
        elif self.config.watermark_mode == "distortionary":
            combined_mask = eos_mask
        
        # Calculate mean score
        g_values_np = g_values.float().cpu().numpy()
        mask_np = combined_mask.cpu().numpy()
        score = self.detector.detect(g_values_np, mask_np)[0]  # Take first element as we have batch_size=1
    
        # Determine if text is watermarked based on score
        # A positive score indicates watermarking
        is_watermarked = score > self.config.threshold
        
        if return_dict:
            return {"is_watermarked": bool(is_watermarked), "score": float(score)}
        else:
            return (is_watermarked, float(score))
        
    def get_data_for_visualization(self, text: str, *args, **kwargs) -> DataForVisualization:
        """Get data for visualization."""
        encoded_text = self.config.generation_tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0].to(self.config.device)
        
        # Placeholder for visualization data generation
        decoded_tokens = []
        highlight_values = []
        
        for token_id in encoded_text:
            token = self.config.generation_tokenizer.decode(token_id.item())
            decoded_tokens.append(token)
            highlight_values.append(0)  # Placeholder values
        
        return DataForVisualization(decoded_tokens, highlight_values)