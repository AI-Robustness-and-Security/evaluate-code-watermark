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

# ================================================
# exp_edit.py
# Description: Implementation of EXPEdit algorithm
# ================================================

import torch
import numpy as np
from math import log
from transformers import LogitsProcessor
from ..base import (
    BaseWatermark,
    BaseConfig,
    KeyedProcessorMixin,
    build_sampling_warpers,
    mask_undecodable_token_ids,
    unscored_detection,
)
from .mersenne import MersenneRNG
try:
    from .cython_files.levenshtein import levenshtein
except ImportError:
    from ..levenshtein_numpy import levenshtein_exp as levenshtein
from utils.transformers_config import TransformersConfig
from visualize.data_for_visualization import DataForVisualization


class EXPEditConfig(BaseConfig):
    """Config class for EXPEdit algorithm, load config file and initialize parameters."""

    def initialize_parameters(self) -> None:
        """Initialize algorithm-specific parameters."""
        self.pseudo_length = self.config_dict['pseudo_length']
        self.n_runs = self.config_dict['n_runs']
        self.p_threshold = self.config_dict['p_threshold']
        self.key = self.config_dict['key']
        self.top_k = self.config_dict['top_k']
        # Optional ACW-style block size; None/0 => full-sequence (MarkLLM one_run).
        raw = self.config_dict.get('block_size', None)
        self.block_size = None if raw in (None, 0) else int(raw)

    @property
    def algorithm_name(self) -> str:
        """Return the algorithm name."""
        return 'EXPEdit'


class EXPEditUtils:
    """Utility class for EXPEdit algorithm, contains helper functions."""

    def __init__(self, config: EXPEditConfig, *args, **kwargs) -> None:
        self.config = config
        self.rng = MersenneRNG(self.config.key)
        self.xi = (torch.tensor([self.rng.rand() for _ in range(self.config.pseudo_length * self.config.vocab_size)])
                   .view(self.config.pseudo_length, self.config.vocab_size))

    def exp_sampling(self, probs: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """Sample token using exponential distribution."""
        if self.config.top_k <= 0:
            return torch.argmax(u ** (1 / probs), axis=1).unsqueeze(-1)
        top_k = min(self.config.top_k, probs.size(-1))
        top_probs, top_indices = torch.topk(probs, top_k, dim=-1)
        sampled_indices = torch.argmax(u.gather(-1, top_indices) ** (1 / top_probs), dim=-1)
        return top_indices.gather(-1, sampled_indices.unsqueeze(-1))

    def value_transformation(self, value: float) -> float:
        """Transform value to range [0, 1]."""
        return value/(value + 1)

    def resolve_block_size(self, num_tokens: int, block_size=None) -> int:
        k = self.config.block_size if block_size is None else block_size
        if k is None or int(k) > int(num_tokens):
            return int(num_tokens)
        return int(k)

    def detect_cost(self, tokens: np.ndarray, xi: np.ndarray, block_size=None, gamma: float = 0.0):
        """Min soft-Levenshtein over sliding length-k windows × key shifts (ACW-compatible)."""
        tokens = np.asarray(tokens, dtype=np.int64)
        m = len(tokens)
        if m == 0:
            return 0.0, 0, 0, 0
        k = self.resolve_block_size(m, block_size)
        n = len(xi)
        best = float("inf")
        best_i, best_j = 0, 0
        for i in range(m - (k - 1)):
            window = tokens[i : i + k]
            for j in range(n):
                cost = float(levenshtein(window, xi[(j + np.arange(k)) % n], gamma))
                if cost < best:
                    best, best_i, best_j = cost, i, j
        return best, best_i, best_j, k

    def one_run(self, tokens: np.ndarray, xi: np.ndarray) -> tuple:
        """Full-sequence alignment search (legacy MarkLLM helper)."""
        k = len(tokens)
        n = len(xi)
        A = np.empty((1, n))
        for i in range(1):
            for j in range(n):
                A[i][j] = levenshtein(tokens[i:i+k], xi[(j+np.arange(k)) % n], 0.0)
        return np.min(A), np.argmin(A)


class EXPEditLogitsProcessor(KeyedProcessorMixin, LogitsProcessor):
    """EXPEdit exponential sampling as a batched LogitsProcessor."""

    reports_key_offsets = False

    def __init__(self, config: EXPEditConfig, utils: "EXPEditUtils") -> None:
        self.config = config
        self.utils = utils
        self.warpers = build_sampling_warpers(config)
        self.key_offset_space = config.pseudo_length
        self.key_offsets = None
        self.counter = 0

    def reference_scores(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        """The distribution the one-hot pick in ``__call__`` follows on average over keys."""
        scores = mask_undecodable_token_ids(scores, self.config.generation_tokenizer)
        for warper in self.warpers:
            scores = warper(input_ids, scores)
        return scores

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        batch_size = input_ids.shape[0]
        shifts = self.offsets_for(batch_size)
        scores = mask_undecodable_token_ids(scores, self.config.generation_tokenizer)
        for warper in self.warpers:
            scores = warper(input_ids, scores)
        probs = torch.softmax(scores.float(), dim=-1).cpu()
        pseudo_length = self.config.pseudo_length
        u = torch.stack(
            [self.utils.xi[(int(shifts[b]) + self.counter) % pseudo_length, :] for b in range(batch_size)]
        )
        picks = self.utils.exp_sampling(probs, u).to(scores.device)
        self.counter += 1
        out = torch.full_like(scores, float("-inf"))
        return out.scatter(1, picks.reshape(-1, 1), 0.0)


class EXPEdit(BaseWatermark):
    """Top-level class for the EXPEdit algorithm."""

    def __init__(self, algorithm_config: str | EXPEditConfig, transformers_config: TransformersConfig | None = None, *args, **kwargs) -> None:
        if isinstance(algorithm_config, str):
            self.config = EXPEditConfig(algorithm_config, transformers_config)
        elif isinstance(algorithm_config, EXPEditConfig):
            self.config = algorithm_config
        else:
            raise TypeError("algorithm_config must be either a path string or a EXPEditConfig instance")
        self.utils = EXPEditUtils(self.config)
        self.logits_processor = EXPEditLogitsProcessor(self.config, self.utils)

    def generate_watermarked_text(self, prompt: str, *args, **kwargs):
        """Generate watermarked text."""
        return self.generate_watermarked_batch(prompt, 1)[0]

    def detect_watermark(self, text: str, return_dict: bool = True, token_ids=None, *args, **kwargs):
        """Detect watermark (MarkLLM full-seq by default; ACW block-k if block_size set)."""
        if token_ids is not None:
            encoded_text = np.asarray(list(token_ids), dtype=np.int64)
        else:
            encoded_text = self.config.generation_tokenizer.encode(
                text, return_tensors='pt', add_special_tokens=False
            ).numpy()[0]
            encoded_text = np.asarray(encoded_text, dtype=np.int64)
        if encoded_text.size == 0:
            return unscored_detection(return_dict)

        xi = self.utils.xi.numpy()
        # Prefer ACW block search when configured; else full-sequence one_run.
        if self.config.block_size:
            test_result, _, _, _ = self.utils.detect_cost(encoded_text, xi)
        else:
            test_result, _ = self.utils.one_run(encoded_text, xi)

        p_val = 0
        for _ in range(self.config.n_runs):
            xi_alternative = np.random.rand(self.config.pseudo_length, self.config.vocab_size).astype(np.float32)
            if self.config.block_size:
                null_result, _, _, _ = self.utils.detect_cost(encoded_text, xi_alternative)
            else:
                null_result, _ = self.utils.one_run(encoded_text, xi_alternative)
            if null_result <= test_result:
                p_val += 1
        p_val = (p_val + 1.0) / (self.config.n_runs + 1.0)
        is_watermarked = p_val < self.config.p_threshold

        if return_dict:
            return {"is_watermarked": is_watermarked, "score": p_val}
        return (is_watermarked, p_val)

    def get_data_for_visualization(self, text: str, *args, **kwargs):
        """Get data for visualization."""
        encoded_text = self.config.generation_tokenizer.encode(text, return_tensors='pt', add_special_tokens=False).numpy()[0]
        _, index = self.utils.one_run(encoded_text, self.utils.xi.numpy())
        random_numbers = self.utils.xi[(index + np.arange(len(encoded_text))) % len(self.utils.xi)]
        highlight_values = []
        for i in range(0, len(encoded_text)):
            r = random_numbers[i][encoded_text[i]]
            v = log(1/(1 - r))
            v = self.utils.value_transformation(v)
            highlight_values.append(v)
        decoded_tokens = [self.config.generation_tokenizer.decode(token_id.item()) for token_id in encoded_text]
        return DataForVisualization(decoded_tokens, highlight_values)
