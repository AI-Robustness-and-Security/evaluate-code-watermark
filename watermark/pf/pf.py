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

# ==============================================
# pf.py
# Description: Implementation of PF algorithm
# ==============================================

from typing import List, Optional

import numpy as np
import torch
from scipy.stats import gamma
from transformers import LogitsProcessor

from ..base import (
    BaseConfig,
    BaseWatermark,
    KeyedProcessorMixin,
    build_sampling_warpers,
    mask_undecodable_token_ids,
    unscored_detection,
)
from utils.transformers_config import TransformersConfig

# Diffuses a per-sample key offset into the context-derived seed. Offset 0 is a
# no-op, so single-key behaviour matches the pre-batching implementation.
_OFFSET_MULTIPLIER = 6364136223846793005
_SEED_MODULUS = 2 ** 64 - 1


# PF algorithm configuration class
class PFConfig(BaseConfig):
    """Config class for PF algorithm, load config file and initialize parameters."""
    def initialize_parameters(self) -> None:
        """Initialize algorithm-specific parameters."""
        self.payload = self.config_dict['payload']
        self.salt_key = self.config_dict['salt_key']
        self.ngram = self.config_dict['ngram']
        self.seed = self.config_dict['seed']
        self.seeding = self.config_dict['seeding']

    @property
    def algorithm_name(self) -> str:
        """Return algorithm name."""
        return 'PF'


class PFUtils:
    """Utility class for PF algorithm, contains helper functions."""
    def __init__(self, config: PFConfig, *args, **kwargs) -> None:
        """
            Initialize the PF utility class.

            Parameters:
                config (PFConfig): Configuration for the PF algorithm.
        """
        self.config = config
        self.pad_id = config.generation_tokenizer.pad_token_id if config.generation_tokenizer.pad_token_id is not None else config.generation_tokenizer.eos_token_id
        self.eos_id = config.generation_tokenizer.eos_token_id
        self.hashtable = torch.randperm(1000003)
        self.rng = torch.Generator(device=self.config.device)
        self.rng.manual_seed(self.config.seed)

    def hashint(self, integer_tensor: torch.LongTensor) -> torch.LongTensor:
        """Adapted from https://github.com/jwkirchenbauer/lm-watermarking"""
        return self.hashtable[integer_tensor.cpu() % len(self.hashtable)]


    def get_seed_rng(self, input_ids: torch.LongTensor, key_offset: int = 0) -> int:
        """get a random seed according to input tokens and the sample's key offset."""
        if self.config.seeding == 'hash':
            seed = self.config.seed
            for i in input_ids:
                seed = (seed * self.config.salt_key + i.item()) % _SEED_MODULUS
        elif self.config.seeding == 'additive':
            seed = self.config.salt_key * torch.sum(input_ids).item()
            seed = self.hashint(seed)
        elif self.config.seeding == 'skip':
            seed = self.config.salt_key * input_ids[0].item()
            seed = self.hashint(seed)
        elif self.config.seeding == 'min':
            seed = self.hashint(self.config.salt_key * input_ids)
            seed = torch.min(seed).item()
        if key_offset:
            seed = (int(seed) * _OFFSET_MULTIPLIER + int(key_offset)) % _SEED_MODULUS
        return int(seed)

    def key_stream(self, ngram_tokens: torch.LongTensor, key_offset: int = 0) -> torch.Tensor:
        """Per-position uniform key vector for one sequence."""
        self.rng.manual_seed(self.get_seed_rng(ngram_tokens, key_offset))
        rs = torch.rand(
            self.config.vocab_size, generator=self.rng, device=self.rng.device
        )
        return rs.roll(-self.config.payload)

    def score_tok(self, ngram_tokens: List[int], token_id: int, key_offset: int = 0) -> torch.Tensor:
        """calculate scores of each token."""
        self.rng.manual_seed(
            self.get_seed_rng(torch.tensor(ngram_tokens), key_offset)
        )
        rs = torch.rand(self.config.vocab_size, generator=self.rng, device=self.rng.device)
        # avoid log(0)
        rs[rs == 0] = 1e-4
        scores = -rs.log().roll(-token_id)
        return scores

    def get_threshold(self, n_tokens: int, alpha: float = 0.01) -> float:
        """calculate threshold for PF algorithm."""
        if n_tokens <= self.config.ngram:
            return float('inf')

        k = n_tokens - self.config.ngram
        threshold = gamma.ppf(1 - alpha, a=k, scale=1)
        return threshold

    def get_scores_by_t(
            self,
            text: str,
            scoring_method: str = "none",
            ntoks_max: int = None,
            payload_max: int = 0,
            key_offset: int = 0,
    ) -> np.array :
        """
        Get score increment for each token in list of texts.
        Args:
            texts: list of texts
            scoring_method:
                'none': score all ngrams
                'v1': only score tokens for which wm window is unique
                'v2': only score unique {wm window+tok} is unique
            ntoks_max: maximum number of tokens
            payload_max: maximum number of messages
            key_offset: per-sample key offset used at generation time
        Output:
            score_lists: list of [np array of score increments for every token and payload] for each text
        """
        tokens_id = self.config.generation_tokenizer.encode(text, add_special_tokens=False)
        if ntoks_max is not None:
            tokens_id = tokens_id[:ntoks_max]

        total_len = len(tokens_id)
        start_pos = self.config.ngram + 1
        rts = []
        seen_ntuples = set()

        for cur_pos in range(start_pos, total_len):
            ngram_tokens = tokens_id[cur_pos - self.config.ngram: cur_pos]
            if scoring_method == 'v1':
                tup_for_unique = tuple(ngram_tokens)
                if tup_for_unique in seen_ntuples:
                    continue
                seen_ntuples.add(tup_for_unique)
            elif scoring_method == 'v2':
                tup_for_unique = tuple(ngram_tokens + [tokens_id[cur_pos]])
                if tup_for_unique in seen_ntuples:
                    continue
                seen_ntuples.add(tup_for_unique)

            rt = self.score_tok(ngram_tokens, tokens_id[cur_pos], key_offset)
            rt = rt[:payload_max + 1]
            rts.append(rt)

        return np.array([rt.cpu().numpy() for rt in rts])

    def get_scores(self,score_lists: np.array) -> float:
        """calculate sum of PF score."""
        if len(score_lists) == 0:
            return 0
        aggregated_score = sum(score_lists)
        return aggregated_score


class PFLogitsProcessor(KeyedProcessorMixin, LogitsProcessor):
    """Permute-and-flip decoding as a batched LogitsProcessor.

    Selects ``argmax(log p - log r)`` where ``r`` is a keyed uniform vector, so
    the returned scores are a one-hot. That makes HF's own temperature/top-p
    warpers no-ops, hence the warpers are applied here first.
    """

    def __init__(self, config: PFConfig, utils: PFUtils) -> None:
        self.config = config
        self.utils = utils
        self.warpers = build_sampling_warpers(config)
        self.key_offsets = None
        self.counter = 0

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        batch_size = input_ids.shape[0]
        offsets = self.offsets_for(batch_size)

        scores = mask_undecodable_token_ids(
            scores, self.config.generation_tokenizer
        )
        for warper in self.warpers:
            scores = warper(input_ids, scores)

        log_probs = torch.log_softmax(scores.float(), dim=-1)
        picks = torch.empty(batch_size, dtype=torch.long, device=scores.device)
        for b in range(batch_size):
            ngram_tokens = input_ids[b, -self.config.ngram:]
            rs = self.utils.key_stream(ngram_tokens, int(offsets[b])).to(scores.device)
            picks[b] = torch.argmax(log_probs[b] - rs.log())

        self.counter += 1
        out = torch.full_like(scores, float("-inf"))
        return out.scatter(1, picks.unsqueeze(-1), 0.0)


class PF(BaseWatermark):
    def __init__(self, algorithm_config: str | PFConfig, transformers_config: TransformersConfig | None = None, *args,
                 **kwargs) -> None:
        """
            Initialize the PF algorithm.

            Parameters:
                algorithm_config (str): Path to the algorithm configuration file.
                transformers_config (TransformersConfig): Configuration for the transformers model.
        """
        if isinstance(algorithm_config, str):
            self.config = PFConfig(algorithm_config, transformers_config)
        elif isinstance(algorithm_config, PFConfig):
            self.config = algorithm_config
        else:
            raise TypeError("algorithm_config must be either a path string or a PFConfig instance")

        self.utils = PFUtils(self.config)
        self.logits_processor = PFLogitsProcessor(self.config, self.utils)

    def generate_watermarked_text(self, prompt: str, *args, **kwargs) -> str:
        """Generate watermarked text using the PF algorithm."""
        return self.generate_watermarked_batch(prompt, 1)[0]

    def detect_watermark(
        self,
        text: str,
        return_dict: bool = True,
        key_offset: Optional[int] = None,
        *args,
        **kwargs,
    ):
        """Detect watermark in the text.

        ``key_offset`` must match the offset the sample was generated with; the
        harness records it per sample in the generation cache.
        """

        tokens_id = self.config.generation_tokenizer.encode(text, add_special_tokens=False)
        # Scoring starts at position ngram+1; shorter texts used to get score 0.
        if len(tokens_id) <= self.config.ngram:
            return unscored_detection(return_dict)

        scores = self.utils.get_scores_by_t(
            text, key_offset=self._resolve_key_offset(key_offset)
        )
        score = self.utils.get_scores(scores)
        alpha = self.config.gen_kwargs.get("alpha", 0.01)
        threshold = self.utils.get_threshold(len(scores), alpha)
        # get_scores sums over tokens and returns one entry per payload slot, i.e. shape
        # (payload_max + 1,). numpy >= 2 rejects float() on a size-1 array, so reduce
        # explicitly: with payload=0 there is a single slot, and for multi-bit payloads
        # PF is scored on the best-scoring slot.
        score_arr = np.asarray(score, dtype=float).reshape(-1)
        score = float(score_arr.max()) if score_arr.size else 0.0
        result = bool(score > threshold)
        if return_dict:
            return {"is_watermarked": result, "score": score}
        else:
            return (result, score)

    def get_data_for_visualize(self, text, *args, **kwargs):
        pass
