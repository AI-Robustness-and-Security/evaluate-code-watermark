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
# transformers_config.py
# Description: Configuration for transformers
# ============================================

from typing import Optional


def decode_vocab_size(tokenizer) -> Optional[int]:
    """First token id the tokenizer cannot decode (mask / clamp cutoff).

    Model output layers are often padded above the tokenizer (OpenCoder,
    Qwen2.5). Sampling those pad ids is legal for the LM but OpenCoder's
    SentencePiece ``IdToPiece`` raises ``OUT_OF_RANGE`` on decode.

    Prefer ``len(tokenizer)`` over bare SentencePiece size: OpenCoder adds
    specials above ``GetPieceSize()`` (96499) that still decode, while ids
    at/above ``len(tokenizer)`` (96541) crash. Using the SP size alone is
    safer for masking but ``len`` is the accurate undecodeable boundary.
    """
    if tokenizer is None:
        return None
    candidates = []
    try:
        n = len(tokenizer)
        if n:
            candidates.append(int(n))
    except TypeError:
        pass
    sp = getattr(tokenizer, "sp_model", None)
    if sp is not None:
        for name in ("GetPieceSize", "vocab_size"):
            fn = getattr(sp, name, None)
            if callable(fn):
                try:
                    candidates.append(int(fn()))
                    break
                except TypeError:
                    continue
    n = getattr(tokenizer, "vocab_size", None)
    if n is not None:
        candidates.append(int(n))
    if not candidates:
        return None
    # Largest reported size that is still fully decodable: for OpenCoder,
    # len=96541 > SP=96499, and 96540 decodes while 96541 does not.
    return max(candidates)


class TransformersConfig:
    """Configuration class for transformers."""

    def __init__(self, model, tokenizer, vocab_size=None, device='cuda', *args, **kwargs):
        """
            Initialize the transformers configuration.

            Parameters:
                model (object): The model object.
                tokenizer (object): The tokenizer object.
                vocab_size (int): The vocabulary size.
                device (str): The device to use.
                kwargs: Additional keyword arguments.
        """
        self.device = device
        self.model = model
        self.tokenizer = tokenizer
        self.vocab_size = len(tokenizer) if vocab_size is None else vocab_size
        self.gen_kwargs = {}
        self.gen_kwargs.update(kwargs)
        # Mirror the sampling knobs as attributes. Watermarks that apply their own
        # warpers read these via getattr(transformers_config, name, fallback); when
        # they lived only in gen_kwargs the lookup silently returned the fallback
        # and the algorithm ran at a different temperature than the baseline.
        self.temperature = self.gen_kwargs.get("temperature", 1.0)
        self.top_p = self.gen_kwargs.get("top_p", 1.0)
        self.top_k = self.gen_kwargs.get("top_k", 0)
        self.do_sample = self.gen_kwargs.get("do_sample", True)