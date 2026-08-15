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
from ..base import BaseWatermark, BaseConfig, unscored_detection
from .mersenne import MersenneRNG
from utils.utils import load_config_file
try:
    # Preferred: compiled Cython kernel (needs a C compiler; see cython_files/setup.py).
    from .cython_files.levenshtein import levenshtein
except ImportError:
    # Fallback: equivalent pure-numpy DP, validated against the .pyx recurrence.
    from ..levenshtein_numpy import levenshtein_its as levenshtein
from utils.transformers_config import TransformersConfig
from exceptions.exceptions import AlgorithmNameMismatchError
from visualize.data_for_visualization import DataForVisualization


class ITSEditConfig(BaseConfig):
    """Config class for EXPEdit algorithm, load config file and initialize parameters."""
    
    def initialize_parameters(self) -> None:
        """Initialize algorithm-specific parameters."""
        self.pseudo_length = self.config_dict['pseudo_length']
        self.sequence_length = self.config_dict['sequence_length']
        self.n_runs = self.config_dict['n_runs']
        self.p_threshold = self.config_dict['p_threshold']
        self.key = self.config_dict['key']
        self.top_k = self.config_dict['top_k']
    
    @property
    def algorithm_name(self) -> str:
        """Return the algorithm name."""
        return 'ITSEdit'


class ITSEditUtils:
    """Utility class for EXPEdit algorithm, contains helper functions."""

    def __init__(self, config: ITSEditConfig, *args, **kwargs) -> None:
        """
            Initialize the EXPEdit utility class.

            Parameters:
                config (EXPEditConfig): Configuration for the EXPEdit algorithm.
        """
        self.config = config
        torch.manual_seed(self.config.key)
        self.rng = MersenneRNG(self.config.key)

    def transform_sampling(self,probs,pi,xi):
        """Sample token using inverse transform method."""
        cdf = torch.cumsum(torch.gather(probs, 1, pi), 1)
        return torch.gather(pi, 1, torch.searchsorted(cdf, xi))
    
    def transform_key_func(self,generator,n,vocab_size):
        """Generate key for watermark."""
        pi = torch.randperm(vocab_size, generator=generator)
        xi = torch.rand((n,1), generator=generator)
        return xi,pi
    
    def value_transformation(self, value: float) -> float:
        """Transform value to range [0, 1]."""
        return value/(value + 1)

    def phi(self,tokens,n,k,generator,key_func,vocab_size,dist,null=False,normalize=False):
        '''Compute the test statistic for the watermark detection algorithm.'''
        eff_vocab_size = vocab_size
        xi,pi = key_func(generator,n,vocab_size)
        tokens = torch.argsort(pi)[tokens]
        if normalize:
            tokens = tokens.float() / vocab_size
        
        A = self.adjacency(tokens,xi,dist,k)
        closest = torch.min(A,axis=1)[0]
        min_value, min_index = torch.min(closest, 0)
        return min_value, min_index.item()

    def adjacency(self,tokens,xi,dist,k):
        '''Compute the adjacency matrix for the test statistic.'''
        m = len(tokens)
        n = len(xi)
        A = torch.empty(size=(m-(k-1),n))
        for i in range(m-(k-1)):
            for j in range(n):
                A[i][j] = dist(tokens[i:i+k],xi[(j+torch.arange(k))%n])

        return A

class ITSEdit(BaseWatermark):
    """Top-level class for the ITSEdit algorithm."""
    def __init__(self, algorithm_config: str | ITSEditConfig, transformers_config: TransformersConfig | None = None, *args, **kwargs) -> None:
        # Accept either a config path or an already-built ITSEditConfig. AutoWatermark.load
        # builds the config itself and calls watermark_class(config) with a single positional
        # argument, so requiring transformers_config here made ITSEdit unloadable via the
        # documented AutoWatermark entrypoint.
        if isinstance(algorithm_config, str):
            self.config = ITSEditConfig(algorithm_config, transformers_config)
        elif isinstance(algorithm_config, ITSEditConfig):
            self.config = algorithm_config
        else:
            raise TypeError("algorithm_config must be either a path string or a ITSEditConfig instance")
        self.utils = ITSEditUtils(self.config)
    
    def generate(self,model,prompts,vocab_size,n,m,seeds,key_func,sampler,random_offset=False):
        '''Generate watermark tokens.'''
        batch_size = len(prompts)
        generator = torch.Generator()
        xis,pis = [],[]
        # Generate keys
        for seed in seeds:
            generator.manual_seed(int(seed))
            xi,pi = key_func(generator,n,vocab_size)
            xis.append(xi.unsqueeze(0))
            pis.append(pi.unsqueeze(0))
        xis = torch.vstack(xis)
        pis = torch.vstack(pis)
        # random_offset was accepted and then ignored, so every sample started at xi[0]
        # while adjacency() still searched all n cyclic offsets and took the minimum --
        # paying a full multiple-comparison penalty for a randomisation that never
        # happened. Honour the flag, matching the reference implementation and EXPEdit's
        # `shift = torch.randint(pseudo_length, (1,))`.
        if random_offset:
            offset = torch.randint(n, size=(batch_size,), dtype=torch.int64)
        else:
            offset = torch.zeros(size=(batch_size,), dtype=torch.int64)
        inputs = prompts.to(model.device)
        attn = torch.ones_like(inputs)
        past = None
        # Generate tokens
        for i in range(m):
            with torch.no_grad():
                if past is not None:
                    output = model(inputs[:,-1:], past_key_values=past, attention_mask=attn)
                else:
                    output = model(inputs, attention_mask=attn)
            probs = torch.nn.functional.softmax(output.logits[:,-1], dim=-1).cpu()
            tokens = sampler(probs, pis, xis[torch.arange(batch_size),(offset.squeeze()+i)%n]).to(model.device)
            inputs = torch.cat([inputs, tokens], dim=-1)

            past = output.past_key_values
            attn = torch.cat([attn, attn.new_ones((attn.shape[0], 1))], dim=-1)

        return inputs.detach().cpu()
    
    def _eos_token_ids(self) -> set[int]:
        '''Collect every id that marks end-of-response for the loaded model.

        The upstream implementation hardcoded id 2 (LLaMA's </s>). That is wrong for any
        other tokenizer: on Qwen2.5 id 2 is an ordinary byte-level token, so clip() would
        cut mid-response, and the real terminators (<|endoftext|>, <|im_end|>) were kept.
        '''
        ids: set[int] = set()

        def _add(value) -> None:
            if isinstance(value, (list, tuple, set)):
                for item in value:
                    _add(item)
            elif value is not None:
                ids.add(int(value))

        _add(getattr(self.config.generation_tokenizer, 'eos_token_id', None))
        generation_config = getattr(self.config.generation_model, 'generation_config', None)
        if generation_config is not None:
            _add(getattr(generation_config, 'eos_token_id', None))
        return ids

    def clip(self,tokens):
        '''Truncate the response at the first end-of-response token.'''
        eos_ids = self._eos_token_ids()
        if not eos_ids:
            return tokens
        mask = torch.zeros_like(tokens, dtype=torch.bool)
        for eos_id in eos_ids:
            mask |= tokens == eos_id
        eos = torch.where(mask)[0]
        if len(eos) > 0:
            # truncate at the first EOS token (end of the response)
            tokens = tokens[:eos[0]]

        return tokens

    def generate_unwatermarked_text(self, prompt: str, *args, **kwargs) -> str:
        '''Generate unwatermarked text.'''
        def generate_rnd(prompts,m,model):
            inputs = prompts.to(model.device)
            attn = torch.ones_like(inputs)
            past = None
            # Seed once. Re-seeding inside the loop pinned the global RNG to the same
            # state on every step, so multinomial drew from an identical stream each time.
            torch.manual_seed(self.config.key)
            for i in range(m):
                with torch.no_grad():
                    # Feed only the newest token once a cache exists. Re-running the full
                    # prefix every step re-materialised a [1, L, vocab] logit tensor and a
                    # full-length KV cache per iteration, which is what exhausted memory.
                    if past is not None:
                        output = model(inputs[:,-1:], past_key_values=past, attention_mask=attn)
                    else:
                        output = model(inputs, attention_mask=attn)
                    
                    probs = torch.nn.functional.softmax(output.logits[:,-1], dim=-1)
                    tokens = torch.multinomial(probs,1)
                    inputs = torch.cat([inputs, tokens], dim=1)

                    past = output.past_key_values
                    attn = torch.cat([attn, attn.new_ones((attn.shape[0], 1))], dim=-1)
                    del output, probs

            return inputs.detach().cpu()
        encoded_prompt = self.config.generation_tokenizer.encode(prompt, return_tensors='pt', truncation=True, max_length=2048)[0].to(self.config.device)
        prompt_tokens = len(encoded_prompt)
        unwatermarked_prompt=generate_rnd(encoded_prompt.unsqueeze(0),self.config.sequence_length,self.config.generation_model)[0,prompt_tokens:]
        unwatermarked_sample = self.clip(unwatermarked_prompt)
        return self.config.generation_tokenizer.decode(unwatermarked_sample, skip_special_tokens=True)
    
    def generate_watermarked_text(self, prompt: str, *args, **kwargs):
        """Generate watermarked text."""
        # The watermark key must be the SAME at generation and detection: detect_watermark
        # reseeds to config.key and takes seeds[0], so generation has to derive its key the
        # identical way. Without this the key seeds came from whatever global RNG state
        # happened to be current, so every sample after the first was watermarked under a
        # key the detector never tests against -- the detector was scoring noise.
        torch.manual_seed(self.config.key) # check if this is needed!
        seeds = torch.randint(2**32, (self.config.sequence_length,))
        # Encode prompt
        encoded_prompt = self.config.generation_tokenizer.encode(prompt, return_tensors='pt', truncation=True, max_length=2048)[0].to(self.config.device)
        prompt_tokens = len(encoded_prompt)
        generate_watermark = lambda prompt,seed : self.generate(self.config.generation_model,
                                                       prompt,
                                                       self.config.vocab_size,
                                                       self.config.pseudo_length,
                                                       self.config.sequence_length,
                                                       seed,
                                                       self.utils.transform_key_func,
                                                       self.utils.transform_sampling,
                                                       random_offset=True)
        watermark_sample=generate_watermark(encoded_prompt.unsqueeze(0), seeds[0].unsqueeze(0))[0,prompt_tokens:]
        watermarked_sample = self.clip(watermark_sample)
        return self.config.generation_tokenizer.decode(watermarked_sample, skip_special_tokens=True)
    
    def permutation_test(self,tokens,vocab_size,n,k,seed,test_stat,n_runs=100,max_seed=100000):
        '''Permutation test for watermark detection.'''
        torch.manual_seed(self.config.key)
        generator = torch.Generator()
        generator.manual_seed(int(seed))

        test_result,_= test_stat(tokens=tokens,
                                n=n,
                                k=k,
                                generator=generator,
                                vocab_size=vocab_size)
        p_val = 0
        for run in range(n_runs):
            pi = torch.randperm(vocab_size)
            tokens = torch.argsort(pi)[tokens]
            
            seed = torch.randint(high=max_seed,size=(1,)).item()
            generator.manual_seed(int(seed))
            null_result,_ = test_stat(tokens=tokens,
                                    n=n,
                                    k=k,
                                    generator=generator,
                                    vocab_size=vocab_size,
                                    null=True)
            # assuming lower test values indicate presence of watermark
            p_val += (null_result <= test_result).float() / n_runs
        
        return p_val
    
    def transform_edit_score(self,tokens,xi,gamma=1):
        '''Compute the edit score between two sequences.'''
        return levenshtein(tokens.numpy(),xi.squeeze().numpy(),gamma)
    
    def detect_watermark(self, text: str, return_dict: bool = True, *args, **kwargs):
        """Detect watermark in the text."""
        encoded_text = self.config.generation_tokenizer.encode(text, return_tensors='pt', truncation=True,max_length=2048)[0]
        if encoded_text.numel() == 0:
            return unscored_detection(return_dict)
        torch.manual_seed(self.config.key)
        seeds = torch.randint(2**32, (self.config.sequence_length,))
        test_stat = lambda tokens,n,k,generator,vocab_size,null=False : self.utils.phi(tokens=tokens,
                                                                        n=n,
                                                                        k=k,
                                                                        generator=generator,
                                                                        key_func=self.utils.transform_key_func,
                                                                        vocab_size=self.config.vocab_size,
                                                                        dist=lambda x,y : self.transform_edit_score(x,y,1),
                                                                        null=False,
                                                                        normalize=True)
        test = lambda tokens,seed : self.permutation_test(tokens,
                                             self.config.vocab_size,
                                             self.config.pseudo_length,
                                             len(tokens),
                                             seed,
                                             test_stat,
                                             n_runs=self.config.n_runs,)
        pval_watermark = test(encoded_text, seeds[0])
        if return_dict:
            return {"is_watermarked": (pval_watermark<=self.config.p_threshold).item(), "score": pval_watermark.item()}
        else:
            return ((pval_watermark<=self.config.p_threshold).item(), pval_watermark.item())
    
    def get_data_for_visualization(self, text: str, *args, **kwargs):
        """Get data for visualization."""

        pass