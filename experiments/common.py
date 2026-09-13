# Copyright 2024 THU-BPM MarkLLM / evaluate-code-watermark.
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

"""Shared helpers for code-watermark experiment scripts (RQ1–RQ4)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from evaluation.dataset import (
    BaseDataset,
    DS1000Dataset,
    HumanEvalDataset,
    HumanEvalPackDataset,
    MBPPDataset,
)
from utils.transformers_config import TransformersConfig, decode_vocab_size
from watermark.auto_watermark import AutoWatermark

ALGORITHM_NAMES = ["KGW", "SWEET", "SynthID", "Unbiased", "EXPEdit", "ITSEdit", "PF"]
DATASET_NAMES = ["humaneval", "mbpp", "ds1000", "humanevalpack"]

DEFAULT_MODEL = "bigcode/starcoder2-7b"


def add_shared_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Attach common CLI flags used by all RQ runners."""
    parser.add_argument(
        "--algorithm",
        type=str,
        default="KGW",
        choices=ALGORITHM_NAMES,
        help="Watermark algorithm load key.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="humaneval",
        choices=DATASET_NAMES,
        help="Code benchmark name.",
    )
    parser.add_argument(
        "--data_source",
        type=str,
        default=None,
        help="Optional local path to JSON/JSONL for the chosen dataset.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help="HuggingFace model id or local path for code generation.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device string (default: cuda if available else cpu).",
    )
    parser.add_argument("--max_samples", type=int, default=20, help="Max benchmark samples.")
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs",
        help="Root directory for JSON/CSV experiment outputs.",
    )
    parser.add_argument(
        "--language",
        type=str,
        default=None,
        help="Required for HumanEvalPack: cpp, java, or js.",
    )
    parser.add_argument(
        "--library",
        type=str,
        default=None,
        help="Optional DS-1000 library filter (numpy, pandas, …). Default: all.",
    )
    parser.add_argument(
        "--from_huggingface",
        action="store_true",
        help="If local JSONL is missing, download once via datasets.load_dataset.",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=200,
        help="Generation length passed to TransformersConfig.",
    )
    parser.add_argument(
        "--config_path",
        type=str,
        default=None,
        help="Optional algorithm JSON config path (default: config/{algorithm}.json).",
    )
    parser.add_argument(
        "--mbpp_zero_shot",
        action="store_true",
        help="Disable MBPP 3-shot InCoder prompts (code-watermark default is few-shot).",
    )
    parser.add_argument(
        "--prompt_mode",
        type=str,
        default="completion",
        choices=["completion", "instruct"],
        help=(
            "How to feed the dataset prompt to generate. "
            "'completion' uses the raw task prefix (StarCoder-style fill-in). "
            "'instruct' wraps it with the tokenizer chat template "
            "(user turn, add_generation_prompt=True) for chat/instruct models."
        ),
    )
    # Multi-sample / Pass@k / shared cache
    parser.add_argument(
        "--n_samples",
        type=int,
        default=20,
        help="Number of samples per prompt for Pass@k and shared detection cache.",
    )
    parser.add_argument(
        "--pass_k",
        type=int,
        nargs="+",
        default=[1, 10],
        help="k values for Pass@k (default: 1 10). Requires n_samples >= max(k).",
    )
    parser.add_argument(
        "--generations_path",
        type=str,
        default=None,
        help="Optional explicit path to generation cache JSON.",
    )
    parser.add_argument(
        "--reuse_generations",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reuse existing generation cache when present (default: true).",
    )
    parser.add_argument(
        "--force_regenerate",
        action="store_true",
        help="Ignore existing cache and regenerate samples.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.2,
        help=(
            "Sampling temperature for generation (code-watermark eval default 0.2). "
            "EXPEdit embeds almost no signal near T=0.2 (near one-hot); use T≈1.0 "
            "for detectability studies. Non-default T/top_p get separate cache paths."
        ),
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=0.95,
        help="Nucleus sampling top_p (code-watermark eval default 0.95).",
    )
    parser.add_argument(
        "--gen_batch_size",
        type=int,
        default=None,
        help=(
            "Sequences per generate() call (num_return_sequences). Defaults to "
            "--n_samples; lower it for 7B models if generation OOMs."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="RNG seed for reproducible multi-sample generation.",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=["bfloat16", "float16", "float32", "bf16", "fp16", "fp32"],
        help=(
            "Model weight dtype (default: bfloat16). Aliases: bf16/fp16/fp32. "
            "Use float32 if a detector path cannot handle reduced precision."
        ),
    )
    return parser


_DTYPE_ALIASES = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
    "float32": torch.float32,
    "fp32": torch.float32,
}


def resolve_device(device: Optional[str] = None) -> str:
    if device:
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def resolve_torch_dtype(
    dtype: Optional[str] = None,
    device: Optional[str] = None,
) -> torch.dtype:
    """Resolve CLI dtype string; default bfloat16 (override with --dtype float32)."""
    if dtype is not None:
        key = dtype.lower()
        if key not in _DTYPE_ALIASES:
            raise ValueError(f"Unknown dtype '{dtype}'. Choose from {list(_DTYPE_ALIASES)}")
        return _DTYPE_ALIASES[key]
    device = resolve_device(device)
    if device.startswith("cuda") or device.startswith("hip"):
        return torch.bfloat16
    return torch.float32


def dtype_name(dtype: torch.dtype) -> str:
    """Canonical name for cache meta / logs."""
    if dtype == torch.bfloat16:
        return "bfloat16"
    if dtype == torch.float16:
        return "float16"
    if dtype == torch.float32:
        return "float32"
    return str(dtype).replace("torch.", "")


def resolve_dtype_name(
    dtype: Optional[str] = None,
    device: Optional[str] = None,
) -> str:
    """Canonical dtype string after applying defaults."""
    return dtype_name(resolve_torch_dtype(dtype, device=device))


def load_dataset(
    name: str,
    data_source: Optional[str] = None,
    max_samples: int = 20,
    language: Optional[str] = None,
    library: Optional[str] = None,
    from_huggingface: bool = False,
    mbpp_zero_shot: bool = False,
) -> BaseDataset:
    """Factory returning HumanEval / MBPP / DS-1000 / HumanEvalPack loaders."""
    key = name.lower().replace("-", "").replace("_", "")
    if key in ("humaneval",):
        return HumanEvalDataset(
            data_source=data_source,
            max_samples=max_samples,
            from_huggingface=from_huggingface,
        )
    if key in ("mbpp",):
        return MBPPDataset(
            data_source=data_source,
            max_samples=max_samples,
            from_huggingface=from_huggingface,
            few_shot=not mbpp_zero_shot,
        )
    if key in ("ds1000", "ds-1000"):
        return DS1000Dataset(
            data_source=data_source,
            max_samples=max_samples,
            library=library,
            from_huggingface=from_huggingface,
        )
    if key in ("humanevalpack",):
        return HumanEvalPackDataset(
            data_source=data_source,
            max_samples=max_samples,
            language=language,
            from_huggingface=from_huggingface,
        )
    raise ValueError(f"Unknown dataset '{name}'. Choose from {DATASET_NAMES}.")


def _model_vocab_size(model, tokenizer) -> int:
    """Return the model's output logit dimension, falling back to tokenizer length.

    Watermarks build vocab-sized tables (green lists, g-value tables, Gumbel keys) and
    index them with token ids sampled from the model's logits. If the table is sized by
    len(tokenizer) but the model emits more logits, sampling a high id raises IndexError.
    """
    output_embeddings = model.get_output_embeddings()
    if output_embeddings is not None and hasattr(output_embeddings, "weight"):
        return int(output_embeddings.weight.shape[0])
    config_vocab = getattr(model.config, "vocab_size", None)
    if config_vocab:
        return int(config_vocab)
    return len(tokenizer)


def load_code_model(
    model_name: str,
    device: Optional[str] = None,
    max_new_tokens: int = 200,
    temperature: float = 0.2,
    top_p: float = 0.95,
    do_sample: bool = True,
    dtype: Optional[str] = None,
) -> TransformersConfig:
    """Load a causal LM + tokenizer into TransformersConfig.

    ``dtype`` defaults to bfloat16 (``--dtype bfloat16``). Detectors that push
    logits through numpy should cast with ``.float()`` before ``.numpy()``;
    Unbiased already does this. Use ``--dtype float32`` if needed.
    """
    device = resolve_device(device)
    resolved_dtype = resolve_torch_dtype(dtype, device=device)
    print(f"Loading model {model_name} on device={device} dtype={dtype_name(resolved_dtype)}")
    # OpenCoder and similar HF repos ship custom tokenizer/model code; without
    # this, from_pretrained prompts interactively and then times out.
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    # Prefer `dtype=` (transformers ≥4.56); `torch_dtype=` is deprecated.
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=resolved_dtype,
        trust_remote_code=True,
    ).to(device)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is not None:
        model.config.pad_token_id = tokenizer.pad_token_id
        generation_config = getattr(model, "generation_config", None)
        if generation_config is not None:
            generation_config.pad_token_id = tokenizer.pad_token_id
    model_vocab = _model_vocab_size(model, tokenizer)
    decode_cutoff = decode_vocab_size(tokenizer)
    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        temperature=temperature,
        top_p=top_p,
        pad_token_id=tokenizer.pad_token_id,
    )
    # OpenCoder/Qwen pad the LM head past the tokenizer; suppress those ids so
    # unwatermarked sampling (and any processor that misses the logit mask)
    # cannot emit pieces that crash SentencePiece on decode.
    if decode_cutoff is not None and model_vocab > decode_cutoff:
        gen_kwargs["suppress_tokens"] = list(range(decode_cutoff, model_vocab))
    return TransformersConfig(
        model=model,
        tokenizer=tokenizer,
        # Must match the model's logit dimension, not len(tokenizer). Models like
        # Qwen2.5 pad the output layer (151936) above the tokenizer length (151665),
        # so vocab-sized watermark tables indexed by sampled token ids overflow.
        vocab_size=model_vocab,
        device=device,
        **gen_kwargs,
    )


def load_watermark(
    algorithm_name: str,
    transformers_config: TransformersConfig,
    config_path: Optional[str] = None,
):
    """Thin wrapper around AutoWatermark.load."""
    if algorithm_name not in ALGORITHM_NAMES:
        raise ValueError(f"Algorithm '{algorithm_name}' not in {ALGORITHM_NAMES}")
    path = config_path or f"config/{algorithm_name}.json"
    return AutoWatermark.load(
        algorithm_name,
        algorithm_config=path,
        transformers_config=transformers_config,
    )


def resolve_project_path(path: str | Path) -> Path:
    """Resolve relative paths against the project root (stable if cwd changes)."""
    p = Path(path)
    if not p.is_absolute():
        p = project_root() / p
    return p


def ensure_output_dir(path: str | Path) -> Path:
    out = resolve_project_path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def write_json(path: str | Path, payload) -> Path:
    path = resolve_project_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)
    return path


def project_root() -> Path:
    """Return evaluate-code-watermark root (parent of experiments/)."""
    return Path(__file__).resolve().parent.parent


def chdir_project_root() -> None:
    """Ensure relative dataset/config paths resolve when scripts are run from elsewhere."""
    root = project_root()
    os.chdir(root)
