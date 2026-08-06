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
from utils.transformers_config import TransformersConfig
from watermark.auto_watermark import AutoWatermark

ALGORITHM_NAMES = ["KGW", "SWEET", "SynthID", "Unbiased", "EXPEdit", "ITSEdit", "PF"]
DATASET_NAMES = ["humaneval", "mbpp", "ds1000", "humanevalpack"]

DEFAULT_MODEL = "facebook/opt-1.3b"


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
    parser.add_argument("--language", type=str, default=None, help="HumanEvalPack language filter.")
    parser.add_argument("--library", type=str, default=None, help="DS-1000 library filter.")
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
    return parser


def resolve_device(device: Optional[str] = None) -> str:
    if device:
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_dataset(
    name: str,
    data_source: Optional[str] = None,
    max_samples: int = 20,
    language: Optional[str] = None,
    library: Optional[str] = None,
    from_huggingface: bool = False,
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
) -> TransformersConfig:
    """Load a causal LM + tokenizer into TransformersConfig."""
    device = resolve_device(device)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    # Force float32: several watermarks (e.g. Unbiased) push logits through numpy, and
    # numpy has no bfloat16. Code models such as Qwen2.5-Coder default to bfloat16.
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32).to(device)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    return TransformersConfig(
        model=model,
        tokenizer=tokenizer,
        # Must match the model's logit dimension, not len(tokenizer). Models like
        # Qwen2.5 pad the output layer (151936) above the tokenizer length (151665),
        # so vocab-sized watermark tables indexed by sampled token ids overflow.
        vocab_size=_model_vocab_size(model, tokenizer),
        device=device,
        max_new_tokens=max_new_tokens,
        do_sample=True,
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


def ensure_output_dir(path: str | Path) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def write_json(path: str | Path, payload) -> Path:
    path = Path(path)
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
