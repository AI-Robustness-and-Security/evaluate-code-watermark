# Copyright 2024–2025 evaluate-code-watermark.
#
# Standalone multi-sample generation for shared RQ1/RQ2 cache.

from __future__ import annotations

import argparse
import random

import numpy as np
import torch

from experiments.common import (
    add_shared_args,
    chdir_project_root,
    load_code_model,
    load_dataset,
    load_watermark,
    resolve_dtype_name,
)
from experiments.generation_cache import build_cache_path, generate_or_load


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_generate(args: argparse.Namespace) -> dict:
    set_seed(args.seed)
    dataset = load_dataset(
        args.dataset,
        data_source=args.data_source,
        max_samples=args.max_samples,
        language=args.language,
        library=args.library,
        from_huggingface=args.from_huggingface,
        mbpp_zero_shot=args.mbpp_zero_shot,
    )
    transformers_config = load_code_model(
        args.model,
        device=args.device,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        dtype=args.dtype,
    )
    watermark = load_watermark(args.algorithm, transformers_config, args.config_path)

    cache = generate_or_load(
        watermark=watermark,
        dataset=dataset,
        algorithm=args.algorithm,
        dataset_name=args.dataset,
        model=args.model,
        n_samples=args.n_samples,
        output_dir=args.output_dir,
        generations_path=args.generations_path,
        reuse_generations=args.reuse_generations and not args.force_regenerate,
        force_regenerate=args.force_regenerate,
        seed=args.seed,
        max_new_tokens=args.max_new_tokens,
        config_path=args.config_path,
        temperature=args.temperature,
        top_p=args.top_p,
        dtype=resolve_dtype_name(args.dtype, args.device),
        prompt_mode=args.prompt_mode,
        language=args.language,
        library=args.library,
        batch_size=args.gen_batch_size,
    )
    path = build_cache_path(
        args.output_dir,
        args.algorithm,
        args.dataset,
        args.model,
        args.n_samples,
        args.generations_path,
        prompt_mode=args.prompt_mode,
        language=args.language,
        library=args.library,
        temperature=args.temperature,
        top_p=args.top_p,
    )
    print(
        f"Cache ready: {path} "
        f"({len(cache['tasks'])} tasks × {args.n_samples} samples)"
    )
    return cache


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate watermarked/unwatermarked samples for shared RQ1/RQ2 cache."
    )
    add_shared_args(parser)
    return parser


if __name__ == "__main__":
    chdir_project_root()
    run_generate(build_parser().parse_args())
