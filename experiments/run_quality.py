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

"""
RQ1: code quality via unbiased Pass@k (Chen et al.).

Uses a shared generation cache with RQ2. Primary metric backend:
HuggingFace evaluate.load("code_eval") for HumanEval / MBPP.
Requires HF_ALLOW_CODE_EVAL=1.
"""

from __future__ import annotations

import argparse
import os
import random
from typing import Any, Dict, List

import numpy as np
import torch

from evaluation.tools.code_completion import postprocess_completion
from evaluation.tools.pass_at_k import (
    code_eval_reference_string,
    full_program_from_completion,
)
from evaluation.tools.text_quality_analyzer import PassOrNotJudger
from experiments.common import (
    add_shared_args,
    chdir_project_root,
    ensure_output_dir,
    load_code_model,
    load_dataset,
    load_watermark,
    resolve_dtype_name,
    write_json,
)
from experiments.generation_cache import build_cache_path, generate_or_load

CODE_EVAL_DATASETS = {"humaneval", "mbpp"}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _quality_postprocess(completion: str, dataset_name: str) -> str:
    """Ensure dataset stop truncation (idempotent if cache already postprocessed)."""
    return postprocess_completion(completion, dataset_name)


def _predictions_and_references(cache: Dict[str, Any], which: str) -> tuple[List[List[str]], List[str]]:
    """Build code_eval predictions (full programs) and reference strings."""
    dataset_name = cache.get("meta", {}).get("dataset", "")
    predictions: List[List[str]] = []
    references: List[str] = []
    for task in cache["tasks"]:
        ref = task["reference"]
        references.append(code_eval_reference_string(ref))
        completions = [_quality_postprocess(c, dataset_name) for c in task[which]]
        predictions.append(
            [full_program_from_completion(ref, comp) for comp in completions]
        )
    return predictions, references


def _run_code_eval(predictions: List[List[str]], references: List[str], pass_k: List[int]) -> Dict[str, Any]:
    os.environ.setdefault("HF_ALLOW_CODE_EVAL", "1")
    from evaluate import load

    metric = load("code_eval")
    # HF code_eval accepts k as list
    results, pass_info = metric.compute(
        references=references,
        predictions=predictions,
        k=pass_k,
    )
    return {"results": results, "pass_info": pass_info}


def _pass1_judger_smoke(cache: Dict[str, Any]) -> Dict[str, float]:
    """Optional debug: PassOrNotJudger on sample 0 only."""
    judger = PassOrNotJudger()
    wm_scores = []
    unwm_scores = []
    dataset_name = cache.get("meta", {}).get("dataset", "")
    for task in cache["tasks"]:
        ref = task["reference"]
        wm0 = (
            _quality_postprocess(task["watermarked"][0], dataset_name)
            if task["watermarked"]
            else ""
        )
        unwm0 = (
            _quality_postprocess(task["unwatermarked"][0], dataset_name)
            if task["unwatermarked"]
            else ""
        )
        wm_scores.append(judger.analyze(wm0, ref))
        unwm_scores.append(judger.analyze(unwm0, ref))
    return {
        "watermarked_pass1_mean": float(np.mean(wm_scores)) if wm_scores else 0.0,
        "unwatermarked_pass1_mean": float(np.mean(unwm_scores)) if unwm_scores else 0.0,
    }


def run_quality(args: argparse.Namespace) -> dict:
    if args.dataset not in CODE_EVAL_DATASETS and not args.pass1_judger:
        raise ValueError(
            f"Official Pass@k via code_eval supports {sorted(CODE_EVAL_DATASETS)} "
            f"in this pass (got {args.dataset}). Use --pass1_judger for a smoke check, "
            "or wait for HumanEvalPack/DS-1000 harness wiring."
        )

    max_k = max(args.pass_k) if args.pass_k else 1
    if args.n_samples < max_k:
        raise ValueError(
            f"--n_samples ({args.n_samples}) must be >= max(--pass_k) ({max_k})"
        )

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
        dtype=resolve_dtype_name(args.dtype, args.device),
        prompt_mode=args.prompt_mode,
    )
    gens_path = build_cache_path(
        args.output_dir,
        args.algorithm,
        args.dataset,
        args.model,
        args.n_samples,
        args.generations_path,
        prompt_mode=args.prompt_mode,
    )

    payload: Dict[str, Any] = {
        "rq": "RQ1",
        "metric": "pass@k (code_eval unbiased estimator)",
        "algorithm": args.algorithm,
        "dataset": args.dataset,
        "model": args.model,
        "max_samples": args.max_samples,
        "n_samples": args.n_samples,
        "pass_k": args.pass_k,
        "generations_path": str(gens_path),
        "temperature": args.temperature,
        "seed": args.seed,
        "prompt_mode": args.prompt_mode,
    }

    if args.dataset in CODE_EVAL_DATASETS:
        wm_pred, refs = _predictions_and_references(cache, "watermarked")
        unwm_pred, _ = _predictions_and_references(cache, "unwatermarked")
        print("Running code_eval on watermarked samples...")
        wm_eval = _run_code_eval(wm_pred, refs, args.pass_k)
        print("Running code_eval on unwatermarked samples...")
        unwm_eval = _run_code_eval(unwm_pred, refs, args.pass_k)
        payload["watermarked"] = wm_eval["results"]
        payload["unwatermarked"] = unwm_eval["results"]
        # pass_info can be large; keep aggregate results primarily
        payload["notes"] = (
            "Unbiased Pass@k via evaluate.load('code_eval') (Chen et al. Fig. 3). "
            "Set HF_ALLOW_CODE_EVAL=1. Generations shared with RQ2 detectability."
        )

    if args.pass1_judger:
        payload["pass1_judger"] = _pass1_judger_smoke(cache)

    out_dir = ensure_output_dir(f"{args.output_dir}/quality")
    out_path = out_dir / f"{args.algorithm}_{args.dataset}_pass.json"
    write_json(out_path, payload)
    print(f"Wrote {out_path}")
    if "watermarked" in payload:
        print("watermarked:", payload["watermarked"])
        print("unwatermarked:", payload["unwatermarked"])
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="RQ1: unbiased Pass@k quality evaluation (shared generation cache)."
    )
    add_shared_args(parser)
    parser.add_argument(
        "--pass1_judger",
        action="store_true",
        help="Also run PassOrNotJudger on sample 0 (debug / smoke).",
    )
    return parser


if __name__ == "__main__":
    chdir_project_root()
    run_quality(build_parser().parse_args())
