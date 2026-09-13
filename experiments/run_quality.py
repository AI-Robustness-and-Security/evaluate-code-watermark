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

Uses a shared generation cache with RQ2.
  humaneval / mbpp     — HuggingFace evaluate.load("code_eval")
  humanevalpack        — Muennighoff/code_eval_octopack (cpp / java / js)
  ds1000               — HKUNLP problem.test + Chen estimator
Requires HF_ALLOW_CODE_EVAL=1 for the evaluate metrics.
"""

from __future__ import annotations

import argparse
import os
import random
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from evaluation.tools.code_completion import postprocess_completion
from evaluation.tools.cpp_exec import compute_cpp_pass_at_k
from evaluation.tools.humanevalpack_eval import (
    LANGUAGE_TO_NUM_WORKERS,
    LANGUAGE_TO_TIMEOUT,
    octopack_language,
    prepare_octopack_predictions,
)
from evaluation.tools.pass_at_k import (
    assemble_program,
    code_eval_reference_string,
    mean_pass_at_ks,
)
from evaluation.tools.text_quality_analyzer import DS1000Judger, PassOrNotJudger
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
from experiments.generation_cache import (
    build_cache_path,
    dataset_filename_slug,
    model_slug,
    generate_or_load,
    prompt_mode_filename_suffix,
)

CODE_EVAL_DATASETS = {"humaneval", "mbpp"}
OCTOPACK_DATASETS = {"humanevalpack"}
DS1000_DATASETS = {"ds1000"}
QUALITY_DATASETS = CODE_EVAL_DATASETS | OCTOPACK_DATASETS | DS1000_DATASETS


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _quality_postprocess(
    completion: str, dataset_name: str, language: Optional[str] = None
) -> str:
    """Ensure dataset stop truncation (idempotent if cache already postprocessed)."""
    return postprocess_completion(completion, dataset_name, language=language)


def _assembled_predictions(
    cache: Dict[str, Any], which: str
) -> tuple[List[List[str]], List[dict]]:
    dataset_name = cache.get("meta", {}).get("dataset", "")
    predictions: List[List[str]] = []
    refs: List[dict] = []
    for task in cache["tasks"]:
        ref = task["reference"]
        refs.append(ref)
        lang = ref.get("language")
        completions = [
            _quality_postprocess(c, dataset_name, lang) for c in task[which]
        ]
        predictions.append(
            [assemble_program(ref, comp) for comp in completions]
        )
    return predictions, refs


def _predictions_and_references(
    cache: Dict[str, Any], which: str
) -> tuple[List[List[str]], List[str]]:
    """Build code_eval predictions (full programs) and reference strings."""
    predictions, refs = _assembled_predictions(cache, which)
    return predictions, [code_eval_reference_string(ref) for ref in refs]


def _run_code_eval(
    predictions: List[List[str]], references: List[str], pass_k: List[int]
) -> Dict[str, Any]:
    os.environ.setdefault("HF_ALLOW_CODE_EVAL", "1")
    from evaluate import load

    metric = load("code_eval")
    results, pass_info = metric.compute(
        references=references,
        predictions=predictions,
        k=pass_k,
    )
    return {"results": results, "pass_info": pass_info}


def _run_octopack(
    predictions: List[List[str]],
    references: List[str],
    language: str,
    pass_k: List[int],
) -> Dict[str, Any]:
    os.environ.setdefault("HF_ALLOW_CODE_EVAL", "1")
    from evaluate import load

    lang = (language or "").strip().lower()
    prepared = prepare_octopack_predictions(predictions, lang)

    if lang == "cpp":
        # OctoPack's C++ path runs binaries with no rlimits and orphans them on
        # timeout; generated code with unsigned-underflow loop bounds can then
        # exhaust host memory. Use the sandboxed runner instead.
        results, pass_info = compute_cpp_pass_at_k(
            prepared,
            references,
            k=pass_k,
            num_workers=LANGUAGE_TO_NUM_WORKERS.get(lang, 4),
        )
        return {"results": results, "pass_info": pass_info}

    metric = load("Muennighoff/code_eval_octopack")
    kwargs = {
        "references": references,
        "predictions": prepared,
        "language": octopack_language(lang),
        "timeout": LANGUAGE_TO_TIMEOUT.get(lang, 10),
        "num_workers": LANGUAGE_TO_NUM_WORKERS.get(lang, 1),
    }
    try:
        results, pass_info = metric.compute(**kwargs, k=pass_k)
    except TypeError:
        results, pass_info = metric.compute(**kwargs)
    if isinstance(results, dict) and pass_k:
        keep = {f"pass@{k}" for k in pass_k}
        results = {k: v for k, v in results.items() if k in keep} or results
    return {"results": results, "pass_info": pass_info}


def _ds1000_pass_at_k(
    cache: Dict[str, Any],
    which: str,
    judger: DS1000Judger,
    pass_k: List[int],
) -> Dict[str, float]:
    dataset_name = cache.get("meta", {}).get("dataset", "ds1000")
    n_list: List[int] = []
    c_list: List[int] = []
    for task in cache["tasks"]:
        ref = task["reference"]
        completions = [
            _quality_postprocess(c, dataset_name) for c in task[which]
        ]
        outcomes = [int(judger.analyze(comp, ref)) for comp in completions]
        n_list.append(len(outcomes))
        c_list.append(sum(outcomes))
    return mean_pass_at_ks(n_list, c_list, pass_k)


def _pass1_judger_smoke(cache: Dict[str, Any], dataset=None) -> Dict[str, float]:
    """Optional debug: PassOrNotJudger / DS1000Judger on sample 0 only."""
    dataset_name = cache.get("meta", {}).get("dataset", "")
    if dataset_name == "ds1000":
        lookup = getattr(dataset, "problem_by_reference", {}) if dataset is not None else {}
        judger = DS1000Judger(lookup)
    else:
        judger = PassOrNotJudger()
    wm_scores = []
    unwm_scores = []
    for task in cache["tasks"]:
        ref = task["reference"]
        lang = ref.get("language")
        wm0 = (
            _quality_postprocess(task["watermarked"][0], dataset_name, lang)
            if task["watermarked"]
            else ""
        )
        unwm0 = (
            _quality_postprocess(task["unwatermarked"][0], dataset_name, lang)
            if task["unwatermarked"]
            else ""
        )
        wm_scores.append(judger.analyze(wm0, ref))
        unwm_scores.append(judger.analyze(unwm0, ref))
    return {
        "watermarked_pass1_mean": float(np.mean(wm_scores)) if wm_scores else 0.0,
        "unwatermarked_pass1_mean": float(np.mean(unwm_scores)) if unwm_scores else 0.0,
    }


def _quality_json_name(args: argparse.Namespace) -> str:
    """Align with generation-cache stems: algorithm, dataset slug, model, n_samples."""
    from experiments.generation_cache import sampling_filename_suffix

    slug = dataset_filename_slug(args.dataset, args.language, args.library)
    suffix = prompt_mode_filename_suffix(getattr(args, "prompt_mode", "completion"))
    sample_suffix = sampling_filename_suffix(
        getattr(args, "temperature", None),
        getattr(args, "top_p", None),
    )
    return (
        f"{args.algorithm}_{slug}_{model_slug(args.model)}"
        f"_n{args.n_samples}_pass{sample_suffix}{suffix}.json"
    )


def run_quality(args: argparse.Namespace) -> dict:
    if args.dataset not in QUALITY_DATASETS and not args.pass1_judger:
        raise ValueError(
            f"Official Pass@k supports {sorted(QUALITY_DATASETS)} "
            f"(got {args.dataset}). Use --pass1_judger for a smoke check."
        )
    if args.dataset == "humanevalpack" and args.pass1_judger:
        raise ValueError(
            "PassOrNotJudger is Python exec only. Use official OctoPack Pass@k "
            "for HumanEvalPack C++/Java/JS (omit --pass1_judger)."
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
    gens_path = build_cache_path(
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

    payload: Dict[str, Any] = {
        "rq": "RQ1",
        "metric": "pass@k (Chen et al. unbiased estimator)",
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
        "language": args.language,
        "library": args.library,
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
        payload["notes"] = (
            "Unbiased Pass@k via evaluate.load('code_eval') (Chen et al. Fig. 3). "
            "Set HF_ALLOW_CODE_EVAL=1. Generations shared with RQ2 detectability."
        )
    elif args.dataset in OCTOPACK_DATASETS:
        lang = args.language
        wm_pred, refs = _predictions_and_references(cache, "watermarked")
        unwm_pred, _ = _predictions_and_references(cache, "unwatermarked")
        print(f"Running code_eval_octopack ({lang}) on watermarked samples...")
        wm_eval = _run_octopack(wm_pred, refs, lang, args.pass_k)
        print(f"Running code_eval_octopack ({lang}) on unwatermarked samples...")
        unwm_eval = _run_octopack(unwm_pred, refs, lang, args.pass_k)
        payload["watermarked"] = wm_eval["results"]
        payload["unwatermarked"] = unwm_eval["results"]
        payload["notes"] = (
            "Unbiased Pass@k via evaluate.load('Muennighoff/code_eval_octopack') "
            "for java/js; C++ uses the sandboxed runner in "
            "evaluation/tools/cpp_exec.py (rlimits + process-group kill). "
            "Needs g++ with libssl-dev / javac / node depending on --language. "
            "Detect still uses prompt-stripped completions only."
        )
    elif args.dataset in DS1000_DATASETS:
        judger = DS1000Judger(getattr(dataset, "problem_by_reference", {}))
        print("Running DS-1000 problem.test on watermarked samples...")
        payload["watermarked"] = _ds1000_pass_at_k(
            cache, "watermarked", judger, args.pass_k
        )
        print("Running DS-1000 problem.test on unwatermarked samples...")
        payload["unwatermarked"] = _ds1000_pass_at_k(
            cache, "unwatermarked", judger, args.pass_k
        )
        payload["notes"] = (
            "Unbiased Pass@k (Chen) over HKUNLP problem.test binaries. "
            "Cache stores the completion only; the harness sees prompt + completion."
        )

    if args.pass1_judger:
        payload["pass1_judger"] = _pass1_judger_smoke(cache, dataset=dataset)

    out_dir = ensure_output_dir(f"{args.output_dir}/quality")
    out_path = out_dir / _quality_json_name(args)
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
        help="Also run PassOrNotJudger / DS1000Judger on sample 0 (debug / smoke).",
    )
    return parser


if __name__ == "__main__":
    chdir_project_root()
    run_quality(build_parser().parse_args())
