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
RQ2: detectability — clean detection and robustness-under-edits.

Uses the shared generation cache (``outputs/generations/``): generate-on-miss,
or regenerate with ``--force_regenerate``. No separate ``run_generate`` step required.

Detection matches MarkLLM ``WatermarkedTextDetectionPipeline``:
score **prompt-stripped completions** (do not re-prepend the prompt).

Modes via --attack:
  none            clean WM vs unWM detection scores
  word_deletion   apply WordDeletion on cached completions before detect

Detectors via --detector / --detector_type:
  native   watermark.detect_watermark (default)
  gof      GoF tests on continuous SynthID pivots (He et al., NeurIPS 2025)
"""

from __future__ import annotations

import argparse
import random
from typing import List, Optional

import numpy as np
import torch
from tqdm import tqdm

from detection.gof.adapter import DEFAULT_GOF_TESTS, GOF_STUB_ALGORITHMS, GOF_SUPPORTED_ALGORITHMS
from detection.gof.wrapper import WatermarkWithGoFDetection
from evaluation.tools.success_rate_calculator import DynamicThresholdSuccessRateCalculator
from evaluation.tools.text_editor import TextEditor, WordDeletion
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

ATTACK_CHOICES = ["none", "word_deletion"]
DETECTOR_CHOICES = ["native", "gof"]

# Algorithms whose native detect_watermark returns a p-value, i.e. LOWER scores indicate a
# watermark (`is_watermarked = p_val < p_threshold`). DynamicThresholdSuccessRateCalculator
# assumes higher-is-positive by default, so these must be scored with reverse=True or their
# TPR/F1/ACC come out inverted (an AUROC below 0.5 is the tell).
LOWER_SCORE_IS_WATERMARKED = {"Unbiased", "EXPEdit", "ITSEdit"}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_reverse(algorithm: str, detector: str, override: str = "auto") -> bool:
    """Return the `reverse` flag for the success-rate calculator.

    reverse=True means lower scores are treated as the positive (watermarked) class.
    """
    if override == "true":
        return True
    if override == "false":
        return False
    if detector == "gof":
        return False
    return algorithm in LOWER_SCORE_IS_WATERMARKED


def build_attack_editors(attack: str, deletion_ratio: float) -> List[TextEditor]:
    """Editors applied to *cached* completions (already TruncateTask'd)."""
    editors: List[TextEditor] = []
    if attack == "none":
        return editors
    if attack == "word_deletion":
        editors.append(WordDeletion(ratio=deletion_ratio))
        return editors
    raise ValueError(f"Unknown attack '{attack}'. Choose from {ATTACK_CHOICES}.")


def maybe_wrap_gof(watermark, args: argparse.Namespace):
    if args.detector == "native":
        return watermark
    if args.algorithm in GOF_STUB_ALGORITHMS:
        raise NotImplementedError(
            f"GoF for {args.algorithm} needs token-level pivot export "
            "(see GoF-for-Watermark-Detection Gumbel&Transform / ITSEdit). "
            "Use --detector native for now, or --algorithm SynthID with "
            "g_distribution=uniform."
        )
    if args.algorithm not in GOF_SUPPORTED_ALGORITHMS:
        raise ValueError(
            f"--detector gof is only supported for {sorted(GOF_SUPPORTED_ALGORITHMS)} "
            f"in this pass (got {args.algorithm}). "
            "KGW/SWEET/Unbiased/PF: use --detector native."
        )
    return WatermarkWithGoFDetection(
        watermark,
        test_name=args.gof_test,
        alpha=args.gof_alpha,
        max_tokens=args.gof_max_tokens,
    )


def _select_texts(samples: List[str], detect_sample_index: Optional[int]) -> List[str]:
    if detect_sample_index is None:
        return list(samples)
    if detect_sample_index < 0 or detect_sample_index >= len(samples):
        raise ValueError(
            f"--detect_sample_index {detect_sample_index} out of range "
            f"for n_samples={len(samples)}"
        )
    return [samples[detect_sample_index]]


def _score_texts(
    watermark, texts: List[str], editors: List[TextEditor], prompt: str
) -> List[float]:
    """Score cached completions only (no prompt prepend — matches MarkLLM pipeline)."""
    scores: List[float] = []
    for text in texts:
        edited = text
        for editor in editors:
            edited = editor.edit(edited, prompt)
        result = watermark.detect_watermark(edited, return_dict=True)
        # Cast: some detectors return numpy scalars; calculator requires built-in float.
        scores.append(float(result["score"]))
    return scores


def run_detectability(args: argparse.Namespace) -> dict:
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
    # Generate with the native watermark; wrap for GoF only at detection time.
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
    )
    gens_path = build_cache_path(
        args.output_dir,
        args.algorithm,
        args.dataset,
        args.model,
        args.n_samples,
        args.generations_path,
    )

    detect_watermark = maybe_wrap_gof(watermark, args)
    attack_editors = build_attack_editors(args.attack, args.deletion_ratio)

    wm_scores: List[float] = []
    unwm_scores: List[float] = []
    for task in tqdm(cache["tasks"], desc="Detecting", leave=True):
        prompt = task["prompt"]
        wm_texts = _select_texts(task["watermarked"], args.detect_sample_index)
        unwm_texts = _select_texts(task["unwatermarked"], args.detect_sample_index)
        wm_scores.extend(_score_texts(detect_watermark, wm_texts, attack_editors, prompt))
        unwm_scores.extend(_score_texts(detect_watermark, unwm_texts, attack_editors, prompt))

    reverse = resolve_reverse(args.algorithm, args.detector, args.reverse)
    calculator = DynamicThresholdSuccessRateCalculator(
        labels=["TPR", "F1", "FPR", "ACC"],
        rule=args.rule,
        target_fpr=args.target_fpr,
        reverse=reverse,
    )
    metrics = calculator.calculate(wm_scores, unwm_scores)

    mode = "clean" if args.attack == "none" else "robustness"
    payload = {
        "rq": "RQ2",
        "mode": mode,
        "attack": args.attack,
        "detector": args.detector,
        "gof_test": args.gof_test if args.detector == "gof" else None,
        "gof_alpha": args.gof_alpha if args.detector == "gof" else None,
        "algorithm": args.algorithm,
        "dataset": args.dataset,
        "model": args.model,
        "dtype": resolve_dtype_name(args.dtype, args.device),
        "max_samples": args.max_samples,
        "n_samples": args.n_samples,
        "detect_sample_index": args.detect_sample_index,
        "force_regenerate": args.force_regenerate,
        "generations_path": str(gens_path),
        "lower_score_is_watermarked": reverse,
        "metrics": metrics,
        "notes": (
            "Scores from shared generation cache (TruncateTask completions; "
            "detect on completion only, matching MarkLLM detection pipeline). "
            "Generate-on-miss; --force_regenerate overwrites outputs/generations/."
        ),
        "wm_scores": wm_scores,
        "unwm_scores": unwm_scores,
    }

    out_dir = ensure_output_dir(f"{args.output_dir}/detectability/{mode}")
    det_tag = args.detector if args.detector == "native" else f"gof-{args.gof_test}"
    if args.rule == "target_fpr":
        rule_tag = f"target_fpr{args.target_fpr:g}"
    else:
        rule_tag = args.rule
    out_path = (
        out_dir
        / f"{args.algorithm}_{args.dataset}_{args.attack}_{det_tag}_{rule_tag}.json"
    )
    write_json(out_path, payload)
    print(f"Wrote {out_path}")
    print(f"Generations: {gens_path}")
    print(metrics)
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "RQ2: clean detectability and robustness-under-edits "
            "(shared generation cache; generate-on-miss)."
        )
    )
    add_shared_args(parser)
    parser.add_argument(
        "--attack",
        type=str,
        default="none",
        choices=ATTACK_CHOICES,
        help="Edit attack applied before detection (none = clean).",
    )
    parser.add_argument(
        "--deletion_ratio",
        type=float,
        default=0.1,
        help="WordDeletion ratio when --attack word_deletion.",
    )
    parser.add_argument(
        "--detector_type",
        "--detector",
        dest="detector",
        type=str,
        default="native",
        choices=DETECTOR_CHOICES,
        help="native watermark detector or GoF (SynthID continuous).",
    )
    parser.add_argument(
        "--gof_test",
        type=str,
        default="kuiper",
        help=f"GoF test name when --detector gof. Suggested: {list(DEFAULT_GOF_TESTS)}.",
    )
    parser.add_argument(
        "--gof_alpha",
        type=float,
        default=0.01,
        help="Type-I level for GoF critical values (default 0.01).",
    )
    parser.add_argument(
        "--gof_max_tokens",
        type=int,
        default=None,
        help="Optional truncate pivots to this many tokens before GoF.",
    )
    parser.add_argument(
        "--detect_sample_index",
        type=int,
        default=None,
        help=(
            "If set, only score this sample index per task (use 0 to match "
            "one-gen-per-prompt MarkLLM pipeline). Default: score all n_samples."
        ),
    )
    parser.add_argument("--rule", type=str, default="best", choices=["best", "target_fpr"])
    parser.add_argument("--target_fpr", type=float, default=0.01)
    parser.add_argument(
        "--reverse",
        type=str,
        default="auto",
        choices=["auto", "true", "false"],
        help=(
            "Score orientation for the success-rate calculator. 'auto' infers it from the "
            "algorithm: p-value detectors (Unbiased/EXPEdit/ITSEdit) are lower-is-positive."
        ),
    )
    return parser


if __name__ == "__main__":
    chdir_project_root()
    run_detectability(build_parser().parse_args())
