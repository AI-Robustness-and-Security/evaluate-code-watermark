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

Reuses the shared generation cache with RQ1 (generate-on-miss if needed).

Modes via --attack:
  none            clean WM vs unWM detection scores → TPR/F1 stubs
  word_deletion   apply WordDeletion before detect

Detectors via --detector:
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
from evaluation.tools.success_rate_calculator import compute_rq2_metrics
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


def _detection_stat(result: dict) -> float:
    """Higher-is-watermarked statistic from detect_watermark return dict."""
    return float(result["score"])


def _native_fixed_threshold(watermark) -> tuple[float | None, str]:
    """Read algorithm config threshold used for ``is_watermarked`` (if any)."""
    cfg = getattr(watermark, "config", None)
    if cfg is None:
        return None, "none"
    if hasattr(cfg, "z_threshold"):
        return float(cfg.z_threshold), "z_threshold"
    if hasattr(cfg, "p_threshold"):
        # Unbiased / edit methods: decision is p < p_threshold; score is -log(p)
        # for Unbiased. Report p_threshold for interpretability.
        return float(cfg.p_threshold), "p_threshold"
    if hasattr(cfg, "threshold"):
        return float(cfg.threshold), "threshold"
    return None, "none"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_attack_editors(attack: str, deletion_ratio: float) -> List[TextEditor]:
    """Post-cache editors only (prompt already stripped in the generation cache)."""
    editors: List[TextEditor] = []
    if attack == "none":
        return editors
    if attack == "word_deletion":
        editors.append(WordDeletion(ratio=deletion_ratio))
        return editors
    raise ValueError(f"Unknown attack '{attack}'. Choose from {ATTACK_CHOICES}.")


def maybe_wrap_gof(watermark, args: argparse.Namespace):
    """Wrap watermark for GoF scoring.

    Detector choice only changes the scoring API. Generation and the model
    stay on the device/dtype from load_code_model (GPU + bfloat16 by default);
    --detector native does not force CPU or float32.
    """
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
) -> tuple[List[float], List[bool]]:
    """Score cached completions; prepend prompt so n-gram detectors see full text.

    The generation cache stores post-edited completions only (prompt stripped).
    MarkLLM SynthID typically scores the full decoded string (prompt + continuation).
    Re-attaching the prompt restores n-gram context and avoids seq_len < ngram_len
    crashes on tiny completions such as ``pass``.

    Returns higher-is-WM scores and native ``is_watermarked`` decisions.
    """
    scores: List[float] = []
    decisions: List[bool] = []
    for text in texts:
        edited = text
        for editor in editors:
            edited = editor.edit(edited, prompt)
        if prompt and not edited.startswith(prompt):
            detect_text = prompt + edited
        else:
            detect_text = edited
        result = watermark.detect_watermark(detect_text, return_dict=True)
        scores.append(_detection_stat(result))
        decisions.append(bool(result["is_watermarked"]))
    return scores, decisions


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

    # Wrap for GoF after generation so cache uses native generate APIs
    detect_watermark = maybe_wrap_gof(watermark, args)
    attack_editors = build_attack_editors(args.attack, args.deletion_ratio)

    wm_scores: List[float] = []
    unwm_scores: List[float] = []
    wm_decisions: List[bool] = []
    unwm_decisions: List[bool] = []
    for task in tqdm(cache["tasks"], desc="Detecting", leave=True):
        prompt = task["prompt"]
        wm_texts = _select_texts(task["watermarked"], args.detect_sample_index)
        unwm_texts = _select_texts(task["unwatermarked"], args.detect_sample_index)
        s_wm, d_wm = _score_texts(detect_watermark, wm_texts, attack_editors, prompt)
        s_un, d_un = _score_texts(detect_watermark, unwm_texts, attack_editors, prompt)
        wm_scores.extend(s_wm)
        unwm_scores.extend(s_un)
        wm_decisions.extend(d_wm)
        unwm_decisions.extend(d_un)

    # Fixed-threshold metadata from the underlying (unwrapped) watermark config
    fixed_thr, thr_source = _native_fixed_threshold(watermark)
    metrics = compute_rq2_metrics(
        wm_scores,
        unwm_scores,
        wm_decisions,
        unwm_decisions,
        target_fpr=args.target_fpr,
        fixed_threshold=fixed_thr,
        fixed_threshold_source=thr_source,
    )
    # Optional headline: which dynamic rule the user asked to emphasize
    metrics["primary_rule"] = args.rule
    if args.rule == "best":
        metrics["primary"] = metrics["at_best_f1"]
    else:
        metrics["primary"] = metrics["at_target_fpr"]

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
        "max_samples": args.max_samples,
        "n_samples": args.n_samples,
        "detect_sample_index": args.detect_sample_index,
        "rule": args.rule,
        "target_fpr": args.target_fpr,
        "generations_path": str(gens_path),
        "metrics": metrics,
        "notes": (
            "Scores from shared generation cache (no re-generation). "
            "score_polarity=higher_is_watermarked "
            "(Unbiased/EXPEdit/ITSEdit use -log(p_value)). "
            "Primary dynamic cut: TPR at FPR<=target_fpr (default). "
            "at_best_f1 is an in-sample oracle reference only. "
            "at_fixed_threshold uses each algorithm's config decision rule. "
            "Use --detect_sample_index N for one sample per task. "
            "GoF: continuous SynthID only in this pass."
        ),
        "wm_scores": wm_scores,
        "unwm_scores": unwm_scores,
        "wm_decisions": wm_decisions,
        "unwm_decisions": unwm_decisions,
    }

    out_dir = ensure_output_dir(f"{args.output_dir}/detectability/{mode}")
    det_tag = args.detector if args.detector == "native" else f"gof-{args.gof_test}"
    out_path = out_dir / f"{args.algorithm}_{args.dataset}_{args.attack}_{det_tag}.json"
    write_json(out_path, payload)
    print(f"Wrote {out_path}")
    print(metrics)
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="RQ2: clean detectability and robustness-under-edits (shared cache)."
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
        "--detector",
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
        help="If set, only score this sample index per task; else score all n_samples.",
    )
    parser.add_argument(
        "--rule",
        type=str,
        default="target_fpr",
        choices=["best", "target_fpr"],
        help=(
            "Which dynamic cut to label as metrics.primary: "
            "target_fpr (default, TPR at FPR<=--target_fpr) or best (in-sample F1 oracle)."
        ),
    )
    parser.add_argument(
        "--target_fpr",
        type=float,
        default=0.01,
        help="Target false-positive rate for at_target_fpr metrics (default 0.01).",
    )
    return parser


if __name__ == "__main__":
    chdir_project_root()
    run_detectability(build_parser().parse_args())
