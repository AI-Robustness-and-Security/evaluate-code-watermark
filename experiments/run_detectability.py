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

Modes via --attack:
  none            clean WM vs unWM detection scores → TPR/F1 stubs
  word_deletion   apply WordDeletion before detect

Detectors via --detector:
  native   watermark.detect_watermark (default)
  gof      GoF tests on continuous SynthID pivots (He et al., NeurIPS 2025)

EXPEdit / ITSEdit: native detectors can be slow; GoF pivot export is stubbed
until token-level Y / ITS stats are wired (see detection/gof/adapter.py).
"""

from __future__ import annotations

import argparse
from typing import List

from detection.gof.adapter import DEFAULT_GOF_TESTS, GOF_STUB_ALGORITHMS, GOF_SUPPORTED_ALGORITHMS
from detection.gof.wrapper import WatermarkWithGoFDetection
from evaluation.pipelines.detection import (
    DetectionPipelineReturnType,
    UnWatermarkedTextDetectionPipeline,
    WatermarkedTextDetectionPipeline,
)
from evaluation.tools.success_rate_calculator import DynamicThresholdSuccessRateCalculator
from evaluation.tools.text_editor import TextEditor, TruncateTaskTextEditor, WordDeletion
from experiments.common import (
    add_shared_args,
    chdir_project_root,
    ensure_output_dir,
    load_code_model,
    load_dataset,
    load_watermark,
    write_json,
)

ATTACK_CHOICES = ["none", "word_deletion"]
DETECTOR_CHOICES = ["native", "gof"]

# Algorithms whose native detect_watermark returns a p-value, i.e. LOWER scores indicate a
# watermark (`is_watermarked = p_val < p_threshold`). DynamicThresholdSuccessRateCalculator
# assumes higher-is-positive by default, so these must be scored with reverse=True or their
# TPR/F1/ACC come out inverted (an AUROC below 0.5 is the tell).
#   KGW / SWEET  -> z_score > z_threshold      (higher is positive)
#   SynthID      -> mean g-value > threshold   (higher is positive)
#   PF           -> score > gamma threshold    (higher is positive)
#   Unbiased / EXPEdit / ITSEdit -> p_val < p_threshold (LOWER is positive)
LOWER_SCORE_IS_WATERMARKED = {"Unbiased", "EXPEdit", "ITSEdit"}


def resolve_reverse(algorithm: str, detector: str, override: str = "auto") -> bool:
    """Return the `reverse` flag for the success-rate calculator.

    reverse=True means lower scores are treated as the positive (watermarked) class.
    """
    if override == "true":
        return True
    if override == "false":
        return False
    # GoF reports a test statistic, where larger values mean stronger evidence.
    if detector == "gof":
        return False
    return algorithm in LOWER_SCORE_IS_WATERMARKED


def build_attack_editors(attack: str, deletion_ratio: float) -> List[TextEditor]:
    editors: List[TextEditor] = [TruncateTaskTextEditor()]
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


def run_detectability(args: argparse.Namespace) -> dict:
    dataset = load_dataset(
        args.dataset,
        data_source=args.data_source,
        max_samples=args.max_samples,
        language=args.language,
        library=args.library,
        from_huggingface=args.from_huggingface,
    )
    transformers_config = load_code_model(
        args.model, device=args.device, max_new_tokens=args.max_new_tokens
    )
    watermark = load_watermark(args.algorithm, transformers_config, args.config_path)
    watermark = maybe_wrap_gof(watermark, args)

    attack_editors = build_attack_editors(args.attack, args.deletion_ratio)

    wm_pipeline = WatermarkedTextDetectionPipeline(
        dataset=dataset,
        text_editor_list=attack_editors,
        show_progress=True,
        return_type=DetectionPipelineReturnType.SCORES,
    )
    unwm_pipeline = UnWatermarkedTextDetectionPipeline(
        dataset=dataset,
        text_editor_list=attack_editors,
        text_source_mode="generated",
        show_progress=True,
        return_type=DetectionPipelineReturnType.SCORES,
    )

    wm_scores = wm_pipeline.evaluate(watermark)
    unwm_scores = unwm_pipeline.evaluate(watermark)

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
        "max_samples": args.max_samples,
        "lower_score_is_watermarked": reverse,
        "metrics": metrics,
        "notes": (
            "Native: method-specific detect_watermark. "
            "GoF: continuous SynthID pivots + Irwin–Hall PIT + StatisticalTests. "
            "EXPEdit/ITSEdit GoF pivot hooks are follow-ups. "
            "AUROC can be computed from raw scores in a follow-up sweep."
        ),
        "wm_scores": wm_scores,
        "unwm_scores": unwm_scores,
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
        description="RQ2: clean detectability and robustness-under-edits."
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
