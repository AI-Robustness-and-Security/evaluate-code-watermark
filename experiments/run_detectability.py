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
  (future)        additional code-oriented editors

Note: EXPEdit / ITSEdit detectors can be slow; GoF detectors are out of scope for this stub.
"""

from __future__ import annotations

import argparse
from typing import List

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


def build_attack_editors(attack: str, deletion_ratio: float) -> List[TextEditor]:
    editors: List[TextEditor] = [TruncateTaskTextEditor()]
    if attack == "none":
        return editors
    if attack == "word_deletion":
        editors.append(WordDeletion(ratio=deletion_ratio))
        return editors
    raise ValueError(f"Unknown attack '{attack}'. Choose from {ATTACK_CHOICES}.")


def run_detectability(args: argparse.Namespace) -> dict:
    dataset = load_dataset(
        args.dataset,
        data_source=args.data_source,
        max_samples=args.max_samples,
        language=args.language,
        library=args.library,
    )
    transformers_config = load_code_model(
        args.model, device=args.device, max_new_tokens=args.max_new_tokens
    )
    watermark = load_watermark(args.algorithm, transformers_config, args.config_path)

    attack_editors = build_attack_editors(args.attack, args.deletion_ratio)

    wm_pipeline = WatermarkedTextDetectionPipeline(
        dataset=dataset,
        text_editor_list=attack_editors,
        show_progress=True,
        return_type=DetectionPipelineReturnType.SCORES,
    )
    # Code benchmarks have no natural texts; compare against generated unwatermarked.
    unwm_pipeline = UnWatermarkedTextDetectionPipeline(
        dataset=dataset,
        text_editor_list=attack_editors,
        text_source_mode="generated",
        show_progress=True,
        return_type=DetectionPipelineReturnType.SCORES,
    )

    wm_scores = wm_pipeline.evaluate(watermark)
    unwm_scores = unwm_pipeline.evaluate(watermark)

    calculator = DynamicThresholdSuccessRateCalculator(
        labels=["TPR", "F1", "FPR", "ACC"],
        rule=args.rule,
        target_fpr=args.target_fpr,
    )
    metrics = calculator.calculate(wm_scores, unwm_scores)

    mode = "clean" if args.attack == "none" else "robustness"
    payload = {
        "rq": "RQ2",
        "mode": mode,
        "attack": args.attack,
        "algorithm": args.algorithm,
        "dataset": args.dataset,
        "model": args.model,
        "max_samples": args.max_samples,
        "metrics": metrics,
        "notes": (
            "EXPEdit/ITSEdit detectors may be slow; future work may add GoF detectors. "
            "AUROC can be computed from raw scores in a follow-up sweep."
        ),
        "wm_scores": wm_scores,
        "unwm_scores": unwm_scores,
    }

    out_dir = ensure_output_dir(f"{args.output_dir}/detectability/{mode}")
    out_path = out_dir / f"{args.algorithm}_{args.dataset}_{args.attack}.json"
    write_json(out_path, payload)
    print(f"Wrote {out_path}")
    print(metrics)
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="RQ2: clean detectability and robustness-under-edits stub."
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
    parser.add_argument("--rule", type=str, default="best", choices=["best", "target_fpr"])
    parser.add_argument("--target_fpr", type=float, default=0.01)
    return parser


if __name__ == "__main__":
    chdir_project_root()
    run_detectability(build_parser().parse_args())
