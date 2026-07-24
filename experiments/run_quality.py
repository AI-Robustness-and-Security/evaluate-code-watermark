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

"""RQ1: code quality via Pass@k (watermarked vs unwatermarked)."""

from __future__ import annotations

import argparse

from evaluation.pipelines.quality_analysis import (
    QualityPipelineReturnType,
    ReferencedTextQualityAnalysisPipeline,
)
from evaluation.tools.text_editor import CodeGenerationTextEditor, TruncateTaskTextEditor
from evaluation.tools.text_quality_analyzer import PassOrNotJudger
from experiments.common import (
    add_shared_args,
    chdir_project_root,
    ensure_output_dir,
    load_code_model,
    load_dataset,
    load_watermark,
    write_json,
)


def run_quality(args: argparse.Namespace) -> dict:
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

    editors = [TruncateTaskTextEditor(), CodeGenerationTextEditor()]
    pipeline = ReferencedTextQualityAnalysisPipeline(
        dataset=dataset,
        watermarked_text_editor_list=editors,
        unwatermarked_text_editor_list=editors,
        analyzers=[PassOrNotJudger()],
        unwatermarked_text_source="generated",
        show_progress=True,
        return_type=QualityPipelineReturnType.MEAN_SCORES,
    )

    result = pipeline.evaluate(watermark)
    payload = {
        "rq": "RQ1",
        "metric": "pass@k (PassOrNotJudger mean scores)",
        "algorithm": args.algorithm,
        "dataset": args.dataset,
        "model": args.model,
        "max_samples": args.max_samples,
        "mean_scores": result,
    }

    out_dir = ensure_output_dir(f"{args.output_dir}/quality")
    out_path = out_dir / f"{args.algorithm}_{args.dataset}_pass.json"
    write_json(out_path, payload)
    print(f"Wrote {out_path}")
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="RQ1: Pass@k quality evaluation stub.")
    add_shared_args(parser)
    return parser


if __name__ == "__main__":
    chdir_project_root()
    run_quality(build_parser().parse_args())
