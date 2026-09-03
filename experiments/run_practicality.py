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
RQ4: practicality — wall-clock generation/detection timing + deployment checklist.

All kept methods in this fork: needs_aux_model=false (no AST / aux models / rejection sampling).
"""

from __future__ import annotations

import argparse
import statistics
import time

from evaluation.tools.code_completion import format_generation_prompt
from experiments.common import (
    ALGORITHM_NAMES,
    add_shared_args,
    chdir_project_root,
    ensure_output_dir,
    load_code_model,
    load_dataset,
    load_watermark,
    write_json,
)

DEPLOYMENT_CHECKLIST = {
    "needs_aux_model": False,
    "needs_ast_analysis": False,
    "uses_rejection_sampling": False,
    "notes": (
        "Kept method set (KGW, SWEET, SynthID, Unbiased, EXPEdit, ITSEdit, PF) "
        "does not require AST tooling, auxiliary models, or rejection sampling "
        "for the default MarkLLM configs used here."
    ),
}


def _mean(xs):
    return statistics.mean(xs) if xs else None


def time_algorithm(args: argparse.Namespace, algorithm: str) -> dict:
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
    watermark = load_watermark(algorithm, transformers_config, args.config_path)
    tokenizer = transformers_config.tokenizer

    gen_times = []
    detect_times = []
    for i in range(dataset.prompt_nums):
        prompt = dataset.get_prompt(i)
        gen_prompt = format_generation_prompt(tokenizer, prompt, args.prompt_mode)

        t0 = time.perf_counter()
        text = watermark.generate_watermarked_text(gen_prompt)
        gen_times.append(time.perf_counter() - t0)

        t1 = time.perf_counter()
        watermark.detect_watermark(text)
        detect_times.append(time.perf_counter() - t1)

    return {
        "algorithm": algorithm,
        "mean_gen_time_s": _mean(gen_times),
        "mean_detect_time_s": _mean(detect_times),
        "n_samples": len(gen_times),
        "needs_aux_model": False,
        **{k: v for k, v in DEPLOYMENT_CHECKLIST.items() if k != "needs_aux_model"},
    }


def run_practicality(args: argparse.Namespace) -> dict:
    algorithms = ALGORITHM_NAMES if args.all_algorithms else [args.algorithm]
    rows = []
    for alg in algorithms:
        print(f"Timing {alg} ...")
        try:
            rows.append(time_algorithm(args, alg))
        except Exception as exc:  # stub: keep going across algorithms
            rows.append(
                {
                    "algorithm": alg,
                    "error": str(exc),
                    "needs_aux_model": False,
                    **{k: v for k, v in DEPLOYMENT_CHECKLIST.items() if k != "needs_aux_model"},
                }
            )

    payload = {
        "rq": "RQ4",
        "dataset": args.dataset,
        "model": args.model,
        "max_samples": args.max_samples,
        "table": rows,
        "deployment_checklist": DEPLOYMENT_CHECKLIST,
    }

    out_dir = ensure_output_dir(f"{args.output_dir}/practicality")
    out_path = out_dir / f"timing_{args.dataset}.json"
    write_json(out_path, payload)

    # Human-readable table
    print(f"{'algorithm':12} {'mean_gen_s':>12} {'mean_detect_s':>14} {'needs_aux':>10}")
    for row in rows:
        if "error" in row:
            print(f"{row['algorithm']:12} ERROR: {row['error']}")
        else:
            print(
                f"{row['algorithm']:12} {row['mean_gen_time_s']:12.4f} "
                f"{row['mean_detect_time_s']:14.4f} {str(row['needs_aux_model']):>10}"
            )
    print(f"Wrote {out_path}")
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="RQ4: practicality timing stub.")
    add_shared_args(parser)
    parser.add_argument(
        "--all_algorithms",
        action="store_true",
        help="Time all ALGORITHM_NAMES instead of only --algorithm.",
    )
    return parser


if __name__ == "__main__":
    chdir_project_root()
    run_practicality(build_parser().parse_args())
