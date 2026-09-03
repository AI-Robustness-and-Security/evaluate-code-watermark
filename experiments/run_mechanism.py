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
RQ3: mechanism — code-specific properties (length, token entropy) vs detection.

Boilerplate collects per-sample generation length and a simple token-level entropy
proxy, plus detection scores. Failure-mode tags (syntax vs logic) are qualitative stubs.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import Counter

from evaluation.tools.code_completion import format_generation_prompt
from experiments.common import (
    add_shared_args,
    chdir_project_root,
    ensure_output_dir,
    load_code_model,
    load_dataset,
    load_watermark,
    write_json,
)
from experiments.generation_cache import strip_prompt


def _char_entropy(text: str) -> float:
    """Shannon entropy over characters (cheap proxy when logits are unavailable)."""
    if not text:
        return 0.0
    counts = Counter(text)
    n = len(text)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def _token_entropy(tokenizer, text: str) -> tuple[float, int]:
    """Shannon entropy over token ids in the generated text."""
    ids = tokenizer.encode(text, add_special_tokens=False)
    if not ids:
        return 0.0, 0
    counts = Counter(ids)
    n = len(ids)
    return -sum((c / n) * math.log2(c / n) for c in counts.values()), n


def run_mechanism(args: argparse.Namespace) -> dict:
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
    tokenizer = transformers_config.tokenizer

    rows = []
    for i in range(dataset.prompt_nums):
        prompt = dataset.get_prompt(i)
        gen_prompt = format_generation_prompt(tokenizer, prompt, args.prompt_mode)
        wm_text = watermark.generate_watermarked_text(gen_prompt)
        wm_text = strip_prompt(wm_text, gen_prompt, tokenizer=tokenizer)
        detect = watermark.detect_watermark(wm_text)

        tok_entropy, n_tokens = _token_entropy(tokenizer, wm_text)
        row = {
            "index": i,
            "task_id": (dataset.get_reference(i) or {}).get("task_id"),
            "gen_char_len": len(wm_text),
            "gen_token_len": n_tokens,
            "token_entropy": tok_entropy,
            "char_entropy": _char_entropy(wm_text),
            "detect_score": detect.get("score") if isinstance(detect, dict) else detect,
            "is_watermarked": detect.get("is_watermarked") if isinstance(detect, dict) else None,
            # Qualitative stub — fill in during manual failure analysis.
            "failure_mode_tag": None,
        }
        rows.append(row)

    payload = {
        "rq": "RQ3",
        "algorithm": args.algorithm,
        "dataset": args.dataset,
        "model": args.model,
        "max_samples": args.max_samples,
        "prompt_mode": args.prompt_mode,
        "samples": rows,
        "notes": (
            "token_entropy is empirical entropy over generated token ids (not logit entropy). "
            "Correlate with detect_score / Pass@k in follow-up analysis. "
            "failure_mode_tag is a qualitative stub (syntax vs logic)."
        ),
    }

    out_dir = ensure_output_dir(f"{args.output_dir}/mechanism")
    json_path = out_dir / f"{args.algorithm}_{args.dataset}_mechanism.json"
    csv_path = out_dir / f"{args.algorithm}_{args.dataset}_mechanism.csv"
    write_json(json_path, payload)

    if rows:
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    print(f"Wrote {json_path}")
    print(f"Wrote {csv_path}")
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="RQ3: mechanism properties (length, entropy) stub."
    )
    add_shared_args(parser)
    return parser


if __name__ == "__main__":
    chdir_project_root()
    run_mechanism(build_parser().parse_args())
