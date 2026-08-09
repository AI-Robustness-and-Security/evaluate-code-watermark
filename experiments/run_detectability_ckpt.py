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

"""RQ2 clean detectability with per-sample crash recovery.

Same output schema as run_detectability.py, but every finished sample is appended to a
JSONL checkpoint and fsync'd before the next one starts. A hard crash (BSOD, power loss)
therefore costs at most the single in-flight sample: re-running the identical command
skips everything already recorded and continues.

The checkpoint stores the generated text alongside the score, so a resume never has to
re-generate work it already paid for.

    python -m experiments.run_detectability_ckpt --algorithm ITSEdit --max_samples 20 \
        --model Qwen/Qwen2.5-Coder-1.5B-Instruct
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
from sklearn.metrics import roc_auc_score

from evaluation.tools.success_rate_calculator import DynamicThresholdSuccessRateCalculator
from experiments.common import (
    add_shared_args,
    ensure_output_dir,
    load_code_model,
    load_dataset,
    load_watermark,
    write_json,
)
from experiments.run_detectability import resolve_reverse

WATERMARKED = "watermarked"
UNWATERMARKED = "unwatermarked"


def _read_checkpoint(path: Path) -> dict[tuple[str, int], dict]:
    """Load completed records, tolerating a truncated final line from a hard crash."""
    done: dict[tuple[str, int], dict] = {}
    if not path.exists():
        return done
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                # Only the last line can be half-written; anything earlier is real corruption.
                print(f"  [ckpt] discarding unparseable line {line_no} (crash mid-write)")
                continue
            done[(rec["kind"], rec["index"])] = rec
    return done


def _append_checkpoint(path: Path, record: dict) -> None:
    """Append one record durably: write + flush + fsync so a BSOD cannot lose it."""
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def run(args: argparse.Namespace) -> dict:
    if args.attack != "none":
        raise SystemExit("This checkpointed runner covers the clean (attack=none) setting only.")

    dataset = load_dataset(
        args.dataset,
        data_source=args.data_source,
        max_samples=args.max_samples,
        language=args.language,
        library=args.library,
        from_huggingface=args.from_huggingface,
    )
    prompts = list(dataset.prompts)[: args.max_samples]

    ckpt_path = ensure_output_dir(f"{args.output_dir}/detect_ckpt") / (
        f"{args.algorithm}_n{args.max_samples}.jsonl"
    )
    done = _read_checkpoint(ckpt_path)
    todo = [
        (kind, i)
        for i in range(len(prompts))
        for kind in (WATERMARKED, UNWATERMARKED)
        if (kind, i) not in done
    ]
    print(f"checkpoint: {ckpt_path}")
    print(f"  {len(done)} record(s) already complete, {len(todo)} remaining "
          f"(of {2 * len(prompts)} total)")

    payload_out = ensure_output_dir(f"{args.output_dir}/detectability/clean")
    out_path = payload_out / f"{args.algorithm}_{args.dataset}_n{args.max_samples}.json"

    if todo:
        transformers_config = load_code_model(
            args.model,
            device=args.device,
            max_new_tokens=args.max_new_tokens,
            dtype=args.dtype,
        )
        watermark = load_watermark(args.algorithm, transformers_config, args.config_path)

        t0 = time.time()
        for n, (kind, i) in enumerate(todo, 1):
            # generate_watermarked_text draws its key seeds from the *global* RNG, so an
            # uninterrupted run and a resumed run would otherwise diverge (a resume has
            # made fewer prior draws). Pin the stream per sample index so the result set
            # is identical either way, and reproducible across reruns.
            torch.manual_seed(args.seed_base + i)
            if kind == WATERMARKED:
                text = watermark.generate_watermarked_text(prompts[i])
            else:
                text = watermark.generate_unwatermarked_text(prompts[i])
            score = watermark.detect_watermark(text, return_dict=True)["score"]
            record = {
                "kind": kind,
                "index": i,
                "score": score,
                "text": text,
                "seconds": round(time.time() - t0, 1),
            }
            _append_checkpoint(ckpt_path, record)
            done[(kind, i)] = record
            print(f"  [{n}/{len(todo)}] {kind:<14} idx={i:<3} score={score:.6f} "
                  f"({record['seconds']:.1f}s elapsed)", flush=True)
    else:
        print("  nothing to do — all samples already checkpointed")

    # ---- aggregate ---------------------------------------------------------------
    wm_scores = [done[(WATERMARKED, i)]["score"] for i in range(len(prompts))]
    unwm_scores = [done[(UNWATERMARKED, i)]["score"] for i in range(len(prompts))]

    reverse = resolve_reverse(args.algorithm, args.detector, args.reverse)
    calculator = DynamicThresholdSuccessRateCalculator(
        labels=["TPR", "F1", "FPR", "ACC"],
        rule=args.rule,
        target_fpr=args.target_fpr,
        reverse=reverse,
    )
    metrics = calculator.calculate(wm_scores, unwm_scores)

    # Orient scores so "higher = more watermarked" before scoring the ranking.
    sign = -1.0 if reverse else 1.0
    auroc = roc_auc_score(
        [1] * len(wm_scores) + [0] * len(unwm_scores),
        [sign * s for s in wm_scores] + [sign * s for s in unwm_scores],
    )

    payload = {
        "rq": "RQ2",
        "mode": "clean",
        "attack": "none",
        "detector": args.detector,
        "algorithm": args.algorithm,
        "dataset": args.dataset,
        "model": args.model,
        "max_samples": args.max_samples,
        "lower_score_is_watermarked": reverse,
        "metrics": metrics,
        "auroc": round(float(auroc), 4),
        "wm_scores": wm_scores,
        "unwm_scores": unwm_scores,
    }
    write_json(out_path, payload)
    print(f"\nWrote {out_path}")
    print(metrics, f"auroc={payload['auroc']}")
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="RQ2 clean detectability with per-sample crash recovery."
    )
    add_shared_args(parser)
    parser.add_argument("--attack", type=str, default="none")
    parser.add_argument("--detector", type=str, default="native")
    parser.add_argument("--reverse", type=str, default="auto")
    parser.add_argument("--rule", type=str, default="best")
    parser.add_argument("--target_fpr", type=float, default=0.01)
    parser.add_argument(
        "--seed_base",
        type=int,
        default=1234,
        help="Per-sample RNG seed base; sample i is generated under seed_base + i.",
    )
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
