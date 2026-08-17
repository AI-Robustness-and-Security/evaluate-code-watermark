#!/usr/bin/env python3
# Copyright 2024–2025 evaluate-code-watermark.
#
# Offline truncation of an existing generations cache (code-watermark stop
# postprocess). Use when a long run predates StoppingCriteria / postprocess
# so you can avoid regenerating.
#
# Example:
#   python -m scripts.postprocess_generations_cache \
#     --input outputs/generations/SynthID_humaneval_starcoder2-7b_n20.json \
#     --inplace
#
#   # or write a new file (keeps the original):
#   python -m scripts.postprocess_generations_cache \
#     --input outputs/generations/SynthID_humaneval_starcoder2-7b_n20.json \
#     --output outputs/generations/SynthID_humaneval_starcoder2-7b_n20_trunc.json

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from evaluation.tools.code_completion import postprocess_completion, stop_words_for
from experiments.common import chdir_project_root, write_json
from experiments.generation_cache import CACHE_COMPLETION_EDITORS


def _postprocess_cache(payload: dict, dataset_override: str | None = None) -> dict:
    meta = payload.get("meta") or {}
    dataset = dataset_override or meta.get("dataset")
    if not dataset:
        raise ValueError(
            "Dataset name missing in cache meta; pass --dataset explicitly."
        )

    n_changed = 0
    n_total = 0
    n_empty = 0
    for task in payload.get("tasks", []):
        lang = (task.get("reference") or {}).get("language")
        for which in ("watermarked", "unwatermarked"):
            texts = task.get(which) or []
            new_list = []
            for text in texts:
                n_total += 1
                if not text:
                    new_list.append(text)
                    continue
                out = postprocess_completion(text, dataset, language=lang)
                if out != text:
                    n_changed += 1
                if not (out or "").strip():
                    n_empty += 1
                new_list.append(out)
            task[which] = new_list

    meta = dict(meta)
    editors = list(meta.get("completion_editors") or [])
    tag = "code_completion.postprocess_completion"
    if tag not in editors:
        editors.append(tag)
    # Keep TruncateTask in the recorded pipeline if it was already there.
    for required in CACHE_COMPLETION_EDITORS:
        if required not in editors:
            editors.append(required)
    meta["completion_editors"] = editors
    meta["stop_words"] = stop_words_for(dataset, language=meta.get("language"))
    meta["postprocessed_at"] = datetime.now(timezone.utc).isoformat()
    meta["postprocess_stats"] = {
        "n_total": n_total,
        "n_changed": n_changed,
        "n_empty_after": n_empty,
        "dataset": dataset,
    }
    payload["meta"] = meta
    return payload


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Apply dataset stop-word truncation to an existing generations JSON "
            "(no model reload / no regenerate)."
        )
    )
    p.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to generations cache JSON.",
    )
    p.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output path (default: overwrite --input when --inplace).",
    )
    p.add_argument(
        "--inplace",
        action="store_true",
        help="Overwrite --input (ignored if --output is set).",
    )
    p.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Override dataset name from meta (humaneval / mbpp).",
    )
    p.add_argument(
        "--dry_run",
        action="store_true",
        help="Report stats only; do not write.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    chdir_project_root()
    args = build_parser().parse_args(argv)
    in_path = Path(args.input)
    if not in_path.is_file():
        print(f"Input not found: {in_path}", file=sys.stderr)
        return 1

    if args.output:
        out_path = Path(args.output)
    elif args.inplace or args.dry_run:
        out_path = in_path
    else:
        print("Pass --inplace or --output PATH (or --dry_run).", file=sys.stderr)
        return 1

    with open(in_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    payload = _postprocess_cache(payload, dataset_override=args.dataset)
    stats = payload["meta"]["postprocess_stats"]
    print(
        f"dataset={stats['dataset']} total={stats['n_total']} "
        f"changed={stats['n_changed']} empty_after={stats['n_empty_after']}"
    )

    if args.dry_run:
        print("dry_run: not writing")
        return 0

    write_json(out_path, payload)
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
