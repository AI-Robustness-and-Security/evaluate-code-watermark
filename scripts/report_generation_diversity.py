#!/usr/bin/env python3
"""Report distinct completions per task in generation caches.

Pass@10 is meaningless when every sample from a prompt is byte-identical, which
is what deterministic keyed decoders (PF, Unbiased) produced while all samples
in a run shared one key. Run this after regenerating to confirm each cache has
real sample diversity.

Usage (from evaluate-code-watermark/):
    python scripts/report_generation_diversity.py outputs/generations/*.json
    python scripts/report_generation_diversity.py            # whole directory
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Dict, List


def summarize(path: Path) -> Dict[str, object]:
    data = json.loads(path.read_text(encoding="utf-8"))
    meta = data.get("meta") or {}
    tasks = data.get("tasks") or []

    watermarked: List[int] = []
    unwatermarked: List[int] = []
    offsets_recorded = 0
    for task in tasks:
        watermarked.append(len(set(task.get("watermarked") or [])))
        unwatermarked.append(len(set(task.get("unwatermarked") or [])))
        if task.get("watermarked_key_offsets"):
            offsets_recorded += 1

    mean = lambda xs: statistics.fmean(xs) if xs else 0.0
    return {
        "name": path.name,
        "algorithm": meta.get("algorithm", "?"),
        "cache_version": meta.get("cache_version", 1),
        "n_samples": meta.get("n_samples", 0),
        "temperature": meta.get("temperature"),
        "top_p": meta.get("top_p"),
        "tasks": len(tasks),
        "wm_mean": mean(watermarked),
        "unwm_mean": mean(unwatermarked),
        "wm_min": min(watermarked, default=0),
        "offsets": offsets_recorded,
    }


def main(argv: List[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", help="Cache JSONs (default: outputs/generations)")
    args = parser.parse_args(argv)

    paths = [Path(p) for p in args.paths] or sorted(
        Path("outputs/generations").glob("*.json")
    )
    if not paths:
        print("No generation caches found.", file=sys.stderr)
        return 1

    header = f"{'cache':<58} {'ver':>3} {'wm':>6} {'unwm':>6} {'min':>4} {'keys':>5}"
    print(header)
    print("-" * len(header))
    collapsed = []
    for path in paths:
        try:
            row = summarize(path)
        except (json.JSONDecodeError, OSError) as exc:
            print(f"{path.name:<58} skipped ({exc})")
            continue
        print(
            f"{row['name']:<58} {row['cache_version']:>3} "
            f"{row['wm_mean']:>6.2f} {row['unwm_mean']:>6.2f} "
            f"{row['wm_min']:>4} {row['offsets']:>5}"
        )
        if row["wm_mean"] <= 1.0 and row["tasks"]:
            collapsed.append(row["name"])

    print()
    print("wm/unwm = mean distinct completions per task; keys = tasks with recorded offsets")
    if collapsed:
        print(f"\nCOLLAPSED (every sample identical): {len(collapsed)}")
        for name in collapsed:
            print(f"  {name}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
