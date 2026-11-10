# Copyright 2024–2025 evaluate-code-watermark.
#
# RQ2 add-on: goodness-of-fit (GoF) detection on existing generation caches.
#
# Reads a cache written by run_generate / run_detectability, applies the same
# attack editors as run_detectability (same seed and call order, so the edited
# texts match the native robustness runs), turns each completion into per-token
# pivots (detection/gof/pivots.py) and scores them with one or more GoF tests
# (detection/gof/scoring.py). Never generates and never writes into
# outputs/detectability/; results go to <output_dir>/{clean,robustness}/.
#
# Example:
#   python -m experiments.run_gof_detect \
#     --algorithm SynthID --dataset humanevalpack --language cpp \
#     --model bigcode/starcoder2-7b \
#     --generations_path outputs/generations_topk_perkey/SynthID_humanevalpack-cpp_starcoder2-7b_n20_T1_topk40_nonucleus_perkey.json \
#     --attack whitespace

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from tqdm import tqdm

from detection.gof.pivots import GOF_PIVOT_ALGORITHMS, extract_pivots
from detection.gof.scoring import GOF_TESTS, TAIL_METHODS, SimulatedNull, text_score
from evaluation.tools.human_reference import human_reference
from evaluation.tools.success_rate_calculator import DynamicThresholdSuccessRateCalculator
from experiments.common import (
    chdir_project_root,
    ensure_output_dir,
    load_code_model,
    load_watermark,
    resolve_dtype_name,
)
from experiments.generation_cache import dataset_filename_slug, model_slug, sampling_filename_suffix
from experiments.run_detectability import ATTACK_CHOICES, METRIC_LABELS, build_attack_editors


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _key_offset(task: dict, index: int) -> Optional[int]:
    offsets = task.get("watermarked_key_offsets") or []
    if len(offsets) != len(task.get("watermarked", [])):
        return None
    return int(offsets[index])


def _edit(text: str, editors, prompt: str) -> str:
    for editor in editors:
        text = editor.edit(text, prompt)
    return text


def output_path(args: argparse.Namespace, meta: dict) -> Path:
    mode = "clean" if args.attack == "none" else "robustness"
    slug = dataset_filename_slug(meta["dataset"], language=meta.get("language"), library=meta.get("library"))
    suffix = sampling_filename_suffix(meta.get("temperature"), meta.get("top_p"))
    context = "_promptctx" if args.unbiased_context == "prompt" and args.algorithm == "Unbiased" else ""
    negatives = "_vshuman" if getattr(args, "negatives", "unwatermarked") == "human" else ""
    name = f"{args.algorithm}_{slug}_{model_slug(meta['model'])}_{args.attack}_gof{negatives}{context}{suffix}.json"
    return ensure_output_dir(f"{args.output_dir}/{mode}") / name


def compute_metrics(wm: List[float], unwm: List[float], fprs: List[float]) -> dict:
    out = {}
    for fpr in fprs:
        calc = DynamicThresholdSuccessRateCalculator(
            labels=METRIC_LABELS, rule="target_fpr", target_fpr=fpr, reverse=True
        )
        out[f"target_fpr{fpr:g}"] = calc.calculate(wm, unwm)
    return out


def run(args: argparse.Namespace) -> dict:
    chdir_project_root()
    _set_seed(args.seed)
    cache = json.loads(Path(args.generations_path).read_text(encoding="utf-8"))
    meta = cache.get("meta") or {}
    if meta.get("algorithm") != args.algorithm:
        raise SystemExit(f"Cache algorithm {meta.get('algorithm')!r} != --algorithm {args.algorithm!r}")
    temperature = float(meta.get("temperature") if meta.get("temperature") is not None else 0.2)
    top_p = float(meta.get("top_p") if meta.get("top_p") is not None else 0.95)
    language = meta.get("language") or None

    transformers_config = load_code_model(
        meta["model"], device=args.device, temperature=temperature, top_p=top_p, dtype=args.dtype
    )
    watermark = load_watermark(args.algorithm, transformers_config, args.config_path)
    def make_editors():
        return build_attack_editors(
            args.attack,
            args.deletion_ratio,
            language=language,
            attack_seed=args.attack_seed if args.attack_seed is not None else args.seed,
            rename_frac=args.rename_frac,
            dead_code_inserts=args.dead_code_inserts,
            whitespace_intensity=args.whitespace_intensity,
        )

    editors = make_editors()
    # Human texts get their own editors so the watermarked side keeps the same
    # attack RNG stream as the unwatermarked-negative runs.
    human_editors = make_editors() if args.negatives == "human" else None
    null = SimulatedNull(n_null=args.n_null, seed=args.seed, cache_dir=args.null_cache_dir, tail=args.tail)
    pivot_rng = np.random.default_rng(args.seed)
    human_rng = np.random.default_rng([args.seed, 1])
    tasks = cache["tasks"][: args.max_tasks] if args.max_tasks else cache["tasks"]

    records = []
    started = time.time()
    for task in tqdm(tasks, desc=f"GoF {args.algorithm} {args.attack}"):
        i = args.detect_sample_index
        prompt = task["prompt"]
        offset = _key_offset(task, i)
        watermark.set_key_offset(offset)
        context = prompt if args.unbiased_context == "prompt" else None
        record = {"task_id": task.get("task_id"), "key_offset": offset}
        # Edit wm then unwm, like run_detectability, so the attack RNG matches.
        wm_edited = _edit(task["watermarked"][i], editors, prompt)
        unwm_edited = _edit(task["unwatermarked"][i], editors, prompt)

        def pivots_for(text, rng):
            return extract_pivots(args.algorithm, watermark, text, rng, key_offset=offset, prompt=context)

        wm_pivots = pivots_for(wm_edited, pivot_rng)
        if args.negatives == "human":
            # Extract (and discard) the unwatermarked pivots so the randomized
            # transforms on the watermarked side match the unwatermarked runs.
            pivots_for(unwm_edited, pivot_rng)
            human_text = human_reference(task, language)
            negative = None if human_text is None else pivots_for(_edit(human_text, human_editors, prompt), human_rng)
        else:
            negative = pivots_for(unwm_edited, pivot_rng)
        # "unwm" is the negative class: unwatermarked completion or human reference.
        for side, pivots in (("wm", wm_pivots), ("unwm", negative)):
            if pivots is None:
                record[f"{side}_n_pivots"] = 0
                record[f"{side}_log10p"] = {t: None for t in args.tests}
                continue
            record[f"{side}_n_pivots"] = int(np.asarray(pivots).shape[-1])
            record[f"{side}_log10p"] = text_score(args.algorithm, pivots, args.tests, null)
        records.append(record)

    results = {}
    for test in args.tests:
        pairs = [
            (r["wm_log10p"][test], r["unwm_log10p"][test])
            for r in records
            if r["wm_log10p"][test] is not None and r["unwm_log10p"][test] is not None
        ]
        wm = [p[0] for p in pairs]
        unwm = [p[1] for p in pairs]
        results[test] = {
            "n_scored": len(pairs),
            "n_skipped": len(records) - len(pairs),
            "metrics": compute_metrics(wm, unwm, args.target_fprs) if pairs else {},
        }

    payload = {
        "rq": "RQ2",
        "detector": "gof",
        "algorithm": args.algorithm,
        "attack": args.attack,
        "attack_seed": args.attack_seed if args.attack_seed is not None else args.seed,
        "whitespace_intensity": args.whitespace_intensity if args.attack == "whitespace" else None,
        "rename_frac": args.rename_frac if args.attack == "identifier_rename" else None,
        "dead_code_inserts": args.dead_code_inserts if args.attack == "dead_code" else None,
        "dataset": meta["dataset"],
        "language": meta.get("language"),
        "library": meta.get("library"),
        "model": meta["model"],
        "temperature": temperature,
        "top_p": top_p,
        "generations_path": str(args.generations_path),
        "config_path": args.config_path,
        "unbiased_context": args.unbiased_context if args.algorithm == "Unbiased" else None,
        "negatives": args.negatives,
        "detect_sample_index": args.detect_sample_index,
        "n_tasks": len(records),
        "n_null": args.n_null,
        "tail": args.tail,
        "score": "log10 p-value (lower = watermarked)",
        "tests": results,
        "seconds": round(time.time() - started, 1),
        "dtype": resolve_dtype_name(args.dtype, args.device),
        "records": records,
    }
    out = output_path(args, meta)
    out.write_text(json.dumps(payload, indent=2))
    print(f"Wrote {out}")
    for test, res in results.items():
        m = res["metrics"].get(f"target_fpr{args.target_fprs[0]:g}", {})
        print(f"  {test:7s} AUROC={m.get('roc_auc', float('nan')):.3f}  "
              f"TPR@{args.target_fprs[0]:g}={m.get('TPR', float('nan')):.3f}  n={res['n_scored']}")
    return payload


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="GoF detection on cached generations (clean or attacked).")
    p.add_argument("--algorithm", required=True, choices=GOF_PIVOT_ALGORITHMS)
    p.add_argument("--generations_path", required=True, help="Existing generation cache JSON.")
    p.add_argument("--config_path", default=None, help="Algorithm config (default config/{algorithm}.json).")
    p.add_argument("--tests", nargs="+", default=list(GOF_TESTS), choices=GOF_TESTS)
    p.add_argument("--attack", default="none", choices=ATTACK_CHOICES)
    p.add_argument("--attack_seed", type=int, default=None, help="Default: --seed, as in run_detectability.")
    p.add_argument("--whitespace_intensity", type=float, default=0.5)
    p.add_argument("--rename_frac", type=float, default=0.8)
    p.add_argument("--dead_code_inserts", type=int, default=2)
    p.add_argument("--deletion_ratio", type=float, default=0.1)
    p.add_argument("--unbiased_context", default="completion", choices=["completion", "prompt"],
                   help="Model context for Unbiased pivots: the completion alone (like native) or prompt + completion.")
    p.add_argument("--negatives", default="unwatermarked", choices=["unwatermarked", "human"],
                   help="Negative class: unwatermarked completions (default) or human-written reference "
                        "solutions; human runs add _vshuman to the output name.")
    p.add_argument("--detect_sample_index", type=int, default=0)
    p.add_argument("--target_fprs", type=float, nargs="+", default=[0.01, 0.05])
    p.add_argument("--n_null", type=int, default=100000, help="Null simulations per length for hc / kuiper.")
    p.add_argument("--tail", default="gpd", choices=TAIL_METHODS,
                   help="Tail beyond the null's 99th percentile: generalized Pareto (default) or the "
                        "earlier exponential fit, which is too light for hc.")
    p.add_argument("--null_cache_dir", default="outputs/gof/null_cache")
    p.add_argument("--max_tasks", type=int, default=None, help="Score only the first N tasks (smoke tests).")
    p.add_argument("--output_dir", default="outputs/gof")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default=None)
    p.add_argument("--dtype", default="bfloat16")
    return p


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
