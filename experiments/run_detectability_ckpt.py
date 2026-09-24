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

"""RQ2 detectability with per-sample crash recovery.

Same generation / detection logic as ``run_detectability.py``:

- TruncateTask (prompt-stripped) completions
- Detect on completion only (no prompt prepend)
- Shared ``outputs/generations/`` JSON written when the run finishes
- ``resolve_reverse``, optional GoF wrap, attacks, ``n_samples``,
  ``--detect_sample_index``

Additionally, every finished (kind, task_index, sample_index) unit is appended
to a JSONL checkpoint and fsync'd before the next one starts. Re-running the
same command skips completed units and continues.

    python -m experiments.run_detectability_ckpt \\
        --algorithm ITSEdit --dataset humaneval \\
        --max_samples 20 --n_samples 1 --detector native
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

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
from evaluation.tools.code_completion import (
    format_generation_prompt,
    stop_words_for,
    watermark_code_stopping,
)
from experiments.generation_cache import (
    CACHE_COMPLETION_EDITORS,
    build_cache_path,
    dataset_filename_slug,
    finalize_completion,
    model_slug,
    prompt_mode_filename_suffix,
    save_generations,
)
from experiments.run_detectability import (
    ATTACK_CHOICES,
    DETECTOR_CHOICES,
    _score_texts,
    add_threshold_args,
    build_attack_editors,
    compute_detectability_metrics,
    detectability_json_filename,
    maybe_wrap_gof,
    resolve_reverse,
    set_seed,
)
from detection.gof.adapter import DEFAULT_GOF_TESTS

WATERMARKED = "watermarked"
UNWATERMARKED = "unwatermarked"
CkptKey = Tuple[str, int, int]  # (kind, task_index, sample_index)


def _read_checkpoint(path: Path) -> Dict[CkptKey, dict]:
    """Load completed records, tolerating a truncated final line from a hard crash."""
    done: Dict[CkptKey, dict] = {}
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
                print(f"  [ckpt] discarding unparseable line {line_no} (crash mid-write)")
                continue
            sample_index = int(rec.get("sample_index", 0))
            done[(rec["kind"], int(rec["index"]), sample_index)] = rec
    return done


def _append_checkpoint(path: Path, record: dict) -> None:
    """Append one record durably: write + flush + fsync so a crash cannot lose it."""
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _unit_seed(seed_base: int, kind: str, task_i: int, sample_j: int, n_samples: int) -> int:
    """Deterministic per-unit seed so resume matches an uninterrupted run."""
    kind_off = 0 if kind == WATERMARKED else 1
    return seed_base + (task_i * n_samples + sample_j) * 2 + kind_off


def _sample_indices(n_samples: int, detect_sample_index: Optional[int]) -> List[int]:
    if detect_sample_index is None:
        return list(range(n_samples))
    if detect_sample_index < 0 or detect_sample_index >= n_samples:
        raise ValueError(
            f"--detect_sample_index {detect_sample_index} out of range "
            f"for n_samples={n_samples}"
        )
    return [detect_sample_index]


def _ckpt_path(args: argparse.Namespace) -> Path:
    suffix = prompt_mode_filename_suffix(args.prompt_mode)
    slug = dataset_filename_slug(args.dataset, args.language, args.library)
    name = (
        f"{args.algorithm}_{slug}_{model_slug(args.model)}"
        f"_n{args.n_samples}_m{args.max_samples}{suffix}.jsonl"
    )
    return ensure_output_dir(f"{args.output_dir}/detect_ckpt") / name


def _build_generations_payload(
    dataset,
    done: Dict[CkptKey, dict],
    args: argparse.Namespace,
    gens_path: Path,
    n_tasks: int,
) -> Dict[str, Any]:
    """Assemble the shared generations JSON from checkpointed completions."""
    tasks: List[Dict[str, Any]] = []
    for i in range(n_tasks):
        prompt = dataset.get_prompt(i)
        reference = dataset.get_reference(i)
        task_id = reference.get("task_id", i)
        wm_list: List[str] = []
        unwm_list: List[str] = []
        for j in range(args.n_samples):
            wm_rec = done.get((WATERMARKED, i, j))
            unwm_rec = done.get((UNWATERMARKED, i, j))
            # When only --detect_sample_index was run, other slots stay empty strings.
            wm_list.append(wm_rec["text"] if wm_rec else "")
            unwm_list.append(unwm_rec["text"] if unwm_rec else "")
        tasks.append(
            {
                "task_id": task_id,
                "prompt": prompt,
                "reference": reference,
                "watermarked": wm_list,
                "unwatermarked": unwm_list,
            }
        )
    return {
        "meta": {
            "algorithm": args.algorithm,
            "dataset": args.dataset,
            "model": args.model,
            "n_samples": args.n_samples,
            "seed": args.seed,
            "max_new_tokens": args.max_new_tokens,
            "config_path": args.config_path,
            "temperature": args.temperature,
            "dtype": resolve_dtype_name(args.dtype, args.device),
            "prompt_mode": args.prompt_mode,
            "language": args.language,
            "library": args.library,
            "completion_editors": list(CACHE_COMPLETION_EDITORS),
            "stop_words": stop_words_for(args.dataset, language=args.language),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "path": str(gens_path),
            "source": "run_detectability_ckpt",
        },
        "tasks": tasks,
    }


def run(args: argparse.Namespace) -> dict:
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
    n_tasks = dataset.prompt_nums
    sample_js = _sample_indices(args.n_samples, args.detect_sample_index)

    ckpt_path = _ckpt_path(args)
    if args.force_regenerate and ckpt_path.exists():
        ckpt_path.unlink()
        print(f"  [ckpt] removed {ckpt_path} (--force_regenerate)")

    done = _read_checkpoint(ckpt_path)
    todo: List[Tuple[str, int, int]] = [
        (kind, i, j)
        for i in range(n_tasks)
        for j in sample_js
        for kind in (WATERMARKED, UNWATERMARKED)
        if (kind, i, j) not in done
    ]
    print(f"checkpoint: {ckpt_path}")
    print(
        f"  {len(done)} record(s) already complete, {len(todo)} remaining "
        f"(of {2 * n_tasks * len(sample_js)} targeted)"
    )

    gens_path = build_cache_path(
        args.output_dir,
        args.algorithm,
        args.dataset,
        args.model,
        args.n_samples,
        args.generations_path,
        prompt_mode=args.prompt_mode,
        language=args.language,
        library=args.library,
        temperature=args.temperature,
        top_p=args.top_p,
    )

    watermark = None
    if todo:
        transformers_config = load_code_model(
            args.model,
            device=args.device,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            dtype=args.dtype,
        )
        watermark = load_watermark(args.algorithm, transformers_config, args.config_path)
        detect_watermark = maybe_wrap_gof(watermark, args)
        attack_editors = build_attack_editors(
            args.attack,
            args.deletion_ratio,
            language=args.language,
            attack_seed=(
                args.attack_seed
                if getattr(args, "attack_seed", None) is not None
                else args.seed
            ),
            rename_frac=getattr(args, "rename_frac", 0.8),
            dead_code_inserts=getattr(args, "dead_code_inserts", 2),
            whitespace_intensity=getattr(args, "whitespace_intensity", 0.5),
            llm_model=getattr(args, "llm_model", "gpt-3.5-turbo"),
        )

        tokenizer = transformers_config.tokenizer
        t0 = time.time()
        for n, (kind, i, j) in enumerate(todo, 1):
            prompt = dataset.get_prompt(i)
            gen_prompt = format_generation_prompt(tokenizer, prompt, args.prompt_mode)
            language = (dataset.get_reference(i) or {}).get("language")
            # Pin RNG per unit so resume matches an uninterrupted run.
            torch.manual_seed(_unit_seed(args.seed_base, kind, i, j, args.n_samples))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(
                    _unit_seed(args.seed_base, kind, i, j, args.n_samples)
                )

            with watermark_code_stopping(
                watermark, gen_prompt, args.dataset, language=language
            ):
                if kind == WATERMARKED:
                    raw = watermark.generate_watermarked_text(gen_prompt)
                else:
                    raw = watermark.generate_unwatermarked_text(gen_prompt)
            text = finalize_completion(
                raw,
                gen_prompt,
                args.dataset,
                tokenizer=tokenizer,
                language=language,
            )
            scored = _score_texts(detect_watermark, [text], attack_editors, prompt)
            if not scored:
                record = {
                    "kind": kind,
                    "index": i,
                    "sample_index": j,
                    "score": None,
                    "invalid": True,
                    "text": text,
                    "seconds": round(time.time() - t0, 1),
                }
                _append_checkpoint(ckpt_path, record)
                done[(kind, i, j)] = record
                print(
                    f"  [{n}/{len(todo)}] {kind:<14} task={i:<3} sample={j:<2} "
                    f"score=skip/short ({record['seconds']:.1f}s elapsed)",
                    flush=True,
                )
                continue
            score = scored[0]

            record = {
                "kind": kind,
                "index": i,
                "sample_index": j,
                "score": score,
                "text": text,
                "seconds": round(time.time() - t0, 1),
            }
            _append_checkpoint(ckpt_path, record)
            done[(kind, i, j)] = record
            print(
                f"  [{n}/{len(todo)}] {kind:<14} task={i:<3} sample={j:<2} "
                f"score={score:.6g} ({record['seconds']:.1f}s elapsed)",
                flush=True,
            )
    else:
        print("  nothing to do — all targeted samples already checkpointed")

    # Scores in the same order as run_detectability (task-major, then sample).
    # Skip units marked invalid / unscored (too short for that detector).
    wm_scores: List[float] = []
    unwm_scores: List[float] = []
    n_considered = 0
    n_skipped = 0
    n_skipped_watermarked = 0
    n_skipped_unwatermarked = 0
    for i in range(n_tasks):
        for j in sample_js:
            n_considered += 1
            wm_rec = done[(WATERMARKED, i, j)]
            unwm_rec = done[(UNWATERMARKED, i, j)]
            wm_invalid = bool(wm_rec.get("invalid") or wm_rec.get("score") is None)
            unwm_invalid = bool(unwm_rec.get("invalid") or unwm_rec.get("score") is None)
            if wm_invalid:
                n_skipped_watermarked += 1
            if unwm_invalid:
                n_skipped_unwatermarked += 1
            if wm_invalid or unwm_invalid:
                n_skipped += 1
                continue
            wm_scores.append(float(wm_rec["score"]))
            unwm_scores.append(float(unwm_rec["score"]))
    print(
        f"Skipped {n_skipped}/{n_considered} sample pair(s) "
        f"(wm={n_skipped_watermarked}, unwm={n_skipped_unwatermarked}; "
        f"detector invalid / too short to score)."
    )
    reverse = resolve_reverse(args.algorithm, args.detector, args.reverse)
    metrics = compute_detectability_metrics(
        args, wm_scores, unwm_scores, watermark, reverse
    )

    # Persist shared generations cache (same path / schema as run_detectability).
    gens_payload = _build_generations_payload(dataset, done, args, gens_path, n_tasks)
    save_generations(gens_path, gens_payload)
    print(f"Wrote generations: {gens_path}")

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
        "dtype": resolve_dtype_name(args.dtype, args.device),
        "max_samples": args.max_samples,
        "n_samples": args.n_samples,
        "detect_sample_index": args.detect_sample_index,
        "force_regenerate": args.force_regenerate,
        "generations_path": str(gens_path),
        "prompt_mode": args.prompt_mode,
        "language": args.language,
        "library": args.library,
        "checkpoint_path": str(ckpt_path),
        "lower_score_is_watermarked": reverse,
        "threshold_mode": args.threshold_mode,
        "n_considered": n_considered,
        "n_scored": len(wm_scores),
        "n_skipped": n_skipped,
        "n_skipped_watermarked": n_skipped_watermarked,
        "n_skipped_unwatermarked": n_skipped_unwatermarked,
        "metrics": metrics,
        "notes": (
            "Checkpointed RQ2: TruncateTask + dataset stop postprocess, detect on "
            "completion only (same logic as run_detectability). Per-unit JSONL under "
            "detect_ckpt/; shared generations JSON written on completion/resume finish."
        ),
        "wm_scores": wm_scores,
        "unwm_scores": unwm_scores,
    }

    out_dir = ensure_output_dir(f"{args.output_dir}/detectability/{mode}")
    out_path = out_dir / detectability_json_filename(args, metrics)
    write_json(out_path, payload)
    print(f"Wrote {out_path}")
    print(metrics)
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "RQ2 detectability with per-sample JSONL checkpointing "
            "(same detection logic as run_detectability)."
        )
    )
    add_shared_args(parser)
    parser.add_argument(
        "--attack",
        type=str,
        default="none",
        choices=ATTACK_CHOICES,
        help=(
            "Attack before detection: none | word_deletion | whitespace | "
            "identifier_rename | dead_code | llm_refactor."
        ),
    )
    parser.add_argument(
        "--deletion_ratio",
        type=float,
        default=0.1,
        help="WordDeletion ratio when --attack word_deletion.",
    )
    parser.add_argument(
        "--attack_seed",
        type=int,
        default=None,
        help="RNG seed for code attacks (default: --seed).",
    )
    parser.add_argument(
        "--whitespace_intensity",
        type=float,
        default=0.5,
        help="Aggressiveness of --attack whitespace in [0, 1].",
    )
    parser.add_argument(
        "--rename_frac",
        type=float,
        default=0.8,
        help="Fraction of renamable locals for --attack identifier_rename.",
    )
    parser.add_argument(
        "--dead_code_inserts",
        type=int,
        default=2,
        help="Number of no-op inserts for --attack dead_code.",
    )
    parser.add_argument(
        "--llm_model",
        type=str,
        default="gpt-3.5-turbo",
        help="OpenAI chat model for --attack llm_refactor (needs OPENAI_API_KEY).",
    )
    parser.add_argument(
        "--detector_type",
        "--detector",
        dest="detector",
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
        help=(
            "If set, only generate/score this sample index per task. "
            "Default: all n_samples."
        ),
    )
    add_threshold_args(parser)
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
    parser.add_argument(
        "--seed_base",
        type=int,
        default=1234,
        help=(
            "Per-unit RNG seed base; unit (kind, task i, sample j) uses "
            "seed_base + (i*n_samples+j)*2 + kind_offset."
        ),
    )
    return parser


def main() -> None:
    chdir_project_root()
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
