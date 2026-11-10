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

Uses the shared generation cache (``outputs/generations/``): generate-on-miss,
or regenerate with ``--force_regenerate``. No separate ``run_generate`` step required.

Detection matches MarkLLM ``WatermarkedTextDetectionPipeline``:
score **prompt-stripped completions** (do not re-prepend the prompt).

Modes via --attack:
  none                clean WM vs unWM detection scores
  word_deletion       WordDeletion on cached completions
  whitespace          spacing / blank-line formatting noise
  identifier_rename   rename locals (Python ``ast``; light heuristics elsewhere)
  dead_code           insert no-ops / dead branches
  llm_refactor        OpenAI refactor (needs OPENAI_API_KEY; slower / costlier)

Detectors via --detector / --detector_type:
  native   watermark.detect_watermark (default)
  gof      GoF tests on continuous SynthID pivots (He et al., NeurIPS 2025)
"""

from __future__ import annotations

import argparse
import random
from typing import List, Optional

import numpy as np
import torch
from tqdm import tqdm

from detection.gof.adapter import DEFAULT_GOF_TESTS, GOF_STUB_ALGORITHMS, GOF_SUPPORTED_ALGORITHMS
from detection.gof.wrapper import WatermarkWithGoFDetection
from evaluation.tools.success_rate_calculator import (
    DynamicThresholdSuccessRateCalculator,
    FundamentalSuccessRateCalculator,
)
from evaluation.tools.text_editor import TextEditor, WordDeletion
from evaluation.tools.human_reference import human_reference
from evaluation.tools.code_attack_editors import (
    CodeWhitespaceEditor,
    DeadCodeEditor,
    IdentifierRenameEditor,
    LLMCodeRefactorEditor,
)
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
from experiments.generation_cache import (
    build_cache_path,
    dataset_filename_slug,
    generate_or_load,
    model_slug,
    prompt_mode_filename_suffix,
)

ATTACK_CHOICES = [
    "none",
    "word_deletion",
    "whitespace",
    "identifier_rename",
    "dead_code",
    "llm_refactor",
]
DETECTOR_CHOICES = ["native", "gof"]
THRESHOLD_MODE_CHOICES = ["dynamic", "fixed"]
NEGATIVES_CHOICES = ["unwatermarked", "human"]
METRIC_LABELS = ["TPR", "F1", "FPR", "ACC"]

# Algorithms whose native detect_watermark returns a p-value, i.e. LOWER scores indicate a
# watermark (`is_watermarked = p_val < p_threshold`). DynamicThresholdSuccessRateCalculator
# assumes higher-is-positive by default, so these must be scored with reverse=True or their
# TPR/F1/ACC come out inverted (an AUROC below 0.5 is the tell).
LOWER_SCORE_IS_WATERMARKED = {"Unbiased", "EXPEdit", "ITSEdit"}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_reverse(algorithm: str, detector: str, override: str = "auto") -> bool:
    """Return the `reverse` flag for the success-rate calculator.

    reverse=True means lower scores are treated as the positive (watermarked) class.
    """
    if override == "true":
        return True
    if override == "false":
        return False
    if detector == "gof":
        return False
    return algorithm in LOWER_SCORE_IS_WATERMARKED


def config_fixed_threshold(watermark=None, algorithm: Optional[str] = None, config_path: Optional[str] = None) -> Optional[float]:
    """Native detector cut from a loaded watermark or its JSON config file."""
    cfg_obj = getattr(watermark, "config", None) if watermark is not None else None
    if cfg_obj is not None:
        for attr in ("threshold", "z_threshold", "p_threshold"):
            value = getattr(cfg_obj, attr, None)
            if value is not None:
                return float(value)
    from utils.utils import load_config_file

    path = config_path or (f"config/{algorithm}.json" if algorithm else None)
    if not path:
        return None
    cfg = load_config_file(path)
    for key in ("threshold", "z_threshold", "p_threshold"):
        if cfg.get(key) is not None:
            return float(cfg[key])
    return None


def resolve_fixed_threshold(args: argparse.Namespace, watermark=None) -> float:
    """CLI ``--fixed_threshold`` overrides the algorithm config cut."""
    if args.fixed_threshold is not None:
        return float(args.fixed_threshold)
    cfg_thr = config_fixed_threshold(
        watermark,
        algorithm=getattr(args, "algorithm", None),
        config_path=getattr(args, "config_path", None),
    )
    if cfg_thr is not None:
        return cfg_thr
    raise ValueError(
        "--threshold_mode fixed needs a cut: pass --fixed_threshold, or use an "
        "algorithm config with threshold / z_threshold / p_threshold."
    )


def compute_detectability_metrics(
    args: argparse.Namespace,
    wm_scores: List[float],
    unwm_scores: List[float],
    watermark,
    reverse: bool,
) -> dict:
    """TPR/FPR via dynamic ROC/F1 search, or a single config/CLI fixed cut."""
    if args.threshold_mode == "fixed":
        threshold = resolve_fixed_threshold(args, watermark)
        calculator = FundamentalSuccessRateCalculator(
            labels=METRIC_LABELS, reverse=reverse
        )
        metrics = calculator.calculate(
            wm_scores, unwm_scores, threshold=threshold
        )
        metrics["threshold"] = float(threshold)
        metrics["threshold_mode"] = "fixed"
        metrics["threshold_source"] = (
            "cli" if args.fixed_threshold is not None else "config"
        )
        return metrics

    calculator = DynamicThresholdSuccessRateCalculator(
        labels=METRIC_LABELS,
        rule=args.rule,
        target_fpr=args.target_fpr,
        reverse=reverse,
    )
    metrics = calculator.calculate(wm_scores, unwm_scores)
    metrics["threshold_mode"] = "dynamic"
    metrics["rule"] = args.rule
    if args.rule == "target_fpr":
        metrics["target_fpr"] = float(args.target_fpr)
    return metrics


def metrics_output_tag(args: argparse.Namespace, metrics: dict) -> str:
    """Filename suffix for the detectability JSON."""
    if args.threshold_mode == "fixed":
        return f"fixed{metrics['threshold']:g}"
    if args.rule == "target_fpr":
        return f"target_fpr{args.target_fpr:g}"
    return args.rule


def detectability_json_filename(args: argparse.Namespace, metrics: dict) -> str:
    """Match generation-cache naming: include model, language/library, instruct suffix."""
    from experiments.generation_cache import sampling_filename_suffix

    det_tag = args.detector if args.detector == "native" else f"gof-{args.gof_test}"
    rule_tag = metrics_output_tag(args, metrics)
    suffix = prompt_mode_filename_suffix(getattr(args, "prompt_mode", "completion"))
    sample_suffix = sampling_filename_suffix(
        getattr(args, "temperature", None),
        getattr(args, "top_p", None),
    )
    slug = dataset_filename_slug(
        args.dataset,
        language=getattr(args, "language", None),
        library=getattr(args, "library", None),
    )
    neg_tag = "_vshuman" if getattr(args, "negatives", "unwatermarked") == "human" else ""
    return (
        f"{args.algorithm}_{slug}_{model_slug(args.model)}"
        f"_{args.attack}_{det_tag}{neg_tag}_{rule_tag}{sample_suffix}{suffix}.json"
    )


def add_threshold_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--threshold_mode",
        type=str,
        default="dynamic",
        choices=THRESHOLD_MODE_CHOICES,
        help=(
            "How TPR/FPR are computed. 'dynamic' searches a cut "
            "(--rule best | target_fpr). 'fixed' uses FundamentalSuccessRateCalculator "
            "at --fixed_threshold or the algorithm config threshold."
        ),
    )
    parser.add_argument(
        "--rule",
        type=str,
        default="best",
        choices=["best", "target_fpr"],
        help="Dynamic-mode rule: in-sample best F1, or TPR at FPR ≤ --target_fpr.",
    )
    parser.add_argument("--target_fpr", type=float, default=0.01)
    parser.add_argument(
        "--fixed_threshold",
        type=float,
        default=None,
        help=(
            "Score cut for --threshold_mode fixed (overrides config). "
            "SynthID: mean g-value; KGW/SWEET: z; Unbiased/EXPEdit/ITSEdit: p-value."
        ),
    )


def build_attack_editors(
    attack: str,
    deletion_ratio: float = 0.1,
    *,
    language: Optional[str] = None,
    attack_seed: int = 0,
    rename_frac: float = 0.8,
    dead_code_inserts: int = 2,
    whitespace_intensity: float = 0.5,
    llm_model: str = "gpt-3.5-turbo",
) -> List[TextEditor]:
    """Editors applied to *cached* completions (already TruncateTask'd)."""
    editors: List[TextEditor] = []
    if attack == "none":
        return editors
    if attack == "word_deletion":
        editors.append(WordDeletion(ratio=deletion_ratio))
        return editors
    if attack == "whitespace":
        editors.append(
            CodeWhitespaceEditor(
                seed=attack_seed, intensity=whitespace_intensity, language=language
            )
        )
        return editors
    if attack == "identifier_rename":
        editors.append(
            IdentifierRenameEditor(
                seed=attack_seed, rename_frac=rename_frac, language=language
            )
        )
        return editors
    if attack == "dead_code":
        editors.append(
            DeadCodeEditor(
                seed=attack_seed, n_inserts=dead_code_inserts, language=language
            )
        )
        return editors
    if attack == "llm_refactor":
        editors.append(
            LLMCodeRefactorEditor(openai_model=llm_model, language=language)
        )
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


def _select_texts(samples: List, detect_sample_index: Optional[int]) -> List:
    if detect_sample_index is None:
        return list(samples)
    if detect_sample_index < 0 or detect_sample_index >= len(samples):
        raise ValueError(
            f"--detect_sample_index {detect_sample_index} out of range "
            f"for n_samples={len(samples)}"
        )
    return [samples[detect_sample_index]]


def _task_key_offsets(task: dict) -> List[Optional[int]]:
    """Per-sample generation key offsets, or all-None when the cache has none.

    PF and Unbiased draw a fresh key per sample so that a batch does not decode
    identically; their detectors need that exact key. KGW, SWEET, SynthID and
    EXPEdit record nothing, and score the same way regardless.
    """
    samples = task.get("watermarked", [])
    offsets = task.get("watermarked_key_offsets") or []
    if len(offsets) != len(samples):
        return [None] * len(samples)
    return [int(o) for o in offsets]


def _score_texts(
    watermark, texts: List[str], editors: List[TextEditor], prompt: str
) -> List[float]:
    """Score cached completions only (no prompt prepend — matches MarkLLM pipeline).

    Texts marked ``invalid`` by the detector (too short to hash / n-gram /
    score, e.g. SynthID length ``<= ngram_len``, KGW/SWEET/Unbiased
    ``<= prefix_length``, PF ``<= ngram``, empty EXPEdit/ITSEdit) are skipped
    and omitted from the returned list.
    """
    scores: List[float] = []
    for text in texts:
        edited = text
        for editor in editors:
            edited = editor.edit(edited, prompt)
        result = watermark.detect_watermark(edited, return_dict=True)
        if result.get("invalid") or result.get("score") is None:
            continue
        # Cast: some detectors return numpy scalars; calculator requires built-in float.
        scores.append(float(result["score"]))
    return scores


def run_detectability(args: argparse.Namespace) -> dict:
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
    transformers_config = load_code_model(
        args.model,
        device=args.device,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        dtype=args.dtype,
    )
    # Generate with the native watermark; wrap for GoF only at detection time.
    watermark = load_watermark(args.algorithm, transformers_config, args.config_path)

    cache = generate_or_load(
        watermark=watermark,
        dataset=dataset,
        algorithm=args.algorithm,
        dataset_name=args.dataset,
        model=args.model,
        n_samples=args.n_samples,
        output_dir=args.output_dir,
        generations_path=args.generations_path,
        reuse_generations=args.reuse_generations and not args.force_regenerate,
        force_regenerate=args.force_regenerate,
        seed=args.seed,
        max_new_tokens=args.max_new_tokens,
        config_path=args.config_path,
        temperature=args.temperature,
        top_p=args.top_p,
        dtype=resolve_dtype_name(args.dtype, args.device),
        prompt_mode=args.prompt_mode,
        language=args.language,
        library=args.library,
        batch_size=args.gen_batch_size,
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

    detect_watermark = maybe_wrap_gof(watermark, args)
    attack_editors = build_attack_editors(
        args.attack,
        args.deletion_ratio,
        language=args.language,
        attack_seed=(
            args.attack_seed if getattr(args, "attack_seed", None) is not None else args.seed
        ),
        rename_frac=getattr(args, "rename_frac", 0.8),
        dead_code_inserts=getattr(args, "dead_code_inserts", 2),
        whitespace_intensity=getattr(args, "whitespace_intensity", 0.5),
        llm_model=getattr(args, "llm_model", "gpt-3.5-turbo"),
    )
    negatives = getattr(args, "negatives", "unwatermarked")
    if negatives == "human" and args.detect_sample_index is None:
        raise SystemExit(
            "--negatives human pairs one reference solution per task; "
            "pass --detect_sample_index (e.g. 0)."
        )
    # Separate editors for the human texts, so the watermarked side sees the
    # same attack RNG stream as the unwatermarked-negative runs.
    human_editors = (
        build_attack_editors(
            args.attack,
            args.deletion_ratio,
            language=args.language,
            attack_seed=(
                args.attack_seed if getattr(args, "attack_seed", None) is not None else args.seed
            ),
            rename_frac=getattr(args, "rename_frac", 0.8),
            dead_code_inserts=getattr(args, "dead_code_inserts", 2),
            whitespace_intensity=getattr(args, "whitespace_intensity", 0.5),
            llm_model=getattr(args, "llm_model", "gpt-3.5-turbo"),
        )
        if negatives == "human"
        else []
    )

    wm_scores: List[float] = []
    unwm_scores: List[float] = []
    pair_task_ids: List = []  # task of each (wm_scores[i], unwm_scores[i]) pair
    n_considered = 0
    n_skipped = 0
    n_skipped_watermarked = 0
    n_skipped_unwatermarked = 0
    n_missing_human = 0
    for task in tqdm(cache["tasks"], desc="Detecting", leave=True):
        prompt = task["prompt"]
        wm_texts = _select_texts(task["watermarked"], args.detect_sample_index)
        unwm_texts = _select_texts(task["unwatermarked"], args.detect_sample_index)
        offsets = _select_texts(_task_key_offsets(task), args.detect_sample_index)
        human_text = human_reference(task, args.language) if negatives == "human" else None
        # Pair by sample index so a short WM/unWM skip does not desync lists.
        for wm_text, unwm_text, key_offset in zip(wm_texts, unwm_texts, offsets):
            n_considered += 1
            # Re-key to the sample's generation key; no-op when none was recorded.
            watermark.set_key_offset(key_offset)
            wm_scored = _score_texts(detect_watermark, [wm_text], attack_editors, prompt)
            if negatives == "human":
                # Advance the attack RNG exactly as the unwatermarked runs do.
                for editor in attack_editors:
                    editor.edit(unwm_text, prompt)
                if human_text is None:
                    n_missing_human += 1
                unwm_scored = (
                    _score_texts(detect_watermark, [human_text], human_editors, prompt)
                    if human_text is not None
                    else []
                )
            else:
                unwm_scored = _score_texts(
                    detect_watermark, [unwm_text], attack_editors, prompt
                )
            if not wm_scored:
                n_skipped_watermarked += 1
            if not unwm_scored:
                n_skipped_unwatermarked += 1
            if not wm_scored or not unwm_scored:
                n_skipped += 1
                continue
            wm_scores.append(wm_scored[0])
            unwm_scores.append(unwm_scored[0])
            pair_task_ids.append(task.get("task_id"))
    print(
        f"Skipped {n_skipped}/{n_considered} sample pair(s) "
        f"(wm={n_skipped_watermarked}, unwm={n_skipped_unwatermarked}; "
        f"detector invalid / too short to score)."
    )

    reverse = resolve_reverse(args.algorithm, args.detector, args.reverse)
    metrics = compute_detectability_metrics(
        args, wm_scores, unwm_scores, watermark, reverse
    )

    mode = "clean" if args.attack == "none" else "robustness"
    payload = {
        "rq": "RQ2",
        "mode": mode,
        "attack": args.attack,
        "deletion_ratio": args.deletion_ratio if args.attack == "word_deletion" else None,
        "attack_seed": (
            args.attack_seed if getattr(args, "attack_seed", None) is not None else args.seed
        ),
        "whitespace_intensity": getattr(args, "whitespace_intensity", None)
        if args.attack == "whitespace"
        else None,
        "rename_frac": getattr(args, "rename_frac", None)
        if args.attack == "identifier_rename"
        else None,
        "dead_code_inserts": getattr(args, "dead_code_inserts", None)
        if args.attack == "dead_code"
        else None,
        "llm_model": getattr(args, "llm_model", None)
        if args.attack == "llm_refactor"
        else None,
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
        "lower_score_is_watermarked": reverse,
        "threshold_mode": args.threshold_mode,
        "n_considered": n_considered,
        "n_scored": len(wm_scores),
        "n_skipped": n_skipped,
        "n_skipped_watermarked": n_skipped_watermarked,
        "n_skipped_unwatermarked": n_skipped_unwatermarked,
        "negatives": negatives,
        "metrics": metrics,
        "notes": (
            "Scores from shared generation cache (TruncateTask + dataset stop "
            "postprocess; detect on completion only). "
            "Generate-on-miss; --force_regenerate overwrites outputs/generations/."
        ),
        "wm_scores": wm_scores,
        "unwm_scores": unwm_scores,
        "pair_task_ids": pair_task_ids,
    }
    if negatives == "human":
        # Same keys as the unwatermarked runs so downstream readers keep working;
        # here "unwm" is the human-written reference solution.
        payload["n_missing_human"] = n_missing_human
        payload["notes"] += (
            " Negatives are the dataset's human-written reference solutions "
            "(one per task, scored without the prompt, as in code-watermark); "
            "unwm_* fields hold the human scores."
        )

    out_dir = ensure_output_dir(f"{args.output_dir}/detectability/{mode}")
    out_path = out_dir / detectability_json_filename(args, metrics)
    write_json(out_path, payload)
    print(f"Wrote {out_path}")
    print(f"Generations: {gens_path}")
    print(metrics)
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "RQ2: clean detectability and robustness-under-edits "
            "(shared generation cache; generate-on-miss)."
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
            "If set, only score this sample index per task (use 0 to match "
            "one-gen-per-prompt MarkLLM pipeline). Default: score all n_samples."
        ),
    )
    parser.add_argument(
        "--negatives",
        type=str,
        default="unwatermarked",
        choices=NEGATIVES_CHOICES,
        help=(
            "Negative class: unwatermarked completions from the cache (default) or the "
            "dataset's human-written reference solutions (one per task; needs "
            "--detect_sample_index). Human runs add _vshuman to the output name."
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
    return parser


if __name__ == "__main__":
    chdir_project_root()
    run_detectability(build_parser().parse_args())
