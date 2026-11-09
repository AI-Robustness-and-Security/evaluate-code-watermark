# Copyright 2024–2025 evaluate-code-watermark.
#
# RQ4: watermarked generation with speculative sampling (SpS).
#
# For every task, draws --n_samples watermarked and unwatermarked completions with
# speculative sampling (watermark/speculative/), and for the first
# --baseline_samples samples times plain batch-1 decoding of the target with the
# same watermark for the speedup. Completions are finalized exactly like the
# shared caches, so run_quality / run_detectability score the result unchanged:
#
#   python -m experiments.run_quality --generations_path <cache> --n_samples 5 ... --output_dir outputs/sps
#
# Writes outputs/generations_sps/<alg>_<dataset>_<target>_n<N>_T.._sps-<draft>_g<gamma>.json
# and never touches the existing caches. Progress is saved after every task to
# <output_dir>/partial/<cache name>; rerunning the same command resumes from it.
#
# --draft_watermark watermarks the draft with the target's code for the
# watermarked samples (Hu & Huang, NeurIPS 2024, "maintain watermark strength");
# the cache name gets "-wm" after the draft. --mse draws the draft the same way
# but verifies against the unwatermarked target and draft ("maintain sampling
# efficiency"); the cache name gets "-mse". Scores are written under the
# algorithm/dataset/model stem, so use a separate --output_dir for these caches.

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM

from evaluation.tools.code_completion import (
    build_stopping_criteria,
    format_generation_prompt,
    stop_words_for,
    watermark_code_stopping,
)
from experiments.common import (
    chdir_project_root,
    ensure_output_dir,
    load_code_model,
    load_dataset,
    load_watermark,
    resolve_dtype_name,
    resolve_torch_dtype,
)
from experiments.generation_cache import (
    CACHE_COMPLETION_EDITORS,
    CACHE_VERSION,
    dataset_filename_slug,
    finalize_completion,
    model_slug,
    sampling_filename_suffix,
    save_generations,
)
from watermark.base import safe_batch_decode
from watermark.speculative import WatermarkStepper, build_logits_pipeline, speculative_sample

SPS_ALGORITHMS = ("KGW", "SWEET", "SynthID", "Unbiased", "EXPEdit")
# Maintain-sampling-efficiency keeps the output unbiased only if the draft
# reweighting averages to Q over keys, i.e. for the unbiased watermarks.
MSE_ALGORITHMS = ("SynthID", "Unbiased", "EXPEdit")
# Sampling of the existing caches: SynthID ran top-k 40 without a nucleus filter
# (temp_synthid_generate_topk40.py); the others top_p 0.95 with HF's default top-k.
DEFAULT_SAMPLING = {"SynthID": {"top_p": 1.0, "top_k": 40}}


def cache_path(args: argparse.Namespace) -> Path:
    slug = dataset_filename_slug(args.dataset, language=args.language, library=args.library)
    suffix = sampling_filename_suffix(args.temperature, args.top_p)
    draft_tag = "-mse" if args.mse else "-wm" if args.draft_watermark else ""
    name = (
        f"{args.algorithm}_{slug}_{model_slug(args.model)}_n{args.n_samples}{suffix}"
        f"_sps-{model_slug(args.draft_model)}{draft_tag}_g{args.gamma}.json"
    )
    return ensure_output_dir(args.output_dir) / name


def _timed(fn):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    started = time.perf_counter()
    out = fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return out, time.perf_counter() - started


def _new_tokens(tokenizer, raw_text: str, prompt_len: int) -> int:
    return max(0, len(tokenizer(raw_text, add_special_tokens=True)["input_ids"]) - prompt_len)


def run(args: argparse.Namespace) -> Path:
    chdir_project_root()
    if args.mse:
        if args.algorithm not in MSE_ALGORITHMS:
            raise SystemExit(f"--mse needs an unbiased watermark ({', '.join(MSE_ALGORITHMS)}).")
        args.draft_watermark = True
    defaults = DEFAULT_SAMPLING.get(args.algorithm, {})
    if args.top_p is None:
        args.top_p = defaults.get("top_p", 0.95)
    if args.top_k is None:
        args.top_k = defaults.get("top_k")

    out_path = cache_path(args)
    # Kept out of the cache folder so the batch scripts' "<alg>_*.json" glob skips it.
    partial_path = out_path.parent / "partial" / out_path.name
    partial_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and not args.force:
        print(f"Exists, skipping: {out_path}")
        return out_path

    dataset = load_dataset(args.dataset, max_samples=args.max_samples, language=args.language,
                           library=args.library, from_huggingface=True)
    tc = load_code_model(args.model, device=args.device, max_new_tokens=args.max_new_tokens,
                         temperature=args.temperature, top_p=args.top_p, dtype=args.dtype)
    if args.top_k is not None:
        # Same as the top-k SynthID caches: the processor and HF both use it.
        tc.top_k = args.top_k
        tc.gen_kwargs["top_k"] = args.top_k
    watermark = load_watermark(args.algorithm, tc, args.config_path)
    tokenizer = tc.tokenizer
    target = tc.model
    device = target.device
    draft = AutoModelForCausalLM.from_pretrained(
        args.draft_model, dtype=resolve_torch_dtype(args.dtype, device=str(device)), trust_remote_code=True
    ).to(device).eval()
    if draft.get_output_embeddings().weight.shape[0] != target.get_output_embeddings().weight.shape[0]:
        raise SystemExit("Draft and target must have the same vocabulary size (logit width).")

    wm_stepper = WatermarkStepper.for_model(target, tc.gen_kwargs, watermark.logits_processor)
    plain_stepper = WatermarkStepper.for_model(target, tc.gen_kwargs, None)
    draft_pipeline = build_logits_pipeline(draft, tc.gen_kwargs)
    wm_draft = wm_stepper.for_draft(draft, tc.gen_kwargs) if args.draft_watermark else draft_pipeline

    tasks = []
    if partial_path.exists() and not args.force:
        tasks = json.loads(partial_path.read_text())["tasks"]
        print(f"Resuming from {partial_path} ({len(tasks)} task(s) done)")

    meta = {
        "cache_version": CACHE_VERSION,
        "algorithm": args.algorithm,
        "dataset": args.dataset,
        "model": args.model,
        "n_samples": args.n_samples,
        "gen_batch_size": 1,
        "seed": args.seed,
        "max_new_tokens": args.max_new_tokens,
        "config_path": args.config_path,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "dtype": resolve_dtype_name(args.dtype, args.device),
        "prompt_mode": "completion",
        "language": args.language or "",
        "library": args.library or "",
        "completion_editors": list(CACHE_COMPLETION_EDITORS),
        "stop_words": stop_words_for(args.dataset, language=args.language),
        "decoding": "speculative",
        "draft_model": args.draft_model,
        "draft_watermark": bool(args.draft_watermark),
        "sps_scheme": "mse" if args.mse else "mws" if args.draft_watermark else "naive",
        "gamma": args.gamma,
        "baseline_samples": args.baseline_samples,
        "path": str(out_path),
    }

    for i in tqdm(range(dataset.prompt_nums), desc=f"SpS {args.algorithm}", initial=len(tasks)):
        if i < len(tasks):
            continue
        # Per-task seeds keep a resumed run identical to an uninterrupted one.
        torch.manual_seed(args.seed + i)
        generator = torch.Generator(device=device).manual_seed(args.seed + i)
        prompt = dataset.get_prompt(i)
        gen_prompt = format_generation_prompt(tokenizer, prompt, "completion")
        reference = dataset.get_reference(i)
        language = reference.get("language")
        prompt_ids = watermark._encode_prompt(gen_prompt)["input_ids"]
        stopping = build_stopping_criteria(tokenizer, gen_prompt, args.dataset, language=language)

        def finalize(ids: torch.LongTensor) -> str:
            raw = safe_batch_decode(tokenizer, ids, skip_special_tokens=True)[0]
            return finalize_completion(raw, gen_prompt, args.dataset, tokenizer=tokenizer, language=language)

        task = {"task_id": reference.get("task_id", i), "prompt": prompt, "reference": reference,
                "watermarked": [], "unwatermarked": [], "watermarked_key_offsets": [],
                "sps_stats": {"watermarked": [], "unwatermarked": []},
                "baseline_stats": {"watermarked": [], "unwatermarked": []}}
        for s in range(args.n_samples):
            for side, stepper, draft_side in (("watermarked", wm_stepper, wm_draft),
                                              ("unwatermarked", plain_stepper, draft_pipeline)):
                ids, stats = speculative_sample(
                    target, draft, prompt_ids, stepper, draft_side, gamma=args.gamma,
                    max_new_tokens=args.max_new_tokens, stopping_criteria=stopping,
                    eos_token_id=tokenizer.eos_token_id, generator=generator,
                    verify_plain=args.mse and side == "watermarked",
                )
                task[side].append(finalize(ids))
                task["sps_stats"][side].append(stats.as_dict())
                if side == "watermarked":
                    offsets = stepper.key_offsets()
                    if offsets:
                        task["watermarked_key_offsets"].extend(offsets)

            if s < args.baseline_samples:
                with watermark_code_stopping(watermark, gen_prompt, args.dataset, language=language):
                    for side, generate in (
                        ("watermarked", watermark.generate_watermarked_batch),
                        ("unwatermarked", watermark.generate_unwatermarked_batch),
                    ):
                        texts, seconds = _timed(lambda: generate(gen_prompt, 1))
                        task["baseline_stats"][side].append({
                            "seconds": seconds,
                            "new_tokens": _new_tokens(tokenizer, texts[0], prompt_ids.shape[1]),
                        })
        if not task["watermarked_key_offsets"]:
            del task["watermarked_key_offsets"]  # EXPEdit/KGW detectors do not need it
        tasks.append(task)
        save_generations(partial_path, {"meta": meta, "tasks": tasks})

    meta["created_at"] = datetime.now(timezone.utc).isoformat()
    save_generations(out_path, {"meta": meta, "tasks": tasks})
    if partial_path.exists():
        partial_path.unlink()
    print(f"Wrote {out_path}")
    return out_path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="RQ4: watermarked speculative sampling (batch size 1).")
    p.add_argument("--algorithm", required=True, choices=SPS_ALGORITHMS)
    p.add_argument("--dataset", required=True)
    p.add_argument("--language", default=None)
    p.add_argument("--library", default=None)
    p.add_argument("--max_samples", type=int, default=164)
    p.add_argument("--model", default="bigcode/starcoder2-7b", help="Target model.")
    p.add_argument("--draft_model", default="bigcode/starcoder2-3b")
    p.add_argument("--gamma", type=int, default=4, help="Draft tokens per target call.")
    p.add_argument("--draft_watermark", action="store_true",
                   help="Watermark the draft with the target's code (watermarked samples only).")
    p.add_argument("--mse", action="store_true",
                   help="Maintain sampling efficiency: watermarked draft, verified against the "
                        "unwatermarked target and draft (implies --draft_watermark).")
    p.add_argument("--n_samples", type=int, default=5)
    p.add_argument("--baseline_samples", type=int, default=1,
                   help="Samples per task also timed with plain batch-1 decoding.")
    p.add_argument("--max_new_tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top_p", type=float, default=None, help="Default: as in the existing caches.")
    p.add_argument("--top_k", type=int, default=None, help="Default: 40 for SynthID, else HF's default.")
    p.add_argument("--config_path", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--device", default=None)
    p.add_argument("--output_dir", default="outputs/generations_sps")
    p.add_argument("--force", action="store_true", help="Regenerate even if the cache exists.")
    return p


def main(argv: Optional[list] = None) -> None:
    run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
