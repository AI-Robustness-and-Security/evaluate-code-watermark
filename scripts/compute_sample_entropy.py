"""Per-sample entropy budget of watermarked completions (information-ceiling analysis).

For every task of a generation cache, re-runs the target model once on prompt +
watermarked completion (sample --detect_sample_index, the one detection scores)
and records the entropy of the distribution the watermark reweighted at each
completion token: the same sampling warpers as generation (temperature, top-p,
SynthID's top-k), or for one-hot watermarks (EXPEdit, Unbiased-delta) their own
internal warpers (``WatermarkStepper.plain_scores``). The sum over tokens is the
sample's entropy budget, an upper bound on how much watermark signal it can carry.

Never generates; writes outputs/entropy/<cache stem>_entropy_s<i>.json. Caches
of the same model share one model load.

Usage (from the repo root):
  python scripts/compute_sample_entropy.py --generations_paths outputs/generations/Unbiased_humaneval_starcoder2-7b_n20_T1.json
  python scripts/compute_sample_entropy.py --generations_paths outputs/generations_topk_perkey/SynthID_*_T1_*perkey.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.tools.code_completion import format_generation_prompt  # noqa: E402
from experiments.common import chdir_project_root, load_code_model, load_watermark  # noqa: E402
from utils.transformers_config import TransformersConfig  # noqa: E402
from watermark.speculative.stepper import WatermarkStepper  # noqa: E402


def output_path(cache: Path, out_dir: Path, index: int) -> Path:
    return out_dir / f"{cache.stem}_entropy_s{index}.json"


def sampling_config(base: TransformersConfig, meta: dict, algorithm: str) -> TransformersConfig:
    """The cache's sampling settings on the already loaded model."""
    gen_kwargs = dict(base.gen_kwargs)
    gen_kwargs["temperature"] = 0.2 if meta.get("temperature") is None else float(meta["temperature"])
    gen_kwargs["top_p"] = 0.95 if meta.get("top_p") is None else float(meta["top_p"])
    if algorithm == "SynthID":
        # The SynthID caches ran top-k 40 without a nucleus filter; the tournament
        # reweights that top-k distribution.
        top_k = json.loads((ROOT / "config" / "SynthID.json").read_text()).get("top_k", 0)
        if top_k:
            gen_kwargs["top_k"] = int(top_k)
    return TransformersConfig(model=base.model, tokenizer=base.tokenizer, vocab_size=base.vocab_size,
                              device=base.device, **gen_kwargs)


@torch.no_grad()
def token_entropies(model, stepper: WatermarkStepper, prompt_ids: list, completion_ids: list) -> list:
    ids = torch.tensor([prompt_ids + completion_ids], device=model.device)
    logits = model(input_ids=ids, use_cache=False).logits[0].float()
    out = []
    for pos in range(len(prompt_ids), ids.shape[1]):
        scores = stepper.plain_scores(ids[:, :pos], logits[pos - 1][None])
        logp = torch.log_softmax(scores, dim=-1)[0]
        p = logp.exp()
        out.append(float(-(p[p > 0] * logp[p > 0]).sum()))
    return out


def run_cache(cache: Path, base: TransformersConfig, args) -> Path:
    data = json.loads(cache.read_text())
    meta = data["meta"]
    algorithm = meta["algorithm"]
    tc = sampling_config(base, meta, algorithm)
    watermark = load_watermark(algorithm, tc, meta.get("config_path"))
    stepper = WatermarkStepper.for_model(base.model, tc.gen_kwargs, watermark.logits_processor)
    tokenizer = base.tokenizer
    prompt_mode = meta.get("prompt_mode") or "completion"
    records = []
    started = time.time()
    tasks = data["tasks"][: args.max_tasks] if args.max_tasks else data["tasks"]
    for task in tqdm(tasks, desc=f"entropy {cache.stem}"):
        texts = task.get("watermarked") or []
        if len(texts) <= args.detect_sample_index or not texts[args.detect_sample_index]:
            continue
        gen_prompt = format_generation_prompt(tokenizer, task["prompt"], prompt_mode)
        prompt_ids = tokenizer(gen_prompt, add_special_tokens=True)["input_ids"]
        completion_ids = tokenizer(texts[args.detect_sample_index], add_special_tokens=False)["input_ids"]
        if not completion_ids:
            continue
        h = token_entropies(base.model, stepper, prompt_ids, completion_ids)
        records.append({
            "task_id": task.get("task_id"),
            "n_tokens": len(h),
            "entropy_sum": sum(h),
            "entropy_mean": sum(h) / len(h),
            "n_high_entropy": sum(1 for x in h if x > args.high_entropy),
        })
    payload = {
        "algorithm": algorithm,
        "model": meta["model"],
        "dataset": meta["dataset"],
        "language": meta.get("language") or "",
        "library": meta.get("library") or "",
        "temperature": tc.gen_kwargs["temperature"],
        "top_p": tc.gen_kwargs["top_p"],
        "top_k": tc.gen_kwargs.get("top_k"),
        "generations_path": str(cache),
        "detect_sample_index": args.detect_sample_index,
        "side": "watermarked",
        "unit": "nats",
        "high_entropy_threshold": args.high_entropy,
        "seconds": round(time.time() - started, 1),
        "records": records,
    }
    out = output_path(cache, Path(args.output_dir), args.detect_sample_index)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(f"Wrote {out} ({len(records)} tasks)")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--generations_paths", nargs="+", required=True)
    p.add_argument("--detect_sample_index", type=int, default=0)
    p.add_argument("--output_dir", default="outputs/entropy")
    p.add_argument("--high_entropy", type=float, default=1.0, help="Token entropy (nats) counted as high.")
    p.add_argument("--skip_existing", action="store_true")
    p.add_argument("--max_tasks", type=int, default=None, help="Only the first N tasks (smoke tests).")
    p.add_argument("--device", default=None)
    p.add_argument("--dtype", default="bfloat16")
    args = p.parse_args()
    chdir_project_root()

    by_model = defaultdict(list)
    for path in args.generations_paths:
        cache = Path(path)
        if args.skip_existing and output_path(cache, Path(args.output_dir), args.detect_sample_index).exists():
            print(f"skip (exists): {cache.name}")
            continue
        by_model[json.loads(cache.read_text())["meta"]["model"]].append(cache)
    for model_name, caches in by_model.items():
        base = load_code_model(model_name, device=args.device, dtype=args.dtype)
        for cache in caches:
            run_cache(cache, base, args)
        del base
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
