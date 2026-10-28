"""Re-run every clean native detection result against human-written code.

For each native result in outputs/detectability/clean/ (unwatermarked negatives),
reruns experiments.run_detectability on the same generation cache, sample index
and sampling settings with ``--negatives human``. The human class is the dataset's
reference solution per task (see evaluation/tools/human_reference.py). Outputs go
next to the originals with a ``_vshuman`` tag; nothing existing is overwritten.

Detection runs once per cache, at the first target FPR. The other FPR files only
differ in the threshold, so they are written from the saved scores.

Never generates: a job whose cache file is missing is reported and skipped.

Usage (from the repo root):
  python scripts/run_clean_vs_human.py --list                  # show the jobs
  python scripts/run_clean_vs_human.py                         # run everything missing
  python scripts/run_clean_vs_human.py --algorithms KGW SWEET SynthID Unbiased
  python scripts/run_clean_vs_human.py --algorithms EXPEdit    # slow; run last
  python scripts/run_clean_vs_human.py --models Qwen2.5-Coder-7B --temperatures 1.0
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.run_detectability import (  # noqa: E402
    compute_detectability_metrics,
    detectability_json_filename,
    resolve_reverse,
)

CLEAN_DIR = ROOT / "outputs" / "detectability" / "clean"
CACHE_FALLBACK_DIRS = [ROOT / "outputs" / "generations", ROOT / "outputs" / "generations_topk_perkey"]
ALGORITHM_ORDER = ["KGW", "SWEET", "SynthID", "Unbiased", "PF", "EXPEdit"]


def resolve_cache(path_str: str) -> Path | None:
    """The cache the clean run used; caches moved out of generations_T* are found by name."""
    path = Path(path_str)
    if not path.is_absolute():
        path = ROOT / path
    if path.is_file():
        return path
    for folder in CACHE_FALLBACK_DIRS:
        candidate = folder / path.name
        if candidate.is_file():
            return candidate
    return None


def job_args(meta: dict, n_tasks: int, cache: Path, clean: dict, target_fpr: float) -> Namespace:
    """Arguments of run_detectability for the human-negative rerun of one clean result."""
    return Namespace(
        algorithm=meta["algorithm"],
        dataset=meta["dataset"],
        model=meta["model"],
        n_samples=int(meta.get("n_samples", 20)),
        max_samples=n_tasks,
        generations_path=str(cache),
        temperature=0.2 if meta.get("temperature") is None else float(meta["temperature"]),
        top_p=0.95 if meta.get("top_p") is None else float(meta["top_p"]),
        language=meta.get("language") or None,
        library=meta.get("library") or None,
        prompt_mode=meta.get("prompt_mode") or "completion",
        detect_sample_index=int(clean.get("detect_sample_index") or 0),
        attack="none",
        detector="native",
        gof_test="kuiper",
        rule="target_fpr",
        target_fpr=target_fpr,
        threshold_mode="dynamic",
        negatives="human",
        reverse="auto",
    )


def command(a: Namespace) -> list[str]:
    cmd = [
        sys.executable, "-m", "experiments.run_detectability",
        "--algorithm", a.algorithm, "--dataset", a.dataset, "--model", a.model,
        "--n_samples", str(a.n_samples), "--max_samples", str(a.max_samples),
        "--generations_path", a.generations_path,
        "--temperature", str(a.temperature), "--top_p", str(a.top_p),
        "--attack", "none", "--detector", "native",
        "--detect_sample_index", str(a.detect_sample_index),
        "--rule", "target_fpr", "--target_fpr", str(a.target_fpr),
        "--negatives", "human",
        "--from_huggingface", "--reuse_generations",
    ]
    if a.language:
        cmd += ["--language", a.language]
    if a.library:
        cmd += ["--library", a.library]
    if a.prompt_mode != "completion":
        cmd += ["--prompt_mode", a.prompt_mode]
    return cmd


def derive_other_fpr(source: Path, a: Namespace, target_fpr: float) -> Path:
    """Write the same run at another target FPR from its saved scores."""
    payload = json.loads(source.read_text())
    b = Namespace(**{**vars(a), "target_fpr": target_fpr})
    reverse = resolve_reverse(b.algorithm, b.detector, b.reverse)
    payload["metrics"] = compute_detectability_metrics(
        b, payload["wm_scores"], payload["unwm_scores"], None, reverse
    )
    payload["notes"] += f" Metrics at target_fpr={target_fpr:g} derived from the scores of {source.name}."
    out = CLEAN_DIR / detectability_json_filename(b, payload["metrics"])
    out.write_text(json.dumps(payload, indent=2))
    return out


def collect_jobs(args) -> tuple[dict, list]:
    jobs, missing = {}, []
    for path in sorted(CLEAN_DIR.glob("*.json")):
        if "_vshuman" in path.name:
            continue
        clean = json.loads(path.read_text())
        if clean.get("detector") != "native" or clean.get("attack") != "none":
            continue
        if clean.get("negatives", "unwatermarked") != "unwatermarked":
            continue
        cache = resolve_cache(clean.get("generations_path", ""))
        if cache is None:
            missing.append((path.name, clean.get("generations_path")))
            continue
        # The same cache is reached through generations_T*/ symlinks and directly.
        key = str(cache.resolve())
        if key not in jobs:
            data = json.loads(cache.read_text())
            jobs[key] = {"meta": data["meta"], "n_tasks": len(data["tasks"]), "cache": cache,
                         "clean": clean, "fprs": set()}
        fpr = (clean.get("metrics") or {}).get("target_fpr")
        if fpr is not None:
            jobs[key]["fprs"].add(float(fpr))

    def keep(job):
        meta = job["meta"]
        temp = 0.2 if meta.get("temperature") is None else float(meta["temperature"])
        return (
            (not args.algorithms or meta["algorithm"] in args.algorithms)
            and (not args.models or meta["model"].split("/")[-1] in args.models)
            and (not args.temperatures or any(abs(temp - t) < 1e-9 for t in args.temperatures))
        )

    selected = [j for j in jobs.values() if keep(j)]
    selected.sort(key=lambda j: (ALGORITHM_ORDER.index(j["meta"]["algorithm"])
                                 if j["meta"]["algorithm"] in ALGORITHM_ORDER else 99, str(j["cache"])))
    return selected, missing


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--algorithms", nargs="+", default=None)
    p.add_argument("--models", nargs="+", default=None, help="Model slugs, e.g. starcoder2-7b Qwen2.5-Coder-7B")
    p.add_argument("--temperatures", nargs="+", type=float, default=None)
    p.add_argument("--list", action="store_true", help="Print the jobs and exit.")
    p.add_argument("--no_skip_existing", action="store_true", help="Rerun even if the _vshuman files exist.")
    p.add_argument("--log_dir", default=str(ROOT / "outputs" / "logs" / "clean_vs_human"))
    args = p.parse_args()

    jobs, missing = collect_jobs(args)
    for name, gp in missing:
        print(f"skip {name}: cache not found ({gp})")
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    todo = []
    for job in jobs:
        fprs = sorted(job["fprs"]) or [0.01]
        first = job_args(job["meta"], job["n_tasks"], job["cache"], job["clean"], fprs[0])
        outputs = {f: CLEAN_DIR / detectability_json_filename(Namespace(**{**vars(first), "target_fpr": f}), {})
                   for f in fprs}
        done = all(o.exists() for o in outputs.values())
        if done and not args.no_skip_existing:
            continue
        todo.append((job, first, fprs, outputs))

    print(f"{len(todo)} cache(s) to run, {len(jobs) - len(todo)} already done.")
    if args.list:
        for job, first, fprs, _ in todo:
            print(f"  {first.algorithm:8s} {Path(first.generations_path).name}  fprs={fprs}")
        return

    failed = 0
    for n, (job, first, fprs, outputs) in enumerate(todo, 1):
        log = log_dir / f"{Path(first.generations_path).stem}_vshuman.log"
        print(f"[{n}/{len(todo)}] {first.algorithm} {Path(first.generations_path).name}  (log: {log})", flush=True)
        with open(log, "a") as f:
            result = subprocess.run(command(first), cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        source = outputs[fprs[0]]
        if result.returncode != 0 or not source.exists():
            failed += 1
            print(f"  FAILED (exit {result.returncode}); see {log}")
            continue
        for fpr in fprs[1:]:
            print(f"  derived {derive_other_fpr(source, first, fpr).name}")
    print(f"Done. {failed} failure(s).")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
