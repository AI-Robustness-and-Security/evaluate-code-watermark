"""RQ4 table: speculative sampling with watermarks.

For every SpS cache (experiments/run_speculative.py) reports, separately for the
watermarked and unwatermarked samples:

  acceptance      accepted draft tokens / proposed draft tokens
  tok/call        new tokens per target forward pass
  ms/tok          wall-clock per new token with SpS and with plain batch-1 decoding
  speedup         plain ms/tok divided by SpS ms/tok

plus Pass@1 and AUROC of the SpS samples next to the standard-decoding results
of the same model, benchmark and temperature (outputs/quality, outputs/detectability).

Usage (from the repo root):
  python scripts/summarize_speculative.py
  python scripts/summarize_speculative.py --gen_dir outputs/generations_sps/g4 --eval_dir outputs/sps/g4
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.generation_cache import dataset_filename_slug, model_slug, sampling_filename_suffix  # noqa: E402

ALG_ORDER = ["KGW", "SWEET", "SynthID", "Unbiased", "EXPEdit"]


def _ratio(num, den):
    return num / den if den else None


def speed(stats: list) -> dict:
    proposed = sum(s["proposed"] for s in stats)
    tokens = sum(s["new_tokens"] for s in stats)
    return {
        "acceptance": _ratio(sum(s["accepted"] for s in stats), proposed),
        "tok_per_call": _ratio(tokens, sum(s["target_calls"] for s in stats)),
        "ms_per_tok": _ratio(1000 * sum(s["seconds"] for s in stats), tokens),
    }


def plain_ms(stats: list):
    return _ratio(1000 * sum(s["seconds"] for s in stats), sum(s["new_tokens"] for s in stats))


def read_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def quality_pass1(directory: Path, stem: str, n: int, suffix: str):
    q = read_json(directory / f"{stem}_n{n}_pass{suffix}.json")
    return None if q is None else (q["watermarked"]["pass@1"], q["unwatermarked"]["pass@1"])


def detect_auroc(directory: Path, stem: str, suffix: str):
    d = read_json(directory / f"{stem}_none_native_target_fpr0.01{suffix}.json")
    return None if d is None else d["metrics"].get("roc_auc")


def fmt(x, digits=2, pct=False):
    if x is None:
        return "N/A"
    return f"{100 * x:.1f}" if pct else f"{x:.{digits}f}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gen_dir", default=str(ROOT / "outputs/generations_sps/g4"))
    p.add_argument("--eval_dir", default=str(ROOT / "outputs/sps/g4"))
    p.add_argument("--standard_quality_dir", default=str(ROOT / "outputs/quality"))
    p.add_argument("--standard_detect_dir", default=str(ROOT / "outputs/detectability/clean"))
    p.add_argument("--standard_n_samples", type=int, default=20)
    p.add_argument("--out", default=None, help="Default: <eval_dir>/summary (writes .csv and .md)")
    args = p.parse_args()
    eval_dir = Path(args.eval_dir)

    rows = []
    for path in sorted(Path(args.gen_dir).glob("*.json")):
        cache = json.loads(path.read_text())
        meta = cache.get("meta") or {}
        if meta.get("decoding") != "speculative":
            continue
        slug = dataset_filename_slug(meta["dataset"], language=meta.get("language"), library=meta.get("library"))
        suffix = sampling_filename_suffix(meta.get("temperature"), meta.get("top_p"))
        stem = f"{meta['algorithm']}_{slug}_{model_slug(meta['model'])}"
        tasks = cache["tasks"]
        row = {"algorithm": meta["algorithm"], "benchmark": slug, "gamma": meta["gamma"],
               "draft": "watermarked" if meta.get("draft_watermark") else "plain",
               "scheme": meta.get("sps_scheme") or ("mws" if meta.get("draft_watermark") else "naive"),
               "temperature": meta["temperature"], "n_tasks": len(tasks)}
        for side, tag in (("watermarked", "wm"), ("unwatermarked", "unwm")):
            sps = speed([s for t in tasks for s in t["sps_stats"][side]])
            base = plain_ms([s for t in tasks for s in t["baseline_stats"][side]])
            row[f"acc_{tag}"] = sps["acceptance"]
            row[f"tokcall_{tag}"] = sps["tok_per_call"]
            row[f"ms_sps_{tag}"] = sps["ms_per_tok"]
            row[f"ms_plain_{tag}"] = base
            row[f"speedup_{tag}"] = _ratio(base, sps["ms_per_tok"]) if base and sps["ms_per_tok"] else None
        sps_q = quality_pass1(eval_dir / "quality", stem, meta["n_samples"], suffix)
        std_q = quality_pass1(Path(args.standard_quality_dir), stem, args.standard_n_samples, suffix)
        row["pass1_sps"] = sps_q[0] if sps_q else None
        row["pass1_std"] = std_q[0] if std_q else None
        row["auroc_sps"] = detect_auroc(eval_dir / "detectability" / "clean", stem, suffix)
        row["auroc_std"] = detect_auroc(Path(args.standard_detect_dir), stem, suffix)
        rows.append(row)

    if not rows:
        raise SystemExit(f"No speculative caches under {args.gen_dir}")
    rows.sort(key=lambda r: (r["benchmark"], ALG_ORDER.index(r["algorithm"]) if r["algorithm"] in ALG_ORDER else 99))

    out = Path(args.out) if args.out else eval_dir / "summary"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out.with_suffix(".csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "Speculative sampling (Leviathan et al., 2023) with watermarks. "
        "Acceptance = accepted / proposed draft tokens; speedup = plain batch-1 ms/token / SpS ms/token. "
        "Pass@1 and AUROC (%) of the SpS samples vs standard decoding of the same setting. "
        "Scheme for the watermarked samples: naive = plain draft; mws = draft watermarked with the "
        "target's code, verified against the watermarked models; mse = same draft, verified against "
        "the unwatermarked models (Hu & Huang, 2024).",
        "",
        "| Benchmark | Method | Scheme | Acceptance wm / unwm | Tok per call wm / unwm | Speedup wm / unwm "
        "| Pass@1 SpS / std | AUROC SpS / std |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['benchmark']} | {r['algorithm']} | {r['scheme']} "
            f"| {fmt(r['acc_wm'])} / {fmt(r['acc_unwm'])} "
            f"| {fmt(r['tokcall_wm'])} / {fmt(r['tokcall_unwm'])} "
            f"| {fmt(r['speedup_wm'])}x / {fmt(r['speedup_unwm'])}x "
            f"| {fmt(r['pass1_sps'], pct=True)} / {fmt(r['pass1_std'], pct=True)} "
            f"| {fmt(r['auroc_sps'], pct=True)} / {fmt(r['auroc_std'], pct=True)} |"
        )
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"Wrote {out.with_suffix('.csv')} and {out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
