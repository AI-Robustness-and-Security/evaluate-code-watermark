"""Compare GoF detection (outputs/gof) with native detection (outputs/detectability).

For every GoF result JSON, finds the native result for the same algorithm,
setting and attack, and writes one row per detector with AUROC and TPR at
FPR <= 1% / 5% (percent).

Usage (from the repo root):
  python scripts/summarize_gof.py
  python scripts/summarize_gof.py --gof_dir outputs/gof --out outputs/gof/summary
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

ATTACK_ORDER = ["none", "whitespace", "identifier_rename", "dead_code"]
ALG_ORDER = ["SynthID", "Unbiased", "EXPEdit"]


def native_metrics(gof: dict, native_dir: Path) -> dict:
    mode = "clean" if gof["attack"] == "none" else "robustness"
    slug = dataset_filename_slug(gof["dataset"], language=gof.get("language"), library=gof.get("library"))
    suffix = sampling_filename_suffix(gof.get("temperature"), gof.get("top_p"))
    neg = "_vshuman" if gof.get("negatives") == "human" else ""
    stem = f"{gof['algorithm']}_{slug}_{model_slug(gof['model'])}_{gof['attack']}_native{neg}"
    out = {}
    for fpr in ("0.01", "0.05"):
        path = native_dir / mode / f"{stem}_target_fpr{fpr}{suffix}.json"
        if path.exists():
            out[fpr] = json.loads(path.read_text())["metrics"]
    return out


def pct(x) -> str:
    return "N/A" if x is None else f"{100 * float(x):.1f}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gof_dir", default=str(ROOT / "outputs/gof"))
    p.add_argument("--native_dir", default=str(ROOT / "outputs/detectability"))
    p.add_argument("--out", default=str(ROOT / "outputs/gof/summary"), help="Writes <out>.csv and <out>.md")
    args = p.parse_args()

    rows = []
    for path in sorted(Path(args.gof_dir).glob("*/*.json")):
        gof = json.loads(path.read_text())
        if gof.get("detector") != "gof":
            continue
        setting = f"{model_slug(gof['model'])} / {dataset_filename_slug(gof['dataset'], language=gof.get('language'), library=gof.get('library'))} / T={gof['temperature']:g}"
        if gof.get("unbiased_context") == "prompt":
            setting += " / prompt context"
        if gof.get("negatives") == "human":
            setting += " / vs human"
        base = {"setting": setting, "algorithm": gof["algorithm"], "attack": gof["attack"]}
        native = native_metrics(gof, Path(args.native_dir))
        if native:
            m1, m5 = native.get("0.01", {}), native.get("0.05", {})
            rows.append({**base, "detector": "native", "auroc": m1.get("roc_auc", m5.get("roc_auc")),
                         "tpr1": m1.get("TPR"), "tpr5": m5.get("TPR")})
        for test, res in gof["tests"].items():
            m1 = res["metrics"].get("target_fpr0.01", {})
            m5 = res["metrics"].get("target_fpr0.05", {})
            rows.append({**base, "detector": f"gof-{test}", "auroc": m1.get("roc_auc", m5.get("roc_auc")),
                         "tpr1": m1.get("TPR"), "tpr5": m5.get("TPR"), "n_scored": res["n_scored"]})

    if not rows:
        raise SystemExit(f"No GoF results under {args.gof_dir}")

    def order(r):
        alg = ALG_ORDER.index(r["algorithm"]) if r["algorithm"] in ALG_ORDER else 99
        att = ATTACK_ORDER.index(r["attack"]) if r["attack"] in ATTACK_ORDER else 99
        return (r["setting"], alg, att, r["detector"] != "native", r["detector"])

    rows.sort(key=order)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["setting", "algorithm", "attack", "detector", "auroc", "tpr1", "tpr5", "n_scored"]
    with open(out.with_suffix(".csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    lines = []
    for setting in dict.fromkeys(r["setting"] for r in rows):
        lines += [f"### {setting}", "",
                  "Cells are AUROC / TPR@FPR≤1% / TPR@FPR≤5% (%). Best AUROC per method and attack in bold.", ""]
        detectors = list(dict.fromkeys(r["detector"] for r in rows if r["setting"] == setting))
        lines.append("| Method | Attack | " + " | ".join(detectors) + " |")
        lines.append("|---|---|" + "---|" * len(detectors))
        groups = dict.fromkeys((r["algorithm"], r["attack"]) for r in rows if r["setting"] == setting)
        for alg, attack in groups:
            cells = {r["detector"]: r for r in rows
                     if r["setting"] == setting and r["algorithm"] == alg and r["attack"] == attack}
            best = max((c["auroc"] for c in cells.values() if c["auroc"] is not None), default=None)
            row = []
            for d in detectors:
                c = cells.get(d)
                if c is None:
                    row.append("")
                    continue
                auroc = pct(c["auroc"])
                if best is not None and c["auroc"] == best:
                    auroc = f"**{auroc}**"
                row.append(f"{auroc} / {pct(c['tpr1'])} / {pct(c['tpr5'])}")
            lines.append(f"| {alg} | {attack} | " + " | ".join(row) + " |")
        lines.append("")
    out.with_suffix(".md").write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"Wrote {out.with_suffix('.csv')} and {out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
