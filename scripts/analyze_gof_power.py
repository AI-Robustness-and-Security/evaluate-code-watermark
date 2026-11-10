"""Calibration, confidence intervals and information ceiling for GoF vs native detection.

Reads existing results only (never runs a detector) and writes four reports to
<out_dir>/ (default outputs/gof/analysis/), each as .csv and .md:

  calibration    Null check: on the negative class (human reference solutions or
                 unwatermarked completions) a calibrated p-value is <= a for a
                 fraction a of texts. Rates at a = 0.1%, 1%, 5% plus a KS test
                 against Uniform(0, 1), per method, test, attack and temperature.
                 EXPEdit's score is the best of its key shifts, so its p-values are
                 Bonferroni-adjusted (x number of shifts) first.
  auroc_ci       AUROC per detector (native, fisher, hc, kuiper), mean over settings,
                 with a 95% bootstrap interval (tasks resampled within each setting)
                 and the paired difference pivot sum - native.
  ceiling        AUROC and TPR at FPR <= 1% of the watermarked samples, binned by
                 their entropy budget (outputs/entropy, scripts/compute_sample_entropy.py).
                 If every detector rises and falls with entropy in the same way, the
                 remaining gap is missing information rather than aggregation.
  by_temperature Mean AUROC / TPR@1% over settings per method, detector and temperature
                 (from outputs/gof/summary.csv).

Native per-task scores need the ``pair_task_ids`` field that run_detectability
writes; rerun the clean native detections (scripts/run_clean_vs_human.py
--no_skip_existing) if a report says it is missing.

Usage (from the repo root):
  python scripts/analyze_gof_power.py
  python scripts/analyze_gof_power.py --negatives unwatermarked --n_boot 1000
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import kstest, rankdata

ROOT = Path(__file__).resolve().parents[1]
GOF_TESTS = ("fisher", "hc", "kuiper")
DETECTORS = ("native", "fisher", "hc", "kuiper")
METHODS = ("SynthID", "Unbiased", "EXPEdit")
ATTACKS = ("none", "whitespace", "identifier_rename", "dead_code")
EXPEDIT_SHIFTS = 100


def _temp(value) -> float:
    return 0.2 if value is None else round(float(value), 2)


def _key(algorithm: str, generations_path: str) -> tuple:
    return algorithm, Path(generations_path).name


def load_gof(gof_dir: Path, negatives: str) -> list:
    """GoF result files for the chosen negatives (completion context only)."""
    out = []
    for path in sorted(gof_dir.glob("*/*.json")):
        d = json.loads(path.read_text())
        if d.get("detector") != "gof" or d.get("unbiased_context") == "prompt":
            continue
        if (d.get("negatives") or "unwatermarked") != negatives:
            continue
        out.append(d)
    return out


def load_native(detect_dir: Path, negatives: str) -> dict:
    """Clean native results with per-pair task ids, keyed by (algorithm, cache name)."""
    out, missing = {}, 0
    for path in sorted(detect_dir.glob("*_none_native*target_fpr0.01*.json")):
        if ("_vshuman" in path.name) != (negatives == "human"):
            continue
        d = json.loads(path.read_text())
        if d.get("algorithm") not in METHODS:
            continue
        if not d.get("pair_task_ids"):
            missing += 1
            continue
        sign = -1.0 if d.get("lower_score_is_watermarked") else 1.0
        out[_key(d["algorithm"], d["generations_path"])] = {
            tid: (sign * w, sign * u) for tid, w, u in zip(d["pair_task_ids"], d["wm_scores"], d["unwm_scores"])
        }
    return out, missing


def load_entropy(entropy_dir: Path) -> dict:
    out = {}
    for path in sorted(entropy_dir.glob("*_entropy_s*.json")):
        d = json.loads(path.read_text())
        out[_key(d["algorithm"], d["generations_path"])] = {r["task_id"]: r for r in d["records"]}
    return out


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Mann-Whitney AUROC, higher score = watermarked."""
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    ranks = rankdata(np.concatenate([pos, neg]))
    return (ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def write(rows: list, out: Path, title: str, note: str) -> None:
    if not rows:
        print(f"{title}: nothing to write")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with open(out.with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    def cell(v):
        return f"{v:.4g}" if isinstance(v, float) else str(v)

    lines = [f"# {title}", "", note, "", "| " + " | ".join(fields) + " |", "|" + "---|" * len(fields)]
    lines += ["| " + " | ".join(cell(r[k]) for k in fields) + " |" for r in rows]
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print(f"Wrote {out.with_suffix('.md')} ({len(rows)} rows)")


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------

def calibration(gof: list) -> list:
    pooled = defaultdict(list)
    for d in gof:
        for r in d["records"]:
            for test in GOF_TESTS:
                v = (r.get("unwm_log10p") or {}).get(test)
                if v is not None:
                    pooled[(d["algorithm"], _temp(d.get("temperature")), d["attack"], test, d.get("tail", "exp"))].append(10 ** v)
    rows = []
    for (alg, t, attack, test, tail), ps in sorted(pooled.items(), key=lambda kv: (
            METHODS.index(kv[0][0]), kv[0][1], ATTACKS.index(kv[0][2]), GOF_TESTS.index(kv[0][3]))):
        p = np.clip(np.array(ps), 0.0, 1.0)
        if alg == "EXPEdit":
            p = np.minimum(1.0, EXPEDIT_SHIFTS * p)
        rows.append({"method": alg, "T": t, "attack": attack, "test": test, "tail": tail, "n": len(p),
                     "rate_1e-3": float(np.mean(p <= 1e-3)), "rate_1e-2": float(np.mean(p <= 1e-2)),
                     "rate_5e-2": float(np.mean(p <= 5e-2)), "ks_p": float(kstest(p, "uniform").pvalue)})
    return rows


def _setting_pairs(gof: list, native: dict) -> dict:
    """{(alg, T): {cache name: {task_id: {detector: (wm, neg)}}}} on clean runs."""
    out = defaultdict(lambda: defaultdict(dict))
    for d in gof:
        if d["attack"] != "none":
            continue
        key = _key(d["algorithm"], d["generations_path"])
        t = _temp(d.get("temperature"))
        nat = native.get(key, {})
        for r in d["records"]:
            entry = {}
            for test in GOF_TESTS:
                w, u = (r.get("wm_log10p") or {}).get(test), (r.get("unwm_log10p") or {}).get(test)
                if w is not None and u is not None:
                    entry[test] = (-w, -u)
            if r["task_id"] in nat:
                entry["native"] = nat[r["task_id"]]
            if entry:
                out[(d["algorithm"], t)][key[1]][r["task_id"]] = entry
    return out


def auroc_ci(pairs: dict, n_boot: int, seed: int) -> list:
    rng = np.random.default_rng(seed)
    rows = []
    for (alg, t), settings in sorted(pairs.items(), key=lambda kv: (METHODS.index(kv[0][0]), kv[0][1])):
        dets = [d for d in DETECTORS if all(any(d in e for e in tasks.values()) for tasks in settings.values())]
        # Paired: only tasks scored by every detector available for this method.
        mats = []
        for tasks in settings.values():
            common = [tid for tid, e in tasks.items() if all(d in e for d in dets)]
            if len(common) >= 10:
                mats.append(np.array([[tasks[tid][d] for d in dets] for tid in common]))  # (n, det, 2)
        if not mats:
            continue
        point = np.array([[auc(m[:, j, 0], m[:, j, 1]) for j in range(len(dets))] for m in mats]).mean(0)
        boots = np.empty((n_boot, len(dets)))
        for b in range(n_boot):
            reps = []
            for m in mats:
                idx = rng.integers(0, len(m), len(m))
                reps.append([auc(m[idx, j, 0], m[idx, j, 1]) for j in range(len(dets))])
            boots[b] = np.mean(reps, axis=0)
        row = {"method": alg, "T": t, "n_settings": len(mats), "n_tasks": int(sum(len(m) for m in mats))}
        for j, d in enumerate(dets):
            lo, hi = np.percentile(boots[:, j], [2.5, 97.5])
            row[f"{d}_auroc"] = float(point[j])
            row[f"{d}_ci"] = f"[{lo:.3f}, {hi:.3f}]"
        if "native" in dets and "fisher" in dets:
            diff = boots[:, dets.index("fisher")] - boots[:, dets.index("native")]
            lo, hi = np.percentile(diff, [2.5, 97.5])
            row["fisher_minus_native"] = float(point[dets.index("fisher")] - point[dets.index("native")])
            row["diff_ci"] = f"[{lo:.3f}, {hi:.3f}]"
        else:
            row["fisher_minus_native"] = float("nan")
            row["diff_ci"] = "native per-task scores missing"
        rows.append(row)
    return rows


def ceiling(pairs: dict, entropy: dict, n_bins: int) -> list:
    rows = []
    for (alg, t), settings in sorted(pairs.items(), key=lambda kv: (METHODS.index(kv[0][0]), kv[0][1])):
        samples = []  # (entropy_sum, n_tokens, {detector: (win_rate, detected@1%)})
        for cache, tasks in settings.items():
            ent = entropy.get((alg, cache))
            if not ent:
                continue
            per_det = {}
            for d in DETECTORS:
                scored = {tid: e[d] for tid, e in tasks.items() if d in e}
                if len(scored) < 10:
                    continue
                neg = np.sort(np.array([v[1] for v in scored.values()]))
                k = int(np.floor(0.01 * len(neg)))
                thr = neg[len(neg) - 1 - k] if k < len(neg) else -np.inf
                per_det[d] = {tid: ((np.searchsorted(neg, v[0], side="left")
                                     + np.searchsorted(neg, v[0], side="right")) / 2 / len(neg), float(v[0] > thr))
                              for tid, v in scored.items()}
            for tid, rec in ent.items():
                vals = {d: per_det[d][tid] for d in per_det if tid in per_det[d]}
                if vals:
                    samples.append((rec["entropy_sum"], rec["n_tokens"], vals))
        if len(samples) < n_bins * 10:
            continue
        h = np.array([s[0] for s in samples])
        edges = np.quantile(h, np.linspace(0, 1, n_bins + 1))
        bins = np.clip(np.searchsorted(edges, h, side="right") - 1, 0, n_bins - 1)
        for b in range(n_bins):
            members = [samples[i] for i in np.where(bins == b)[0]]
            row = {"method": alg, "T": t, "bin": b + 1, "entropy_lo": float(edges[b]), "entropy_hi": float(edges[b + 1]),
                   "entropy_median": float(np.median([m[0] for m in members])),
                   "tokens_median": float(np.median([m[1] for m in members])), "n": len(members)}
            for d in DETECTORS:
                vals = [m[2][d] for m in members if d in m[2]]
                row[f"{d}_auroc"] = float(np.mean([v[0] for v in vals])) if vals else float("nan")
                row[f"{d}_tpr1"] = float(np.mean([v[1] for v in vals])) if vals else float("nan")
            rows.append(row)
    return rows


def by_temperature(summary_csv: Path, negatives: str) -> list:
    if not summary_csv.is_file():
        return []
    acc = defaultdict(list)
    with open(summary_csv) as f:
        for r in csv.DictReader(f):
            vs_human = r["setting"].endswith("vs human")
            if vs_human != (negatives == "human") or "prompt context" in r["setting"] or r["attack"] != "none":
                continue
            m = re.search(r"T=([\d.]+)", r["setting"])
            if not m or not r["auroc"]:
                continue
            acc[(r["algorithm"], float(m.group(1)), r["detector"])].append(
                (float(r["auroc"]), float(r["tpr1"]) if r["tpr1"] else np.nan))
    rows = []
    for (alg, t, det), vals in sorted(acc.items(), key=lambda kv: (METHODS.index(kv[0][0]) if kv[0][0] in METHODS else 9,
                                                                   kv[0][1], kv[0][2])):
        a = np.array(vals)
        rows.append({"method": alg, "T": t, "detector": det, "n_settings": len(a),
                     "auroc": float(np.mean(a[:, 0])), "tpr1": float(np.nanmean(a[:, 1]))})
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--negatives", default="human", choices=["human", "unwatermarked"])
    p.add_argument("--gof_dir", default=str(ROOT / "outputs/gof"))
    p.add_argument("--detect_dir", default=str(ROOT / "outputs/detectability/clean"))
    p.add_argument("--entropy_dir", default=str(ROOT / "outputs/entropy"))
    p.add_argument("--out_dir", default=str(ROOT / "outputs/gof/analysis"))
    p.add_argument("--n_boot", type=int, default=500)
    p.add_argument("--n_bins", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    tag = "_vshuman" if args.negatives == "human" else ""
    out = Path(args.out_dir)
    neg_text = "human reference solutions" if args.negatives == "human" else "unwatermarked completions"
    gof = load_gof(Path(args.gof_dir), args.negatives)
    native, missing = load_native(Path(args.detect_dir), args.negatives)
    if missing:
        print(f"{missing} native result(s) lack pair_task_ids and are left out of auroc_ci / ceiling; "
              "rerun them with scripts/run_clean_vs_human.py --no_skip_existing.")
    entropy = load_entropy(Path(args.entropy_dir))

    write(calibration(gof), out / f"calibration{tag}",
          "GoF null calibration",
          f"Negatives: {neg_text}. A calibrated test has rate_a close to a. EXPEdit p-values are "
          f"Bonferroni-adjusted for its {EXPEDIT_SHIFTS} key shifts. 'tail' is the extrapolation used "
          "past the simulated null's 99th percentile (exp = the earlier fit, too light for hc).")
    pairs = _setting_pairs(gof, native)
    write(auroc_ci(pairs, args.n_boot, args.seed), out / f"auroc_ci{tag}",
          "AUROC with bootstrap intervals (clean)",
          f"Negatives: {neg_text}. Mean over settings of per-setting AUROC on tasks scored by every "
          f"detector; 95% intervals from {args.n_boot} bootstrap resamples of tasks within each setting.")
    write(ceiling(pairs, entropy, args.n_bins), out / f"ceiling{tag}",
          "Detection by entropy budget (clean)",
          f"Negatives: {neg_text}. Watermarked samples pooled over settings and split into "
          f"{args.n_bins} equal-count bins of entropy_sum (nats over the completion). Within a setting, "
          "a sample's AUROC contribution is the share of negatives it outscores; bin AUROC is the mean. "
          "TPR uses each setting's empirical 1%-FPR threshold.")
    write(by_temperature(Path(args.gof_dir) / "summary.csv", args.negatives), out / f"by_temperature{tag}",
          "GoF vs native by temperature (clean)", f"Negatives: {neg_text}. Means over settings.")


if __name__ == "__main__":
    main()
