"""Build the paper's displays from outputs/quality and outputs/detectability.

Run from the repository root. Regenerates figures under ``notebooks/figures/``
and optional LaTeX under ``tables/`` (both are gitignored; keep copies for the
paper outside this repo if needed).

Entry points:
  ``plot_grouped_bars`` → ``bar_*_vshuman.pdf``
  ``write_gof_table`` / ``plot_gof_vs_native`` / ``plot_gof_by_temperature`` /
  ``plot_gof_frontier`` → GoF vs native tables and figures
  ``plot_information_ceiling`` → ``information_ceiling_T*_vshuman.pdf``
  ``plot_temperature_lines`` → ``temperature_lines_vshuman.pdf``
  ``load_sps`` / ``write_sps_table`` / ``plot_sps_tradeoff`` → RQ4 SpS
  ``python notebooks/paper_main_results.py appendix`` → regenerate appendix assets

``main()`` writes the Qwen heatmap/radar and the main Qwen table only.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

ROOT = Path.cwd()
if not (ROOT / "outputs").is_dir() and (ROOT.parent / "outputs").is_dir():
    ROOT = ROOT.parent

QUALITY_DIR = ROOT / "outputs" / "quality"
DETECT_DIR = ROOT / "outputs" / "detectability" / "clean"
# Prefer Unbiased results written under the ignore_history=0 output trees when
# present (legacy layout from the ablation). New runs with config/Unbiased.json
# (ignore_history=0 by default) land in outputs/{quality,detectability,gof}/.
UNBIASED_QUALITY_DIR = ROOT / "outputs" / "unbiased_ignore_history0" / "quality"
UNBIASED_DETECT_DIR = ROOT / "outputs" / "unbiased_ignore_history0" / "detectability" / "clean"
GOF_IH0_SUMMARY = ROOT / "outputs" / "gof_ignore_history0" / "summary.csv"
FIG_DIR = ROOT / "notebooks" / "figures"
TABLE_PATH = ROOT / "tables" / "main_qwen_he_mbpp_T0.6.tex"
FIG_DIR.mkdir(parents=True, exist_ok=True)

PRIMARY_MODELS = [
    ("bigcode/starcoder2-7b", "StarCoder2-7B"),
    ("infly/OpenCoder-1.5B-Instruct", "OpenCoder-1.5B"),
    ("Qwen/Qwen2.5-Coder-7B", "Qwen2.5-Coder-7B"),
]
# Main-text bar panels. Qwen is the third model and is omitted here.
BODY_MODELS = PRIMARY_MODELS[:2]
METHODS = ["KGW", "SWEET", "SynthID", "Unbiased", "EXPEdit"]
TEMPS = [0.2, 0.6, 1.0]
HEATMAP_DATASETS = [
    ("humaneval", "", "", "HumanEval"),
    ("mbpp", "", "", "MBPP"),
    ("ds1000", "", "numpy", "DS-1000"),
    ("humanevalpack", "cpp", "", "C++"),
    ("humanevalpack", "java", "", "Java"),
    ("humanevalpack", "js", "", "JS"),
]
COLORS = {
    "KGW": "#D55E00",
    "SWEET": "#E69F00",
    "SynthID": "#0072B2",
    "Unbiased": "#009E73",
    "EXPEdit": "#CC79A7",
}
# Shared paper style (matches ``plot_grouped_bars``): compact panels, large ticks.
# FIG_W is the total figure width for every RQ3 plot. Using the same absolute
# width (not width-per-panel) keeps fonts the same size when LaTeX includes
# each PDF at ``width=\linewidth``.
# PANEL_H is short so each axes is a wide rectangle (like the bar panels),
# not a square. Tweak these constants to restyle every RQ3 figure at once.
PANEL_W = 3          # was 3.05
PANEL_H = 1.8          # figure height; the axes aspect below sets the frame shape was 2.15
FIG_W = PANEL_W * 2
# Axes box height/width. ~0.55 matches the wide bar panels; 1.0 is square.
PANEL_ASPECT = 0.5      # was 0.65
LABEL_SIZE = 14         # x/y axis titles
TITLE_SIZE = 14         # panel titles (e.g. method names)
TICK_SIZE_X = 9         # was 12
TICK_SIZE_Y = 9         # was 14
LEGEND_SIZE = 14         # matches the small T=… legend on the bar charts
LEGEND_HANDLE = 1.6     # line length in the legend
LEGEND_MARKER = 0.7     # marker scale in the legend


def _temp_from_name(name: str) -> float:
    # Suffixes may continue after the temperature tag, e.g. ``_T0.6_p1.json``.
    if "_T0.6" in name:
        return 0.6
    if "_T1" in name or "_T1.0" in name:
        return 1.0
    return 0.2


def _blank(value) -> str:
    if value is None:
        return ""
    return str(value)


def _quality_rows_from_dir(directory: Path) -> list[dict]:
    rows = []
    if not directory.is_dir():
        return rows
    for path in sorted(directory.glob("*_pass*.json")):
        payload = json.loads(path.read_text())
        if "watermarked" not in payload:
            continue
        temperature = payload.get("temperature")
        temperature = float(temperature) if temperature is not None else _temp_from_name(path.name)
        rows.append(
            {
                "algorithm": payload["algorithm"],
                "model": payload["model"],
                "dataset": payload["dataset"],
                "language": _blank(payload.get("language")),
                "library": _blank(payload.get("library")),
                "temperature": round(temperature, 2),
                "pass1": float(payload["watermarked"]["pass@1"]),
                "pass10": float(payload["watermarked"]["pass@10"]),
                "base_pass1": float(payload["unwatermarked"]["pass@1"]),
                "base_pass10": float(payload["unwatermarked"]["pass@10"]),
            }
        )
    return rows


def _detect_rows_from_dir(
    directory: Path, negatives: str, *, fpr: str = "0.01", attack: str = "none"
) -> list[dict]:
    rows = []
    if not directory.is_dir():
        return rows
    needle = f"target_fpr{fpr}"
    for path in sorted(directory.glob(f"*{needle}*.json")):
        if f"target_fpr{fpr}" not in path.name:
            continue
        # Avoid matching 0.01 inside 0.015-style tags; require exact tag fragment.
        if fpr == "0.01" and "target_fpr0.05" in path.name:
            continue
        if ("_vshuman" in path.name) != (negatives == "human"):
            continue
        if attack == "none" and "_none_native_" not in path.name:
            continue
        payload = json.loads(path.read_text())
        metrics = payload.get("metrics") or {}
        if fpr == "0.01" and "roc_auc" not in metrics:
            continue
        if fpr != "0.01" and "TPR" not in metrics:
            continue
        row = {
            "algorithm": payload["algorithm"],
            "model": payload["model"],
            "dataset": payload["dataset"],
            "language": _blank(payload.get("language")),
            "library": _blank(payload.get("library")),
            "temperature": _temp_from_name(path.name),
        }
        if fpr == "0.01":
            row["auroc"] = float(metrics["roc_auc"])
            row["tpr01"] = float(metrics["TPR"])
        else:
            row["tpr05"] = float(metrics["TPR"])
        rows.append(row)
    return rows


def _overlay_algorithm(base: pd.DataFrame, overlay: pd.DataFrame, algorithm: str) -> pd.DataFrame:
    """Replace ``algorithm`` rows in ``base`` with ``overlay`` (same columns)."""
    if overlay.empty:
        return base
    keys = ["algorithm", "model", "dataset", "language", "library", "temperature"]
    kept = base[base["algorithm"] != algorithm] if not base.empty else base
    return pd.concat([kept, overlay], ignore_index=True).drop_duplicates(keys, keep="last")


def load_frames(negatives: str = "unwatermarked") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Quality, clean detectability, and their join.

    ``negatives="human"`` reads the ``_vshuman`` detection files (watermarked code
    against the human reference solutions) instead of the unwatermarked runs.
    Unbiased rows prefer ``outputs/unbiased_ignore_history0/`` when present.
    """
    quality = pd.DataFrame(_quality_rows_from_dir(QUALITY_DIR))
    quality = _overlay_algorithm(
        quality, pd.DataFrame(_quality_rows_from_dir(UNBIASED_QUALITY_DIR)), "Unbiased"
    )

    detect = pd.DataFrame(_detect_rows_from_dir(DETECT_DIR, negatives, fpr="0.01"))
    detect = _overlay_algorithm(
        detect,
        pd.DataFrame(_detect_rows_from_dir(UNBIASED_DETECT_DIR, negatives, fpr="0.01")),
        "Unbiased",
    )

    keys = ["algorithm", "model", "dataset", "language", "library", "temperature"]
    joined = quality.merge(detect, on=keys, how="inner")
    joined["delta_pass1"] = (joined["pass1"] - joined["base_pass1"]) * 100.0
    return quality, detect, joined


def _warn_unmatched(quality: pd.DataFrame, detect: pd.DataFrame, joined: pd.DataFrame) -> None:
    keys = ["algorithm", "model", "dataset", "language", "library", "temperature"]
    q_keys = set(map(tuple, quality[keys].itertuples(index=False, name=None)))
    d_keys = set(map(tuple, detect[keys].itertuples(index=False, name=None)))
    j_keys = set(map(tuple, joined[keys].itertuples(index=False, name=None)))
    only_q = sorted(q_keys - j_keys)
    only_d = sorted(d_keys - j_keys)
    print(f"Matched quality+detect rows: {len(joined)}")
    print(f"Quality without a same-model detect file: {len(only_q)}")
    print(f"Detect without a same-model quality file: {len(only_d)}")
    focus = [
        row
        for row in only_q + only_d
        if row[0] in METHODS and row[2] in {"humaneval", "mbpp"} and row[1] in {m for m, _ in PRIMARY_MODELS}
    ]
    if focus:
        print("Primary HumanEval/MBPP rows left unmatched (not plotted):")
        for row in focus:
            print(" ", row)


def plot_grouped_bars(
    joined: pd.DataFrame,
    panels: list[tuple[str, str, str, str]],
    outfile: Path,
) -> None:
    """Grouped bars for the same runs as the tradeoff lines.

    Columns are models. The top row is AUROC in percent (ticks at 50, 70, 90)
    and the bottom row is raw ΔPass@1, labeled without a unit so the caption
    can define it. Panels are small and the tick labels are large. Bar color
    is temperature: light blue 0.2, light orange 0.6, red 1.0. Writes
    ``bar_*.pdf`` and does not replace the line plots.
    """
    labels_by_id = dict(BODY_MODELS)
    n_panels = len(panels)
    fig, axes = plt.subplots(
        2,
        n_panels,
        figsize=(PANEL_W * n_panels, 3.5),
        sharex=True,
        sharey="row",
        squeeze=False,
    )
    # Light blue, light orange, red. Black edges match the reference bar style.
    bar_colors = {0.2: "#8ECAE6", 0.6: "#F4A261", 1.0: "#E63946"}
    x = np.arange(len(METHODS))
    width = 0.24
    offsets = (np.arange(len(TEMPS)) - (len(TEMPS) - 1) / 2.0) * width
    metrics = (
        ("auroc", "AUROC (%)"),
        ("delta_pass1", r"$\Delta$Pass@1"),
    )
    # Below-chance AUROC happens against human negatives; widen the axis only then.
    shown = joined[joined.apply(lambda r: (r["model"], r["dataset"], r["language"], r["library"]) in panels, axis=1)]
    low_auroc = not shown.empty and shown["auroc"].min() * 100.0 < 45
    auroc_ylim, auroc_ticks = ((25, 95), [30, 50, 70, 90]) if low_auroc else ((45, 95), [50, 70, 90])
    for col, (model_id, dataset, language, library) in enumerate(panels):
        panel = joined[
            (joined["model"] == model_id)
            & (joined["dataset"] == dataset)
            & (joined["language"] == language)
            & (joined["library"] == library)
        ]
        for row, (metric, ylabel) in enumerate(metrics):
            ax = axes[row, col]
            for offset, temperature in zip(offsets, TEMPS):
                values = []
                for method in METHODS:
                    rows = panel[
                        (panel["algorithm"] == method)
                        & (panel["temperature"] == temperature)
                    ]
                    value = float(rows.iloc[0][metric]) if not rows.empty else np.nan
                    if metric == "auroc" and value == value:
                        value *= 100.0
                    values.append(value)
                ax.bar(
                    x + offset,
                    values,
                    width=width * 0.92,
                    color=bar_colors[temperature],
                    edgecolor="black",
                    linewidth=1.15,
                    label=f"T={temperature:g}",
                    zorder=2,
                )
            if metric == "auroc":
                ax.axhline(50.0, color="#666666", linewidth=0.8, linestyle="--", zorder=1)
                ax.set_ylim(*auroc_ylim)
                ax.set_yticks(auroc_ticks)
            else:
                ax.axhline(0.0, color="#666666", linewidth=0.9, zorder=1)
                ax.set_ylim(-24, 6)
                ax.set_yticks([0, -10, -20])
            ax.set_xticks(x, METHODS, rotation=35, ha="right")
            ax.tick_params(axis="x", width=1.2, length=3.5, labelsize=12, pad=1)
            ax.tick_params(axis="y", width=1.2, length=3.5, labelsize=14)
            for spine in ax.spines.values():
                spine.set_linewidth(1.4)
                spine.set_color("black")
            if col == 0:
                ax.set_ylabel(ylabel, fontsize=LABEL_SIZE)
            if row == 0:
                ax.set_title(labels_by_id[model_id], fontsize=TITLE_SIZE)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    # Three temperatures are drawn on every panel; keep one of each.
    seen = []
    for handle, label in zip(handles, labels):
        if label not in {item.get_label() for item in seen}:
            seen.append(handle)
    _fig_legend(fig, seen, [handle.get_label() for handle in seen], ncol=3)
    fig.tight_layout()
    fig.savefig(outfile, bbox_inches="tight")
    fig.savefig(outfile.with_suffix(".png"), dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {outfile}")


def _model_panels(dataset: str, language: str = "", library: str = "") -> list[tuple[str, str, str, str]]:
    return [(model_id, dataset, language, library) for model_id, _label in BODY_MODELS]


def _fmt(value: float) -> str:
    return f"{value * 100:.2f}"


def _bold(text: str, yes: bool) -> str:
    return r"\textbf{" + text + "}" if yes else text


def write_main_table(quality: pd.DataFrame, detect: pd.DataFrame) -> str:
    model = "Qwen/Qwen2.5-Coder-7B"
    temperature = 0.6
    blocks = [("humaneval", "HumanEval"), ("mbpp", "MBPP")]

    def pull(algorithm: str, dataset: str) -> dict:
        q = quality[
            (quality["algorithm"] == algorithm)
            & (quality["model"] == model)
            & (quality["dataset"] == dataset)
            & (quality["temperature"] == temperature)
            & (quality["language"] == "")
            & (quality["library"] == "")
        ]
        d = detect[
            (detect["algorithm"] == algorithm)
            & (detect["model"] == model)
            & (detect["dataset"] == dataset)
            & (detect["temperature"] == temperature)
            & (detect["language"] == "")
            & (detect["library"] == "")
        ]
        if q.empty or d.empty:
            raise RuntimeError(f"Missing main-table cell {algorithm} {dataset}")
        qrow, drow = q.iloc[0], d.iloc[0]
        return {
            "pass1": qrow["pass1"],
            "pass10": qrow["pass10"],
            "auroc": drow["auroc"],
            "tpr": drow["tpr01"],
        }

    base = {}
    cells = {}
    for dataset, _label in blocks:
        u = quality[
            (quality["algorithm"] == "Unbiased")
            & (quality["model"] == model)
            & (quality["dataset"] == dataset)
            & (quality["temperature"] == temperature)
        ].iloc[0]
        base[dataset] = {"pass1": u["base_pass1"], "pass10": u["base_pass10"]}
        for method in METHODS:
            cells[(method, dataset)] = pull(method, dataset)

    best = {}
    for dataset, _label in blocks:
        for metric in ("auroc", "tpr"):
            best[(dataset, metric)] = max(cells[(method, dataset)][metric] for method in METHODS)

    lines = [
        r"% Main-text table: Qwen2.5-Coder-7B, T=0.6, HumanEval and MBPP.",
        r"% Base is unwatermarked Unbiased Pass@k from the same temperature.",
        r"% TPR is at FPR <= 1%. Bold is the best detectability number among watermarked rows.",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Qwen2.5-Coder-7B at $T{=}0.6$ on HumanEval and MBPP (\%).",
        r"Base is unwatermarked Pass@k.",
        r"TPR is at FPR~$\leq 1\%$.",
        r"\textbf{Bold}: best per detectability column.}",
        r"\label{tab:main-qwen-t06}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{@{}lcccccccc@{}}",
        r"\toprule",
        r"Method & \multicolumn{4}{c}{HumanEval} & \multicolumn{4}{c}{MBPP} \\",
        r"\cmidrule(lr){2-5} \cmidrule(lr){6-9}",
        r" & Pass@1 & Pass@10 & AUROC & TPR & Pass@1 & Pass@10 & AUROC & TPR \\",
        r"\midrule",
    ]
    base_bits = ["Base"]
    for dataset, _label in blocks:
        base_bits += [_fmt(base[dataset]["pass1"]), _fmt(base[dataset]["pass10"]), "N/A", "N/A"]
    lines.append(" & ".join(base_bits) + r" \\")
    lines.append(r"\midrule")
    for index, method in enumerate(METHODS):
        if index == 2:
            lines.append(r"\midrule")
        bits = [method]
        for dataset, _label in blocks:
            cell = cells[(method, dataset)]
            bits += [
                _fmt(cell["pass1"]),
                _fmt(cell["pass10"]),
                _bold(_fmt(cell["auroc"]), abs(cell["auroc"] - best[(dataset, "auroc")]) < 1e-12),
                _bold(_fmt(cell["tpr"]), abs(cell["tpr"] - best[(dataset, "tpr")]) < 1e-12),
            ]
        lines.append(" & ".join(bits) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    text = "\n".join(lines)
    TABLE_PATH.write_text(text)
    print(f"Wrote {TABLE_PATH}")
    return text


def plot_heatmaps(quality: pd.DataFrame, detect: pd.DataFrame, outfile: Path) -> None:
    model = "Qwen/Qwen2.5-Coder-7B"
    temperature = 0.6
    delta = np.full((len(METHODS), len(HEATMAP_DATASETS)), np.nan)
    auroc = np.full_like(delta, np.nan)
    for col, (dataset, language, library, _label) in enumerate(HEATMAP_DATASETS):
        base_rows = quality[
            (quality["algorithm"] == "Unbiased")
            & (quality["model"] == model)
            & (quality["dataset"] == dataset)
            & (quality["language"] == language)
            & (quality["library"] == library)
            & (quality["temperature"] == temperature)
        ]
        if base_rows.empty:
            continue
        base_pass1 = float(base_rows.iloc[0]["base_pass1"])
        for row, method in enumerate(METHODS):
            q = quality[
                (quality["algorithm"] == method)
                & (quality["model"] == model)
                & (quality["dataset"] == dataset)
                & (quality["language"] == language)
                & (quality["library"] == library)
                & (quality["temperature"] == temperature)
            ]
            d = detect[
                (detect["algorithm"] == method)
                & (detect["model"] == model)
                & (detect["dataset"] == dataset)
                & (detect["language"] == language)
                & (detect["library"] == library)
                & (detect["temperature"] == temperature)
            ]
            if not q.empty:
                delta[row, col] = (float(q.iloc[0]["pass1"]) - base_pass1) * 100.0
            if not d.empty:
                auroc[row, col] = float(d.iloc[0]["auroc"])

    labels = [spec[3] for spec in HEATMAP_DATASETS]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.4))
    panels = [
        (axes[0], delta, "RdBu", r"$\Delta$Pass@1 vs. unwatermarked (pp)", 0.0),
        (axes[1], auroc, "viridis", "AUROC", None),
    ]
    for ax, matrix, cmap, title, center in panels:
        if center is None:
            image = ax.imshow(matrix, cmap=cmap, vmin=0.45, vmax=0.9, aspect="auto")
        else:
            limit = np.nanmax(np.abs(matrix))
            image = ax.imshow(matrix, cmap=cmap, vmin=-limit, vmax=limit, aspect="auto")
        ax.set_xticks(range(len(labels)), labels, fontsize=8)
        ax.set_yticks(range(len(METHODS)), METHODS, fontsize=8)
        ax.set_title(title, fontsize=10)
        for row in range(matrix.shape[0]):
            for col in range(matrix.shape[1]):
                value = matrix[row, col]
                if np.isnan(value):
                    continue
                text = f"{value:.1f}" if center is not None else f"{value:.2f}"
                ax.text(col, row, text, ha="center", va="center", fontsize=7, color="black")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Qwen2.5-Coder-7B at $T=0.6$", fontsize=11, y=1.03)
    fig.tight_layout()
    fig.savefig(outfile, bbox_inches="tight")
    fig.savefig(outfile.with_suffix(".png"), dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {outfile}")


TEMP_COLORS = {0.2: "#0072B2", 0.6: "#009E73", 1.0: "#D55E00"}


def plot_radar(joined: pd.DataFrame, outfile: Path) -> None:
    """Methods on the spokes, one polygon per temperature. Qwen only."""
    model_id = "Qwen/Qwen2.5-Coder-7B"
    angles = np.linspace(0, 2 * np.pi, len(METHODS), endpoint=False)
    angles_closed = np.concatenate([angles, angles[:1]])
    panels = [
        ("humaneval", "HumanEval", "auroc", "AUROC", (0.45, 1.0)),
        ("humaneval", "HumanEval", "pass1", "Pass@1", (0.0, 1.0)),
        ("mbpp", "MBPP", "auroc", "AUROC", (0.45, 1.0)),
        ("mbpp", "MBPP", "pass1", "Pass@1", (0.0, 1.0)),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 7.2), subplot_kw={"projection": "polar"})
    for ax, (dataset, dataset_label, metric, metric_label, ylim) in zip(axes.ravel(), panels):
        panel = joined[
            (joined["model"] == model_id)
            & (joined["dataset"] == dataset)
            & (joined["language"] == "")
            & (joined["library"] == "")
        ]
        ax.set_xticks(angles)
        ax.set_xticklabels(METHODS, fontsize=8)
        ax.set_ylim(*ylim)
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.tick_params(axis="x", pad=8)
        ax.spines["polar"].set_visible(False)
        ax.grid(False)
        rings = (
            np.array([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
            if metric == "auroc"
            else np.array([0.2, 0.4, 0.6, 0.8, 1.0])
        )
        ax.set_yticks(rings)
        ax.tick_params(axis="y", labelsize=7, colors="#666666")
        ax.set_rlabel_position(36)
        r0, r1 = ylim
        for radius in rings:
            ax.plot(
                angles_closed,
                np.full_like(angles_closed, radius),
                color="#b0b0b0",
                linewidth=0.9,
                zorder=0,
            )
        for angle in angles:
            ax.plot([angle, angle], [r0, r1], color="#b0b0b0", linewidth=0.9, zorder=0)
        for temperature in TEMPS:
            values = []
            for method in METHODS:
                rows = panel[
                    (panel["algorithm"] == method) & (panel["temperature"] == temperature)
                ]
                values.append(float(rows.iloc[0][metric]) if not rows.empty else np.nan)
            closed = np.r_[values, values[0]]
            color = TEMP_COLORS[temperature]
            ax.plot(
                angles_closed,
                closed,
                color=color,
                linewidth=1.6,
                zorder=2,
                label=f"T={temperature:g}",
            )
            ax.fill(angles_closed, closed, color=color, alpha=0.12, zorder=1)
        ax.set_title(f"{dataset_label}: {metric_label}", fontsize=10, pad=14)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.02),
        ncol=3,
        frameon=False,
        fontsize=9,
    )
    fig.suptitle("Qwen2.5-Coder-7B", fontsize=12, y=1.01)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(outfile, bbox_inches="tight")
    fig.savefig(outfile.with_suffix(".png"), dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {outfile}")


GOF_SUMMARY = ROOT / "outputs" / "gof" / "summary.csv"
GOF_TABLE_PATH = ROOT / "tables" / "gof_vs_native.tex"
GOF_METHODS = ["SynthID", "Unbiased", "EXPEdit"]
GOF_ATTACKS = [
    ("none", "Clean"),
    ("whitespace", "Whitespace"),
    ("identifier_rename", "Rename"),
    ("dead_code", "Dead code"),
]
GOF_DETECTORS = [
    ("native", "Native"),
    ("gof-fisher", "Pivot sum"),
    ("gof-hc", r"Tr-GoF ($\phi$, $s{=}2$)"),
    ("gof-kuiper", "Kuiper"),
]


def load_gof_summary(path: Path = GOF_SUMMARY, negatives: str = "unwatermarked",
                     temperature: float | None = 1.0) -> pd.DataFrame:
    """Rows of ``scripts/summarize_gof.py`` in percent, completion-context runs only.

    ``negatives="human"`` keeps the runs scored against human reference solutions
    instead of the unwatermarked completions. ``temperature`` keeps one sampling
    temperature (None keeps all, with a ``temperature`` column to group by).
    When ``outputs/gof_ignore_history0/summary.csv`` exists, Unbiased rows are
    taken from that file (paired with the ignore_history=0 native detects).
    """
    frame = pd.read_csv(path)
    if GOF_IH0_SUMMARY.is_file():
        ih0 = pd.read_csv(GOF_IH0_SUMMARY)
        ih0 = ih0[ih0["algorithm"] == "Unbiased"]
        frame = pd.concat([frame[frame["algorithm"] != "Unbiased"], ih0], ignore_index=True)
    frame = frame[~frame["setting"].str.contains("prompt context")].copy()
    vs_human = frame["setting"].str.contains("vs human")
    frame = frame[vs_human if negatives == "human" else ~vs_human].copy()
    frame["temperature"] = frame["setting"].str.extract(r"T=([\d.]+)")[0].astype(float)
    if temperature is not None:
        frame = frame[np.isclose(frame["temperature"], temperature)].copy()
    for column in ("auroc", "tpr1", "tpr5"):
        frame[column] = frame[column] * 100.0
    return frame


def _gof_means(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.groupby(["algorithm", "detector", "attack"])[["auroc", "tpr1", "tpr5"]].mean()


def write_gof_table(frame: pd.DataFrame, path: Path = GOF_TABLE_PATH) -> str:
    """Native vs pivot-based detection, mean over every setting in ``frame``.

    Cells are mean AUROC and TPR at FPR <= 1%. The last column counts the
    (setting, attack) pairs where the detector's AUROC beats native.
    """
    means = _gof_means(frame)
    wide = frame.pivot_table(index=["setting", "algorithm", "attack"], columns="detector", values="auroc")
    n_settings = frame["setting"].nunique()
    if "temperature" in frame.columns:
        temps = sorted({f"{t:g}" for t in frame["temperature"].unique()})
    else:
        temps = sorted({s.rsplit("T=", 1)[-1].split()[0] for s in frame["setting"]})
    lines = [
        "% Native vs pivot-based (GoF) detection. Written by notebooks/paper_main_results.py",
        "% (write_gof_table) from outputs/gof/summary.csv. Requires booktabs, multirow.",
        r"\begin{table*}[t]",
        r"\centering",
        (
            r"\caption{Native vs.\ pivot-based detection for the non-distortionary watermarks (\%), "
            rf"mean over {n_settings} settings (3 models $\times$ 6 benchmarks, $T{{=}}{','.join(temps)}$). "
            r"Each cell is AUROC / TPR at FPR~$\leq 1\%$. "
            r"Pivot sum, Tr-GoF and Kuiper score the same per-token pivots with a length-calibrated "
            r"p-value per completion. \#$>$N counts the (setting, attack) pairs, out of "
            rf"{4 * n_settings}, where the detector's AUROC exceeds native. "
            r"\textbf{Bold}: best AUROC per method and condition.}"
        ),
        r"\label{tab:gof-vs-native}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{@{}ll" + "c" * len(GOF_ATTACKS) + "c@{}}",
        r"\toprule",
        "Method & Detector & " + " & ".join(label for _, label in GOF_ATTACKS) + r" & \#$>$N \\",
        r"\midrule",
    ]
    for m_index, method in enumerate(GOF_METHODS):
        best = {
            attack: max(means.loc[(method, d, attack), "auroc"] for d, _ in GOF_DETECTORS)
            for attack, _ in GOF_ATTACKS
        }
        for d_index, (detector, label) in enumerate(GOF_DETECTORS):
            cells = []
            for attack, _ in GOF_ATTACKS:
                auroc, tpr1 = means.loc[(method, detector, attack), ["auroc", "tpr1"]]
                auroc_text = _bold(f"{auroc:.1f}", np.isclose(auroc, best[attack]))
                cells.append(f"{auroc_text} / {tpr1:.1f}")
            if detector == "native":
                wins = "--"
            else:
                rows = wide.xs(method, level="algorithm")
                wins = str(int((rows[detector] > rows["native"]).sum()))
            first = rf"\multirow{{{len(GOF_DETECTORS)}}}{{*}}{{{method}}}" if d_index == 0 else ""
            lines.append(f"{first} & {label} & " + " & ".join(cells) + f" & {wins} \\\\")
        lines.append(r"\midrule" if m_index < len(GOF_METHODS) - 1 else r"\bottomrule")
    lines += [r"\end{tabular}", r"\end{table*}", ""]
    text = "\n".join(lines)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    print(f"Wrote {path}")
    return text


def plot_gof_vs_native(frame: pd.DataFrame, outfile: Path) -> None:
    """Grouped bars: one column per method, AUROC on top and TPR@FPR<=1% below.

    Bars are the four detectors, groups are clean and the three attacks, and
    the values are means over every setting in ``frame``. Same frame and bar
    style as ``plot_grouped_bars``.
    """
    means = _gof_means(frame)
    colors = {"native": "#BDBDBD", "gof-fisher": "#1F4E79", "gof-hc": "#8ECAE6", "gof-kuiper": "#F4A261"}
    fig, axes = plt.subplots(2, len(GOF_METHODS), figsize=(3.05 * len(GOF_METHODS), 3.5),
                             sharex=True, sharey="row", squeeze=False)
    x = np.arange(len(GOF_ATTACKS))
    width = 0.2
    offsets = (np.arange(len(GOF_DETECTORS)) - (len(GOF_DETECTORS) - 1) / 2.0) * width
    for col, method in enumerate(GOF_METHODS):
        for row, (metric, ylabel) in enumerate((("auroc", "AUROC (%)"), ("tpr1", r"TPR@1% (%)"))):
            ax = axes[row, col]
            for offset, (detector, label) in zip(offsets, GOF_DETECTORS):
                values = [means.loc[(method, detector, attack), metric] for attack, _ in GOF_ATTACKS]
                ax.bar(x + offset, values, width=width * 0.92, color=colors[detector],
                       edgecolor="black", linewidth=1.15, label=label, zorder=2)
            if metric == "auroc":
                ax.axhline(50.0, color="#666666", linewidth=0.8, linestyle="--", zorder=1)
                ax.set_ylim(45, 90)
                ax.set_yticks([50, 70, 90])
            else:
                ax.set_ylim(0, 40)
                ax.set_yticks([0, 20, 40])
            ax.set_xticks(x, [label for _, label in GOF_ATTACKS], rotation=35, ha="right")
            ax.tick_params(axis="x", width=1.2, length=3.5, labelsize=14, pad=1)
            ax.tick_params(axis="y", width=1.2, length=3.5, labelsize=14)
            for spine in ax.spines.values():
                spine.set_linewidth(1.4)
                spine.set_color("black")
            if col == 0:
                ax.set_ylabel(ylabel, fontsize=12)
            if row == 0:
                ax.set_title(method, fontsize=14)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0),
               ncol=len(GOF_DETECTORS), frameon=False, fontsize=14)
    fig.tight_layout()
    fig.savefig(outfile, bbox_inches="tight")
    fig.savefig(outfile.with_suffix(".png"), dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {outfile}")


SPS_DIR = ROOT / "outputs" / "sps"
SPS_TABLE_PATH = ROOT / "tables" / "sps_practicality.tex"
SPS_MWS_MSE_TABLE_PATH = ROOT / "tables" / "sps_mws_mse.tex"
# Unbiased-only SpS reruns with ignore_history=0 (other methods stay on g4_*).
SPS_MWS_IH0_RUN = "g4_dwm_ignore_history0"
SPS_MSE_IH0_RUN = "g4_mse_ignore_history0"
SPS_MODEL = "starcoder2-7b"
SPS_METHODS = ["KGW", "SynthID", "Unbiased", "EXPEdit"]
SPS_BENCHMARKS = [("humaneval", "HumanEval"), ("humanevalpack-cpp", "HEP C++")]
SPS_MARKERS = {"KGW": "s", "SynthID": "o", "Unbiased": "D", "EXPEdit": "^"}


def _read_json(path: Path):
    return json.loads(path.read_text()) if path.is_file() else None


def _metric(path: Path, key: str):
    data = _read_json(path)
    return None if data is None else data["metrics"].get(key)


def _sps_eval_dir_for_method(base_run: str, method: str) -> Path:
    """Resolve the SpS eval tree for one method.

    Unbiased prefers the ignore_history=0 overlay dirs when their summary
    exists; KGW / SynthID / EXPEdit always use ``base_run``.
    """
    if method == "Unbiased":
        if base_run in ("g4_dwm", SPS_MWS_IH0_RUN) and (
            SPS_DIR / SPS_MWS_IH0_RUN / "summary.csv"
        ).is_file():
            return SPS_DIR / SPS_MWS_IH0_RUN
        if base_run in ("g4_mse", SPS_MSE_IH0_RUN) and (
            SPS_DIR / SPS_MSE_IH0_RUN / "summary.csv"
        ).is_file():
            return SPS_DIR / SPS_MSE_IH0_RUN
    return SPS_DIR / base_run


def _sps_summary_frame(base_run: str) -> pd.DataFrame:
    """Base-run summary with Unbiased rows overlaid from the ih0 tree if present."""
    base_path = SPS_DIR / base_run / "summary.csv"
    if not base_path.is_file():
        return pd.DataFrame()
    frame = pd.read_csv(base_path)
    ih0_run = (
        SPS_MWS_IH0_RUN if base_run in ("g4_dwm", SPS_MWS_IH0_RUN)
        else SPS_MSE_IH0_RUN if base_run in ("g4_mse", SPS_MSE_IH0_RUN)
        else None
    )
    if ih0_run is None:
        return frame
    ih0_path = SPS_DIR / ih0_run / "summary.csv"
    if not ih0_path.is_file():
        return frame
    ih0_u = pd.read_csv(ih0_path)
    ih0_u = ih0_u[ih0_u["algorithm"] == "Unbiased"]
    if ih0_u.empty:
        return frame
    keep = frame[frame["algorithm"] != "Unbiased"]
    return pd.concat([keep, ih0_u], ignore_index=True)


def load_sps(run: str = "g4_dwm", standard_n: int = 20) -> pd.DataFrame:
    """One row per (method, benchmark) of an RQ4 run under ``outputs/sps/<run>``.

    Speed columns come from the run's ``summary.csv`` (scripts/summarize_speculative.py).
    Pass@1, AUROC and TPR@5% are in percent, for the speculative samples and,
    in the ``*_std`` columns, for standard decoding of the same setting.
    ``dpass1`` is watermarked minus unwatermarked Pass@1 within the run.
    Returns an empty frame if the run has no summary yet.

    When ``outputs/sps/g4_dwm_ignore_history0/summary.csv`` exists, Unbiased
    rows are taken from that overlay (other methods stay on ``run``). Unbiased
    standard (non-SpS) quality / detect overlays use
    ``outputs/unbiased_ignore_history0/`` when available.
    """
    summary_frame = _sps_summary_frame(run)
    if summary_frame.empty:
        return pd.DataFrame()
    rows = []
    for _, r in summary_frame.iterrows():
        method = r["algorithm"]
        eval_dir = _sps_eval_dir_for_method(run, method)
        stem = f"{method}_{r['benchmark']}_{SPS_MODEL}"
        quality_files = sorted((eval_dir / "quality").glob(f"{stem}_n*_pass_T*.json"))
        if not quality_files:
            continue
        suffix = quality_files[0].stem.split("_pass", 1)[1]
        sps_q = _read_json(quality_files[0])
        std_quality_dirs = (
            [UNBIASED_QUALITY_DIR, QUALITY_DIR] if method == "Unbiased" else [QUALITY_DIR]
        )
        std_q = None
        for qdir in std_quality_dirs:
            std_q = _read_json(qdir / f"{stem}_n{standard_n}_pass{suffix}.json")
            if std_q is not None:
                break
        detect_name = f"{stem}_none_native_target_fpr0.05{suffix}.json"
        sps_detect = eval_dir / "detectability" / "clean" / detect_name
        # SpS detect is vs unwatermarked (no _vshuman). Prefer a matching std
        # file; fall back to human-negative Unbiased ih0 detects if needed.
        std_detect_candidates = [DETECT_DIR / detect_name]
        if method == "Unbiased":
            std_detect_candidates = [
                DETECT_DIR / detect_name,
                UNBIASED_DETECT_DIR / detect_name,
                UNBIASED_DETECT_DIR / detect_name.replace(
                    "_none_native_target_", "_none_native_vshuman_target_"
                ),
            ]

        def pct(value):
            return None if value is None else 100.0 * value

        auroc_std = tpr5_std = None
        for cand in std_detect_candidates:
            auroc_std = pct(_metric(cand, "roc_auc"))
            tpr5_std = pct(_metric(cand, "TPR"))
            if auroc_std is not None:
                break

        rows.append({
            "method": method,
            "benchmark": r["benchmark"],
            "draft": r["draft"],
            "acc_wm": r["acc_wm"], "acc_unwm": r["acc_unwm"],
            "tok_wm": r["tokcall_wm"], "tok_unwm": r["tokcall_unwm"],
            "speedup_wm": r["speedup_wm"], "speedup_unwm": r["speedup_unwm"],
            "retained": 100.0 * r["speedup_wm"] / r["speedup_unwm"],
            "pass1": pct(sps_q["watermarked"]["pass@1"]),
            "dpass1": pct(sps_q["watermarked"]["pass@1"] - sps_q["unwatermarked"]["pass@1"]),
            "dpass1_std": None if std_q is None else pct(
                std_q["watermarked"]["pass@1"] - std_q["unwatermarked"]["pass@1"]),
            "auroc": pct(_metric(sps_detect, "roc_auc")),
            "auroc_std": auroc_std,
            "tpr5": pct(_metric(sps_detect, "TPR")),
            "tpr5_std": tpr5_std,
        })
    return pd.DataFrame(rows)


def _cell(value, std=None, fmt="{:.1f}", signed=False) -> str:
    if value is None or pd.isna(value):
        return "--"
    text = f"${value:+.1f}$" if signed else fmt.format(value)
    if std is not None and not pd.isna(std):
        text += f" (${std:+.1f}$)" if signed else f" ({fmt.format(std)})"
    return text


def write_sps_table(frame: pd.DataFrame, path: Path = SPS_TABLE_PATH) -> str:
    """RQ4 table: speculative-sampling efficiency, quality and detectability per method.

    The unwatermarked row per benchmark averages the unwatermarked SpS samples of
    the four runs. Values in parentheses are standard (non-speculative) decoding.
    Columns: Accept., Tok/call, Delta Pass@1, TPR@5%.
    """
    lines = [
        "% RQ4: watermarking with speculative sampling. Written by notebooks/paper_main_results.py",
        "% (write_sps_table) from outputs/sps/g4_dwm. Requires booktabs, multirow.",
        r"\begin{table}[t]",
        r"\centering",
        (
            r"\caption{Watermarking under speculative sampling (StarCoder2-7B target, "
            r"StarCoder2-3B draft, $\gamma{=}4$, $T{=}1$). MWS: draft uses the target's "
            r"key/state, so the SpS output law matches standard watermarked decoding. "
            r"Accept.: accepted/proposed draft tokens; Tok/call: tokens per target call "
            r"(at most 5). $\Delta$Pass@1 (pp): watermarked minus unwatermarked "
            r"(SpS: 5 samples/task; parentheses: independent 20-sample standard run; "
            r"small gaps are within sampling noise at $k{=}5$). "
            r"TPR@5\%: first sample/task on the SpS cache vs.\ first sample/task on a "
            r"separate standard cache---two independent Monte Carlo estimates of the "
            r"same law ($\sim$164 tasks; SE of a TPR difference $\approx$5--5.5\,pp), "
            r"not paired re-scores of the same completions. "
            r"HEP C++ = HumanEvalPack C++. $^\dagger$Distortionary.}"
        ),
        r"\label{tab:sps-practicality}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{@{}llcccc@{}}",
        r"\toprule",
        r" & & \multicolumn{2}{c}{Efficiency} & Quality & Detectability \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-5}\cmidrule(lr){6-6}",
        r"Benchmark & Method & Accept. & Tok/call & $\Delta$Pass@1 & TPR@5\% \\",
        r"\midrule",
    ]
    for b_index, (bench, label) in enumerate(SPS_BENCHMARKS):
        panel = frame[frame["benchmark"] == bench]
        if panel.empty:
            continue
        first = rf"\multirow{{{len(SPS_METHODS) + 1}}}{{*}}{{{label}}}"
        lines.append(
            f"{first} & Unwatermarked & {panel['acc_unwm'].mean():.2f} & "
            f"{panel['tok_unwm'].mean():.2f} & -- & -- \\\\"
        )
        for method in SPS_METHODS:
            row = panel[panel["method"] == method]
            if row.empty:
                continue
            r = row.iloc[0]
            name = method + (r"$^\dagger$" if method in ("KGW", "SWEET") else "")
            lines.append(
                f" & {name} & {r['acc_wm']:.2f} & {r['tok_wm']:.2f} "
                f"& {_cell(r['dpass1'], r['dpass1_std'], signed=True)} "
                f"& {_cell(r['tpr5'], r['tpr5_std'])} \\\\"
            )
        lines.append(r"\midrule" if b_index < len(SPS_BENCHMARKS) - 1 else r"\bottomrule")
    lines += [r"\end{tabular}", r"\end{table}", ""]
    text = "\n".join(lines)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    print(f"Wrote {path}")
    return text


def write_sps_mws_mse_table(
    path: Path = SPS_MWS_MSE_TABLE_PATH,
    mws_run: str = "g4_dwm",
    mse_run: str = "g4_mse",
) -> str:
    """Two MWS/MSE tables (tok/call, Pass@1, AUROC, TPR@1%).

    The first table interleaves MWS then MSE under each method. The second groups
    all MSE rows then all MWS rows within each benchmark. KGW MSE cells are
    dashes. Detectability uses FPR <= 1% native files under each run.
    Unbiased rows overlay ``g4_*_ignore_history0`` when those summaries exist.
    """
    summaries = {
        mws_run: _sps_summary_frame(mws_run),
        mse_run: _sps_summary_frame(mse_run),
    }

    def _detect(run: str, method: str, bench: str):
        folder = _sps_eval_dir_for_method(run, method) / "detectability" / "clean"
        for name in (
            f"{method}_{bench}_{SPS_MODEL}_none_native_target_fpr0.01_T1_p1.json",
            f"{method}_{bench}_{SPS_MODEL}_none_native_target_fpr0.01_T1.json",
        ):
            payload = _read_json(folder / name)
            if payload is not None:
                metrics = payload["metrics"]
                return 100.0 * metrics["roc_auc"], 100.0 * metrics["TPR"]
        return None, None

    def _pass1(run: str, method: str, bench: str):
        hits = sorted((_sps_eval_dir_for_method(run, method) / "quality").glob(
            f"{method}_{bench}_{SPS_MODEL}_n*_pass_T*.json"))
        if not hits:
            return None
        return 100.0 * _read_json(hits[0])["watermarked"]["pass@1"]

    def _method_name(method: str) -> str:
        return method + (r"$^\dagger$" if method == "KGW" else "")

    def _data_row(run: str, scheme: str, method: str, bench: str, method_cell: str) -> str:
        if method == "KGW" and scheme == "MSE":
            return f" & {method_cell} & MSE & -- & -- & -- & -- \\\\"
        panel = summaries[run]
        row = panel[(panel["algorithm"] == method) & (panel["benchmark"] == bench)]
        if row.empty:
            return ""
        r = row.iloc[0]
        auroc, tpr1 = _detect(run, method, bench)
        return (
            f" & {method_cell} & {scheme} & {r['tokcall_wm']:.2f}/{r['tokcall_unwm']:.2f} "
            f"& {_cell(_pass1(run, method, bench))} & {_cell(auroc)} & {_cell(tpr1)} \\\\"
        )

    caption = (
        r"\caption{Maintain-watermark-strength (MWS) vs.\ maintain-sampling-efficiency (MSE) "
        r"under speculative sampling (StarCoder2-7B target, StarCoder2-3B draft, $\gamma{=}4$, "
        r"$T{=}1$, 5 samples per task). Tok/call: tokens emitted per target forward pass for "
        r"watermarked~/~unwatermarked samples (at most 5). Pass@$1$, AUROC and TPR at "
        r"FPR~$\leq 1\%$ (\%) are scored on the speculative samples. MSE applies only to "
        r"distortion-free watermarks; KGW MSE cells are dashes. $^\dagger$Distortionary.}"
    )
    header = [
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{@{}lllcccc@{}}",
        r"\toprule",
        r"Benchmark & Method & Scheme & Tok/call (wm/unwm) & Pass@$1$ & AUROC & TPR@$1\%$ \\",
        r"\midrule",
    ]

    # Table 1: per method, MWS then MSE.
    lines = [
        "% MWS vs MSE under speculative sampling. Written by notebooks/paper_main_results.py",
        f"% (write_sps_mws_mse_table) from outputs/sps/{mws_run} and outputs/sps/{mse_run}.",
        "% Requires booktabs, multirow.",
        r"\begin{table*}[t]",
        r"\centering",
        caption,
        r"\label{tab:sps-mws-mse}",
        *header,
    ]
    interleaved = [(mws_run, "MWS"), (mse_run, "MSE")]
    for b_index, (bench, label) in enumerate(SPS_BENCHMARKS):
        body = []
        for method in SPS_METHODS:
            for i, (run, scheme) in enumerate(interleaved):
                method_cell = _method_name(method) if i == 0 else ""
                row = _data_row(run, scheme, method, bench, method_cell)
                if row:
                    body.append(row)
        if not body:
            continue
        lines.append(rf"\multirow{{{len(body)}}}{{*}}{{{label}}}" + body[0])
        lines.extend(body[1:])
        lines.append(r"\midrule" if b_index < len(SPS_BENCHMARKS) - 1 else r"\bottomrule")
    lines += [r"\end{tabular}", r"\end{table*}", ""]

    # Table 2: per benchmark, all MSE methods then all MWS methods.
    lines += [
        r"\begin{table*}[t]",
        r"\centering",
        (
            r"\caption{Same setting as Table~\ref{tab:sps-mws-mse}, with rows grouped by scheme "
            r"(MSE block, then MWS block) within each benchmark.}"
        ),
        r"\label{tab:sps-mse-mws-grouped}",
        *header,
    ]
    grouped = [(mse_run, "MSE"), (mws_run, "MWS")]
    for b_index, (bench, label) in enumerate(SPS_BENCHMARKS):
        body = []
        for run, scheme in grouped:
            for method in SPS_METHODS:
                row = _data_row(run, scheme, method, bench, _method_name(method))
                if row:
                    body.append(row)
        if not body:
            continue
        lines.append(rf"\multirow{{{len(body)}}}{{*}}{{{label}}}" + body[0])
        lines.extend(body[1:])
        lines.append(r"\midrule" if b_index < len(SPS_BENCHMARKS) - 1 else r"\bottomrule")
    lines += [r"\end{tabular}", r"\end{table*}", ""]

    text = "\n".join(lines)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    print(f"Wrote {path}")
    return text


def plot_sps_tradeoff(frame: pd.DataFrame, outfile: Path, plain_draft: pd.DataFrame | None = None) -> None:
    """Efficiency vs quality cost under speculative sampling, one panel per benchmark.

    x: tokens per target call; y: watermarked minus unwatermarked Pass@1. The
    black star is unwatermarked speculative sampling, so the dashed lines through
    it mark the corner no watermark can beat. ``plain_draft`` (the run with an
    unwatermarked draft) adds hollow markers with arrows to the watermarked-draft
    point of the same method. Styling matches the RQ3 / bar-chart paper figures
    (wide rectangular panels, shared font sizes).
    """
    panels = [(b, label) for b, label in SPS_BENCHMARKS if (frame["benchmark"] == b).any()]
    fig, axes = plt.subplots(1, len(panels), figsize=(FIG_W, PANEL_H),
                             sharex=True, sharey=True, squeeze=False)
    xs = []
    for col, (bench, label) in enumerate(panels):
        ax = axes[0, col]
        panel = frame[frame["benchmark"] == bench]
        ideal_x = panel["tok_unwm"].mean()
        ax.axhline(0.0, color="#666666", linewidth=0.8, linestyle="--", zorder=1)
        ax.axvline(ideal_x, color="#666666", linewidth=0.8, linestyle="--", zorder=1)
        ax.scatter(ideal_x, 0.0, marker="*", s=230, color="black", zorder=5, label="Unwatermarked")
        xs.append(ideal_x)
        for method in SPS_METHODS:
            row = panel[panel["method"] == method]
            if row.empty:
                continue
            x, y = float(row["tok_wm"].iloc[0]), float(row["dpass1"].iloc[0])
            xs.append(x)
            if plain_draft is not None and not plain_draft.empty:
                naive = plain_draft[(plain_draft["benchmark"] == bench) & (plain_draft["method"] == method)]
                if not naive.empty:
                    nx, ny = float(naive["tok_wm"].iloc[0]), float(naive["dpass1"].iloc[0])
                    xs.append(nx)
                    ax.scatter(nx, ny, marker=SPS_MARKERS[method], s=70, facecolors="none",
                               edgecolors=COLORS[method], linewidths=1.6, zorder=3)
                    ax.annotate("", xy=(x, y), xytext=(nx, ny), zorder=2,
                                arrowprops=dict(arrowstyle="->", color=COLORS[method], lw=1.2))
            ax.scatter(x, y, marker=SPS_MARKERS[method], s=80, color=COLORS[method],
                       edgecolors="black", linewidths=0.9, zorder=4, label=method)
        ax.set_ylim(-12.5, 4.0)
        ax.set_yticks([-10, -5, 0])
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        ax.set_title(label, fontsize=TITLE_SIZE)
        ax.set_xlabel("")
        if col == 0:
            ax.set_ylabel(r"$\Delta$Pass@1 (→ better)", fontsize=LABEL_SIZE)
        _style_rq3_ax(ax)
    axes[0, 0].set_xlim(min(xs) - 0.15, max(xs) + 0.15)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if plain_draft is not None and not plain_draft.empty:
        handles.append(Line2D([0], [0], marker="o", linestyle="None", markerfacecolor="none",
                              markeredgecolor="#444444", markersize=8))
        labels.append("Plain draft")
    # Slightly larger legend than the RQ3 default so markers stay readable on this plot.
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=len(handles),
        frameon=False,
        fontsize=max(LEGEND_SIZE, 9),
        handlelength=LEGEND_HANDLE,
        markerscale=1.15,
        handletextpad=0.35,
        columnspacing=0.9,
        borderaxespad=0.2,
    )
    fig.supxlabel("Tokens per target call (→ better)", fontsize=LABEL_SIZE, y=-0.02)
    fig.tight_layout()
    fig.savefig(outfile, bbox_inches="tight")
    fig.savefig(outfile.with_suffix(".png"), dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {outfile}")


TABLE_DIR = ROOT / "tables"
TABLE_MODELS = [
    ("Qwen/Qwen2.5-Coder-7B", "Qwen 7B", "qwen"),
    ("infly/OpenCoder-1.5B-Instruct", "Infly 1.5B inst", "oc"),
    ("bigcode/starcoder2-7b", "BigCode 7B", "sc"),
]
TABLE_MODEL_TITLES = {
    "Qwen/Qwen2.5-Coder-7B": "Qwen2.5-Coder-7B",
    "infly/OpenCoder-1.5B-Instruct": "OpenCoder-1.5B-Instruct",
    "bigcode/starcoder2-7b": "StarCoder2-7B",
}
# Benchmark key -> (dataset, language, library, column label).
TABLE_BENCHMARKS = {
    "humaneval": ("humaneval", "", "", "HumanEval"),
    "mbpp": ("mbpp", "", "", "MBPP"),
    "ds1000": ("ds1000", "", "numpy", "DS-1000 NumPy"),
    "java": ("humanevalpack", "java", "", "Java"),
    "cpp": ("humanevalpack", "cpp", "", "C++"),
    "js": ("humanevalpack", "js", "", "JS"),
}
DISTORTIONARY = ["KGW", "SWEET"]
NON_DISTORTIONARY = ["SynthID", "Unbiased", "EXPEdit"]
METRIC_HEADERS = {"pass1": "Pass@1", "pass10": "Pass@10", "auroc": "AUROC", "tpr01": "TPR",
                  "tpr05": r"TPR$_{5}$", "tpr": "TPR"}
DETECT_METRICS = ("auroc", "tpr01", "tpr05")


def _negatives_tag(negatives: str) -> str:
    return "_vshuman" if negatives == "human" else ""


def _negatives_note(negatives: str) -> str:
    if negatives == "human":
        return r"Negatives: human-written reference solutions."
    return r"Negatives: unwatermarked completions."


def load_table_frame(negatives: str = "unwatermarked") -> pd.DataFrame:
    """``load_frames`` join plus ``tpr05`` (TPR at FPR <= 5%) from the ``fpr0.05`` runs."""
    _quality, _detect, joined = load_frames(negatives)
    rows = pd.DataFrame(_detect_rows_from_dir(DETECT_DIR, negatives, fpr="0.05"))
    rows = _overlay_algorithm(
        rows,
        pd.DataFrame(_detect_rows_from_dir(UNBIASED_DETECT_DIR, negatives, fpr="0.05")),
        "Unbiased",
    )
    keys = ["algorithm", "model", "dataset", "language", "library", "temperature"]
    return joined.merge(rows, on=keys, how="left")


def _lookup(frame: pd.DataFrame, method: str, model: str, bench: str, temperature: float):
    dataset, language, library, _ = TABLE_BENCHMARKS[bench]
    rows = frame[(frame["algorithm"] == method) & (frame["model"] == model) & (frame["dataset"] == dataset)
                 & (frame["language"] == language) & (frame["library"] == library)
                 & np.isclose(frame["temperature"], temperature)]
    return None if rows.empty else rows.iloc[0]


def _base_quality(frame: pd.DataFrame, model: str, bench: str, temperature: float, method: str = "Unbiased") -> dict:
    """Unwatermarked Pass@k of ``method``'s runs (each method has its own unwatermarked samples)."""
    row = _lookup(frame, method, model, bench, temperature)
    return {} if row is None else {"pass1": float(row["base_pass1"]), "pass10": float(row["base_pass10"])}


def _value(row, metric: str):
    if row is None or metric not in row or pd.isna(row[metric]):
        return None
    return float(row[metric])


def _pct(value) -> str:
    return "N/A" if value is None else f"{100 * value:.2f}"


def _block_table(frame, *, groups, benches, metrics, first_headers, env, caption, label,
                 colsep, headers=None) -> str:
    """One LaTeX table from row groups.

    ``groups`` is a list of (group label or None, rows); each row is a dict with
    ``labels`` (the leading cells) and either ``base`` ({benchmark: Pass@k dict})
    or ``method``, ``model``, ``temperature``. A ``tpr`` metric is one cell with
    TPR at FPR <= 1% / <= 5%. Bold marks the best detectability number per column
    among the watermarked rows.
    """
    def cell(row, bench, metric):
        if "base" in row:
            return row["base"].get(bench, {}).get(metric) if metric in ("pass1", "pass10") else None
        return _value(_lookup(frame, row["method"], row["model"], bench, row["temperature"]), metric)

    parts = [m for metric in metrics for m in (("tpr01", "tpr05") if metric == "tpr" else (metric,))]
    best = {}
    for bench in benches:
        for metric in parts:
            if metric in DETECT_METRICS:
                values = [cell(r, bench, metric) for _, rows in groups for r in rows if "base" not in r]
                values = [v for v in values if v is not None]
                best[(bench, metric)] = max(values) if values else None

    def text(row, bench, metric):
        value = cell(row, bench, metric)
        out = _pct(value)
        if metric in DETECT_METRICS and value is not None and best.get((bench, metric)) is not None:
            out = _bold(out, np.isclose(value, best[(bench, metric)]))
        return out

    names = {**METRIC_HEADERS, **(headers or {})}
    has_group_col = any(g is not None for g, _ in groups)
    n_lead = len(first_headers)
    n_cols = len(metrics)
    lines = [
        rf"\begin{{{env}}}[t]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
        r"\scriptsize", rf"\setlength{{\tabcolsep}}{{{colsep}}}",
        r"\begin{tabular}{@{}" + "l" * n_lead + "c" * (n_cols * len(benches)) + "@{}}",
        r"\toprule",
    ]
    if len(benches) > 1 or n_lead > 1:
        lead = " & ".join(rf"\multirow{{2}}{{*}}{{{h}}}" if n_lead > 1 else h for h in first_headers)
        lines.append(lead + " & " + " & ".join(
            rf"\multicolumn{{{n_cols}}}{{c}}{{{TABLE_BENCHMARKS[b][3]}}}" for b in benches) + r" \\")
        lines.append(" ".join(
            rf"\cmidrule(lr){{{n_lead + 1 + i * n_cols}-{n_lead + (i + 1) * n_cols}}}" for i in range(len(benches))))
        lines.append(" & " * (n_lead - 1) + " & " + " & ".join(
            names[m] for _ in benches for m in metrics) + r" \\")
    else:
        lines.append(" & ".join(first_headers) + " & " + " & ".join(names[m] for m in metrics) + r" \\")
    lines.append(r"\midrule")
    for g_index, (group, rows) in enumerate(groups):
        for r_index, row in enumerate(rows):
            lead = list(row["labels"])
            if has_group_col:
                lead[0] = rf"\multirow{{{len(rows)}}}{{*}}{{{group}}}" if r_index == 0 else ""
            bits = []
            for bench in benches:
                for metric in metrics:
                    if metric == "tpr":
                        pair = (text(row, bench, "tpr01"), text(row, bench, "tpr05"))
                        bits.append("N/A" if pair == ("N/A", "N/A") else r"\,/\,".join(pair))
                    else:
                        bits.append(text(row, bench, metric))
            lines.append(" & ".join(lead + bits) + r" \\")
        lines.append(r"\midrule" if g_index < len(groups) - 1 else r"\bottomrule")
    lines += [r"\end{tabular}", rf"\end{{{env}}}", ""]
    return "\n".join(lines)


def _write_tables(path: Path, header: list[str], tables: list[str]) -> str:
    text = "\n".join(header) + "\n\n" + "\n".join(tables)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    print(f"Wrote {path}")
    return text


def write_clean_detect_quality_tables(frame: pd.DataFrame, temperature: float = 0.2, path: Path | None = None,
                                      base_method: str = "Unbiased", negatives: str = "unwatermarked") -> str:
    """Clean detection and watermarked Pass@k for all methods and models at one temperature.

    Default path: ``tables/detectability_quality_clean[_vshuman].tex``.
    """
    tag = _negatives_tag(negatives)
    path = path or TABLE_DIR / f"detectability_quality_clean{tag}.tex"

    def method_rows(methods):
        return [{"labels": ["", m, label], "method": m, "model": model, "temperature": temperature}
                for m in methods for model, label, _ in TABLE_MODELS]

    def groups_for(benches):
        base = [{"labels": ["", "Base", label],
                 "base": {b: _base_quality(frame, model, b, temperature, base_method) for b in benches}}
                for model, label, _ in TABLE_MODELS]
        return [(r"\textit{No Watermark}", base), (r"\textit{Distortionary}", method_rows(DISTORTIONARY)),
                (r"\textit{Non-Distortionary}", method_rows(NON_DISTORTIONARY))]

    t_note = "" if np.isclose(temperature, 0.2) else rf" at $T{{=}}{temperature:g}$"
    note = (r"Detectability: TPR at FPR~$\leq 1\%$. " + _negatives_note(negatives) + "\n"
            r"\textbf{Bold}: best per detectability column.")
    specs = [
        (["humaneval", "mbpp"], ["pass1", "pass10", "auroc", "tpr01"], "table*", "2pt",
         "Pass@k on HumanEval and MBPP", "tab:he-mbpp-detect-quality"),
        (["java", "cpp", "js"], ["pass1", "auroc", "tpr01"], "table", "1.8pt",
         "Pass@1 on HumanEvalPack", "tab:hep-detect-quality"),
        (["ds1000"], ["pass1", "pass10", "auroc", "tpr01"], "table", "2.5pt",
         "Pass@k on DS-1000 NumPy", "tab:ds1000-detect-quality"),
    ]
    tables = [
        _block_table(frame, groups=groups_for(benches), benches=benches, metrics=metrics, env=env,
                     colsep=colsep, first_headers=["Category", "Method", "Model"], label=label + tag.replace("_", "-"),
                     caption=rf"Clean detection and watermarked {name}{t_note} (\%)." "\n" + note)
        for benches, metrics, env, colsep, name, label in specs
    ]
    header = [
        "% Detectability + quality (clean) tables. Written by notebooks/paper_main_results.py",
        f"% (write_clean_detect_quality_tables, negatives={negatives}).",
        "% Detectability: outputs/detectability/clean/ (AUROC, TPR at FPR <= 1%).",
        "% Quality (watermarked Pass@k): outputs/quality/*_pass*.json.",
        f"% Temperature {temperature:g}. Scores are percentages, two decimals. Detect uses --detect_sample_index 0.",
        "% SynthID rows are the top-k 40, no-nucleus runs (top_p=1) with one key per sample.",
        f"% No Watermark / Base rows are the unwatermarked Pass@k of the {base_method} runs.",
        "% Requires: \\usepackage{booktabs,multirow}",
    ]
    return _write_tables(path, header, tables)


def write_temperature_ablation_tables(frame: pd.DataFrame, temperatures: tuple = (0.2, 1.0), path: Path | None = None,
                                      base_method: str = "Unbiased", negatives: str = "unwatermarked") -> str:
    """Non-distortionary methods across temperatures: quality + TPR@1%, then AUROC/TPR@1%/TPR@5%.

    Default path: ``tables/nondistortionary_temperature_ablation[_vshuman].tex``.
    """
    tag = _negatives_tag(negatives)
    path = path or TABLE_DIR / f"nondistortionary_temperature_ablation{tag}.tex"
    t_text = r" vs.\ ".join(rf"$T{{=}}{t:g}$" for t in temperatures)

    def groups(benches, with_base):
        out = []
        for t in temperatures:
            rows = []
            for model, label, _ in TABLE_MODELS:
                if with_base:
                    rows.append({"labels": ["", "Base", label],
                                 "base": {b: _base_quality(frame, model, b, t, base_method) for b in benches}})
                rows += [{"labels": ["", m, label], "method": m, "model": model, "temperature": t}
                         for m in NON_DISTORTIONARY]
            out.append((f"{t:.1f}", rows))
        return out

    common = dict(first_headers=["$T$", "Method", "Model"])
    base_note = rf"Base is unwatermarked {base_method} Pass@k at the same $T$. " + _negatives_note(negatives) + "\n"
    bold = r"\textbf{Bold}: best per detectability column among watermarked rows."
    tables = []
    for benches, metrics, env, colsep, name, label in (
        (["humaneval", "mbpp"], ["pass1", "pass10", "auroc", "tpr01"], "table*", "2pt",
         "Pass@k on HumanEval and MBPP", "tab:temp-ablation-he-mbpp"),
        (["java", "cpp", "js"], ["pass1", "auroc", "tpr01"], "table", "1.5pt",
         "Pass@1 on HumanEvalPack", "tab:temp-ablation-hep"),
        (["ds1000"], ["pass1", "pass10", "auroc", "tpr01"], "table", "2.5pt",
         "Pass@k on DS-1000 NumPy", "tab:temp-ablation-ds1000"),
    ):
        tables.append(_block_table(
            frame, groups=groups(benches, True), benches=benches, metrics=metrics, env=env, colsep=colsep,
            label=label + tag.replace("_", "-"),
            caption=(rf"Non-distortionary methods: clean detection and {name} (\%)" "\n" f"at {t_text}.\n"
                     + base_note + r"Detectability: AUROC and TPR at FPR~$\leq 1\%$." "\n" + bold),
            **common))
    detect_caption = (r"AUROC is independent of the FPR cut; TPR$_{1}$ / TPR$_{5}$ are TPR at" "\n"
                      r"FPR~$\leq 1\%$ / $\leq 5\%$. " + _negatives_note(negatives) + "\n"
                      r"\textbf{Bold}: best per column.")
    for benches, env, colsep, name, label in (
        (["humaneval", "mbpp"], "table*", "2.5pt", "HumanEval and MBPP", "tab:temp-ablation-detect-he-mbpp"),
        (["java", "cpp", "js"], "table*", "1.5pt", "HumanEvalPack", "tab:temp-ablation-detect-hep"),
        (["ds1000"], "table", "3pt", "DS-1000 NumPy", "tab:temp-ablation-detect-ds1000"),
    ):
        tables.append(_block_table(
            frame, groups=groups(benches, False), benches=benches, metrics=["auroc", "tpr01", "tpr05"],
            env=env, colsep=colsep, label=label + tag.replace("_", "-"), headers={"tpr01": r"TPR$_{1}$"},
            caption=rf"Non-distortionary clean detectability on {name} (\%)." "\n" + detect_caption,
            **common))
    header = [
        "% Non-distortionary temperature ablation: SynthID, Unbiased, EXPEdit. Written by",
        f"% notebooks/paper_main_results.py (write_temperature_ablation_tables, negatives={negatives}).",
        "% SynthID rows are the top-k 40, no-nucleus runs with one key per sample.",
        f"% Temperatures: {', '.join(f'{t:g}' for t in temperatures)}.",
        "% Quality: outputs/quality/; detection: outputs/detectability/clean/ (fpr0.01 and fpr0.05 runs).",
        "% Scores are percentages, two decimals. Detect uses --detect_sample_index 0.",
        f"% Base = unwatermarked {base_method} completions at the same temperature.",
        "% Tables 1--3: quality + TPR@FPR<=1%. Tables 4--6: AUROC, TPR@FPR<=1% and <=5%.",
        "% Requires: \\usepackage{booktabs,multirow}",
    ]
    return _write_tables(path, header, tables)


def write_per_model_tables(frame: pd.DataFrame, temperature: float = 0.6, path: Path | None = None,
                           base_method: str = "Unbiased", negatives: str = "unwatermarked") -> str:
    """One table per model and benchmark pair at one temperature (all five methods).

    Default path: ``tables/detectability_quality_T<temperature>[_vshuman].tex``.
    """
    tag = _negatives_tag(negatives)
    path = path or TABLE_DIR / f"detectability_quality_T{temperature:g}{tag}.tex"
    pairs = [(("humaneval", "mbpp"), "HumanEval and MBPP", "py"),
             (("ds1000", "cpp"), "DS-1000 NumPy and HumanEvalPack C++", "dscpp"),
             (("java", "js"), "HumanEvalPack Java and JavaScript", "javajs")]
    t_tag = f"{temperature:g}".replace(".", "")
    tables = []
    for model, _label, short in TABLE_MODELS:
        for benches, name, pair_tag in pairs:
            def rows(methods):
                return [{"labels": [m], "method": m, "model": model, "temperature": temperature} for m in methods]
            base = {b: _base_quality(frame, model, b, temperature, base_method) for b in benches}
            groups = [(None, [{"labels": ["Base"], "base": base}]),
                      (None, rows(DISTORTIONARY)), (None, rows(NON_DISTORTIONARY))]
            tables.append(_block_table(
                frame, groups=groups, benches=list(benches), metrics=["pass1", "pass10", "auroc", "tpr"],
                first_headers=["Method"], env="table", colsep="2.5pt",
                label=f"tab:t{t_tag}-{short}-{pair_tag}" + tag.replace("_", "-"),
                caption=(rf"{TABLE_MODEL_TITLES[model]} at $T{{=}}{temperature:g}$: {name} (\%)." "\n"
                         r"Base is unwatermarked Pass@k." "\n"
                         r"TPR is at FPR~$\leq 1\%$ / $\leq 5\%$. " + _negatives_note(negatives) + "\n"
                         r"\textbf{Bold}: best per detectability number.")))
    header = [
        f"% Temperature {temperature:g}: one pair of benchmarks per table, one model per table. Written by",
        f"% notebooks/paper_main_results.py (write_per_model_tables, negatives={negatives}).",
        "% Detectability: outputs/detectability/clean/ (fpr0.01 and fpr0.05 runs). AUROC is threshold-free.",
        "% SynthID rows are the top-k 40, no-nucleus runs with one key per sample.",
        "% TPR column is TPR at FPR <= 1% / TPR at FPR <= 5%.",
        f"% Base is unwatermarked {base_method} Pass@k at the same temperature.",
        "% Scores are percentages, two decimals. Detect uses --detect_sample_index 0.",
        "% Requires: \\usepackage{booktabs}",
    ]
    return _write_tables(path, header, tables)


def write_main_table_from_frame(frame: pd.DataFrame, negatives: str = "unwatermarked", path: Path | None = None,
                                base_method: str = "Unbiased") -> str:
    """Main-text table (Qwen2.5-Coder-7B, T=0.6, HumanEval and MBPP) for either negative set.

    Same layout as ``write_main_table``. Default path:
    ``tables/main_qwen_he_mbpp_T0.6[_vshuman].tex``.
    """
    tag = _negatives_tag(negatives)
    path = path or TABLE_DIR / f"main_qwen_he_mbpp_T0.6{tag}.tex"
    model, temperature, benches = "Qwen/Qwen2.5-Coder-7B", 0.6, ["humaneval", "mbpp"]

    def rows(methods):
        return [{"labels": [m], "method": m, "model": model, "temperature": temperature} for m in methods]

    groups = [(None, [{"labels": ["Base"], "base": {b: _base_quality(frame, model, b, temperature, base_method)
                                                      for b in benches}}]),
              (None, rows(DISTORTIONARY)), (None, rows(NON_DISTORTIONARY))]
    table = _block_table(
        frame, groups=groups, benches=benches, metrics=["pass1", "pass10", "auroc", "tpr01"],
        first_headers=["Method"], env="table", colsep="3pt", label="tab:main-qwen-t06" + tag.replace("_", "-"),
        caption=(r"Qwen2.5-Coder-7B at $T{=}0.6$ on HumanEval and MBPP (\%)." "\n"
                 r"Base is unwatermarked Pass@k." "\n"
                 r"TPR is at FPR~$\leq 1\%$. " + _negatives_note(negatives) + "\n"
                 r"\textbf{Bold}: best per detectability column."))
    header = [
        "% Main-text table: Qwen2.5-Coder-7B, T=0.6, HumanEval and MBPP. Written by",
        f"% notebooks/paper_main_results.py (write_main_table_from_frame, negatives={negatives}).",
        f"% Base is unwatermarked {base_method} Pass@k from the same temperature.",
        "% TPR is at FPR <= 1%. Bold is the best detectability number among watermarked rows.",
    ]
    return _write_tables(path, header, [table])


def _style_rq3_ax(ax) -> None:
    """Match ``plot_grouped_bars``: large ticks, bold black spines, wide rectangle."""
    ax.tick_params(axis="x", width=1.2, length=3.5, labelsize=TICK_SIZE_X, pad=1)
    ax.tick_params(axis="y", width=1.2, length=3.5, labelsize=TICK_SIZE_Y)
    ax.grid(False)
    ax.set_box_aspect(PANEL_ASPECT)
    for spine in ax.spines.values():
        spine.set_linewidth(1.4)
        spine.set_color("black")


def _fig_legend(fig, handles, labels, ncol: int | None = None) -> None:
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=ncol or len(handles),
        frameon=False,
        fontsize=LEGEND_SIZE,
        handlelength=LEGEND_HANDLE,
        markerscale=LEGEND_MARKER,
        handletextpad=0.3,
        columnspacing=0.8,
        borderaxespad=0.2,
    )


def plot_temperature_lines(joined: pd.DataFrame, outfile: Path) -> None:
    """Mean AUROC and mean ΔPass@1 against temperature, one line per method.

    Means are over every (model, benchmark) setting in ``joined`` (18 for the
    full grid). Distortionary methods are drawn with squares and dashed lines,
    distortion-free ones with circles and solid lines.
    """
    means = joined.groupby(["algorithm", "temperature"])[["auroc", "delta_pass1"]].mean().reset_index()
    n_settings = joined.groupby(["model", "dataset", "language", "library"]).ngroups
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, PANEL_H), sharex=True, squeeze=False)
    panels = (("auroc", "AUROC (%)", 100.0), ("delta_pass1", r"$\Delta$Pass@1 (pp)", 1.0))
    for ax, (metric, ylabel, scale) in zip(axes[0], panels):
        for method in METHODS:
            series = means[means["algorithm"] == method].sort_values("temperature")
            distortionary = method in ("KGW", "SWEET")
            ax.plot(series["temperature"], series[metric] * scale, color=COLORS[method],
                    linestyle="--" if distortionary else "-", linewidth=1.8,
                    marker="s" if distortionary else "o", markersize=6, label=method, zorder=3)
        if metric == "auroc":
            ax.axhline(50.0, color="#666666", linewidth=0.8, linestyle="--", zorder=1)
            ax.set_ylim(45, 95)
            ax.set_yticks([50, 70, 90])
        else:
            ax.axhline(0.0, color="#666666", linewidth=0.9, zorder=1)
            ax.set_ylim(-10, 2)
            ax.set_yticks([0, -5, -10])
        ax.set_xticks(TEMPS, [f"{t:g}" for t in TEMPS])
        ax.set_xlabel("Temperature", fontsize=LABEL_SIZE)
        ax.set_ylabel(ylabel, fontsize=LABEL_SIZE)
        _style_rq3_ax(ax)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    _fig_legend(fig, handles, labels)
    fig.tight_layout()
    fig.savefig(outfile, bbox_inches="tight")
    fig.savefig(outfile.with_suffix(".png"), dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {outfile} (means over {n_settings} settings)")


def plot_gof_frontier(joined: pd.DataFrame, gof: pd.DataFrame, outfile: Path, temperature: float = 1.0,
                      dodge: float = 0.35) -> None:
    """Quality cost vs detectability at one temperature, native to pivot-sum arrows.

    x: mean ΔPass@1; y: mean AUROC (left) and TPR at FPR <= 1% (right), over the
    settings in ``gof`` (``load_gof_summary`` frame, clean runs). Hollow markers
    are the native detectors, filled markers the pivot-sum (GoF) detector.
    The distortion-free methods have ΔPass@1 within half a point of each other,
    so they are spread horizontally by ``dodge`` pp around their mean for
    readability; the caption should say so.
    """
    settings = set(gof["setting"])
    at_t = joined[np.isclose(joined["temperature"], temperature)].copy()
    human = " / vs human" if any(s.endswith("vs human") for s in settings) else ""
    # Same names as scripts/summarize_gof.py: "<model> / <benchmark slug> / T=<t>[ / vs human]".
    at_t["setting"] = [
        f"{r.model.split('/')[-1]} / {r.dataset + ('-' + (r.language or r.library) if (r.language or r.library) else '')}"
        f" / T={temperature:g}{human}"
        for r in at_t.itertuples()
    ]
    at_t = at_t[at_t["setting"].isin(settings)]
    quality = at_t.groupby("algorithm")["delta_pass1"].mean()
    native = at_t.groupby("algorithm")[["auroc", "tpr01"]].mean() * 100.0
    clean = gof[(gof["attack"] == "none") & (gof["detector"] == "gof-fisher")]
    pivot = clean.groupby("algorithm")[["auroc", "tpr1"]].mean()
    n_settings = len(settings)

    free = [m for m in METHODS if m in GOF_METHODS]
    centre = quality[free].mean()
    offsets = (np.arange(len(free)) - (len(free) - 1) / 2.0) * dodge
    x_pos = {m: float(quality[m]) for m in METHODS}
    x_pos.update({m: float(centre + off) for m, off in zip(free, offsets)})

    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, PANEL_H), sharex=True, squeeze=False)
    for ax, (native_col, pivot_col, ylabel, ylim, ticks) in zip(axes[0], (
        ("auroc", "auroc", "AUROC (%)", (50, 90), [50, 70, 90]),
        ("tpr01", "tpr1", r"TPR@1% FPR (%)", (0, 40), [0, 20, 40]),
    )):
        ax.axhline(native.loc["KGW", native_col], color=COLORS["KGW"], linewidth=0.9, linestyle=":", zorder=1)
        for method in METHODS:
            x, y0 = x_pos[method], native.loc[method, native_col]
            marker = "s" if method in ("KGW", "SWEET") else "o"
            ax.scatter(x, y0, marker=marker, s=40.5, facecolors="white", edgecolors=COLORS[method],
                       linewidths=1.5, zorder=4)
            if method in pivot.index:
                y1 = pivot.loc[method, pivot_col]
                if abs(y1 - y0) > 0.3:
                    ax.annotate("", xy=(x, y1), xytext=(x, y0), zorder=3,
                                arrowprops=dict(arrowstyle="-|>", color=COLORS[method], lw=1.6,
                                                shrinkA=5, shrinkB=5))
                ax.scatter(x, y1, marker=marker, s=40.5, color=COLORS[method], edgecolors="black",
                           linewidths=0.65, zorder=5)
        ax.set_ylim(*ylim)
        ax.set_yticks(ticks)
        ax.set_xlim(-9.5, 1.5)
        ax.set_xticks([-8, -4, 0])
        ax.set_xlabel(r"$\Delta$Pass@1 (pp)", fontsize=LABEL_SIZE)
        ax.set_ylabel(ylabel, fontsize=LABEL_SIZE)
        _style_rq3_ax(ax)
    handles = [Line2D([0], [0], marker="s" if m in ("KGW", "SWEET") else "o", linestyle="None",
                      markerfacecolor=COLORS[m], markeredgecolor="black", markersize=8, label=m) for m in METHODS]
    handles += [
        Line2D([0], [0], marker="o", linestyle="None", markerfacecolor="white", markeredgecolor="#444444",
               markeredgewidth=1.6, markersize=8, label="Native"),
        Line2D([0], [0], marker="o", linestyle="None", markerfacecolor="#444444", markeredgecolor="black",
               markersize=8, label="Pivot sum"),
    ]
    # Two legend rows keep the frame width aligned with the other RQ3 figures.
    _fig_legend(fig, handles, [h.get_label() for h in handles], ncol=5)
    fig.tight_layout()
    fig.savefig(outfile, bbox_inches="tight")
    fig.savefig(outfile.with_suffix(".png"), dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {outfile} (T={temperature:g}, means over {n_settings} settings)")


GOF_ANALYSIS_DIR = ROOT / "outputs" / "gof" / "analysis"
DETECTOR_STYLES = {
    "native": dict(label="Native", linestyle="--", marker="o", fill=False),
    "gof-fisher": dict(label="Pivot sum", linestyle="-", marker="o", fill=True),
    "gof-hc": dict(label="Tr-GoF", linestyle="-.", marker="^", fill=True),
    "gof-kuiper": dict(label="Kuiper", linestyle=":", marker="s", fill=True),
}


def plot_gof_by_temperature(outfile: Path, negatives: str = "human",
                            detectors: tuple = ("native", "gof-fisher")) -> None:
    """Clean AUROC and TPR@1% FPR against temperature, native vs GoF detectors.

    Means over the settings run at each temperature (``outputs/gof/summary.csv``).
    Colors are methods, line styles detectors; KGW's native mean (from
    ``load_frames``) is the grey reference line.
    """
    gof = load_gof_summary(negatives=negatives, temperature=None)
    gof = gof[gof["attack"] == "none"]
    means = gof.groupby(["algorithm", "temperature", "detector"])[["auroc", "tpr1"]].mean().reset_index()
    _, _, joined = load_frames(negatives=negatives)
    kgw = joined[joined["algorithm"] == "KGW"].groupby("temperature")[["auroc", "tpr01"]].mean() * 100.0
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, PANEL_H), sharex=True, squeeze=False)
    for ax, (col, kgw_col, ylabel, ylim, ticks) in zip(axes[0], (
        ("auroc", "auroc", "AUROC (%)", (45, 95), [50, 70, 90]),
        ("tpr1", "tpr01", r"TPR@1% FPR (%)", (0, 40), [0, 20, 40]),
    )):
        ax.plot(kgw.index, kgw[kgw_col], color="#999999", linestyle="--", linewidth=1.4, zorder=1)
        for method in GOF_METHODS:
            for det in detectors:
                style = DETECTOR_STYLES[det]
                s = means[(means["algorithm"] == method) & (means["detector"] == det)].sort_values("temperature")
                if s.empty:
                    continue
                ax.plot(s["temperature"], s[col], color=COLORS[method], linestyle=style["linestyle"], linewidth=1.8,
                        marker=style["marker"], markersize=6, zorder=3,
                        markerfacecolor=COLORS[method] if style["fill"] else "white", markeredgecolor=COLORS[method])
        ax.set_ylim(*ylim)
        ax.set_yticks(ticks)
        ax.set_xticks(TEMPS, [f"{t:g}" for t in TEMPS])
        ax.set_xlabel("Temperature", fontsize=LABEL_SIZE)
        ax.set_ylabel(ylabel, fontsize=LABEL_SIZE)
        _style_rq3_ax(ax)
    handles = [Line2D([0], [0], color=COLORS[m], linewidth=2.2, label=m) for m in GOF_METHODS]
    handles += [Line2D([0], [0], color="#444444", linestyle=DETECTOR_STYLES[d]["linestyle"], marker=DETECTOR_STYLES[d]["marker"],
                       markerfacecolor="#444444" if DETECTOR_STYLES[d]["fill"] else "white", markeredgecolor="#444444",
                       label=DETECTOR_STYLES[d]["label"]) for d in detectors]
    handles.append(Line2D([0], [0], color="#999999", linestyle="--", label="KGW (native)"))
    _fig_legend(fig, handles, [h.get_label() for h in handles])
    fig.tight_layout()
    fig.savefig(outfile, bbox_inches="tight")
    fig.savefig(outfile.with_suffix(".png"), dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {outfile}")


def plot_information_ceiling(outfile: Path, negatives: str = "human", temperature: float = 1.0,
                             detectors: tuple = ("native", "fisher", "hc", "kuiper")) -> None:
    """AUROC of watermarked samples binned by entropy budget, one panel per method.

    Reads ``outputs/gof/analysis/ceiling[_vshuman].csv`` from scripts/analyze_gof_power.py.
    If every detector climbs the same curve, the remaining gap at low entropy is
    missing information rather than aggregation.
    """
    tag = "_vshuman" if negatives == "human" else ""
    frame = pd.read_csv(GOF_ANALYSIS_DIR / f"ceiling{tag}.csv")
    frame = frame[np.isclose(frame["T"], temperature)]
    methods = [m for m in GOF_METHODS if m in set(frame["method"])]
    # Same total width as the 2-panel RQ3 figures so ``width=\linewidth`` keeps fonts matched.
    fig, axes = plt.subplots(1, len(methods), figsize=(FIG_W, PANEL_H),
                             sharey=True, squeeze=False)
    for ax, method in zip(axes[0], methods):
        panel = frame[frame["method"] == method].sort_values("bin")
        for det in detectors:
            col = f"{det}_auroc"
            if col not in panel or panel[col].isna().all():
                continue
            style = DETECTOR_STYLES["gof-" + det if det != "native" else "native"]
            ax.plot(panel["entropy_median"], panel[col] * 100.0, color=COLORS[method], linestyle=style["linestyle"],
                    marker=style["marker"], markersize=4, linewidth=1.5,
                    markerfacecolor=COLORS[method] if style["fill"] else "white", markeredgecolor=COLORS[method])
        ax.axhline(50.0, color="#666666", linewidth=0.8, linestyle="--", zorder=1)
        ax.set_xscale("log")
        lo, hi = panel["entropy_median"].min(), panel["entropy_median"].max()
        ticks_x = [t for t in (0.5, 1, 2, 5, 10, 20, 50, 100, 200) if lo / 1.5 <= t <= hi * 1.5]
        ax.xaxis.set_major_locator(FixedLocator(ticks_x))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_ylim(40, 100)
        ax.set_yticks([50, 70, 90])
        ax.set_title(method, fontsize=TITLE_SIZE)
        ax.set_xlabel("")
        if ax is axes[0, 0]:
            ax.set_ylabel("AUROC (%)", fontsize=LABEL_SIZE)
        _style_rq3_ax(ax)
    # One shared x-label avoids collisions when three panels share FIG_W.
    fig.supxlabel("Entropy per sample", fontsize=LABEL_SIZE, y=0.15)
    handles = [Line2D([0], [0], color="#444444", linestyle=DETECTOR_STYLES[k]["linestyle"], marker=DETECTOR_STYLES[k]["marker"],
                      markerfacecolor="#444444" if DETECTOR_STYLES[k]["fill"] else "white", markeredgecolor="#444444",
                      label=DETECTOR_STYLES[k]["label"])
               for k in ("native", "gof-fisher", "gof-hc", "gof-kuiper") if k.replace("gof-", "") in detectors]
    _fig_legend(fig, handles, [h.get_label() for h in handles])
    fig.tight_layout()
    fig.savefig(outfile, bbox_inches="tight")
    fig.savefig(outfile.with_suffix(".png"), dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {outfile} (T={temperature:g})")


CALIBRATION_CSV = ROOT / "outputs" / "gof" / "analysis" / "calibration_vshuman.csv"
CALIBRATION_TABLE_PATH = ROOT / "tables" / "gof_calibration_vshuman.tex"
GOF_TABLE_TPR_PATH = ROOT / "tables" / "gof_vs_native_tpr_vshuman.tex"
PAPER_FIG_DIR = ROOT / "figures"

# Appendix figure stems (PDF already in notebooks/figures/; copy into figures/).
APPENDIX_FIGURES = [
    ("bar_humaneval_vshuman", "Grouped bars: HumanEval quality and detectability (vs human)."),
    ("bar_mbpp_vshuman", "Grouped bars: MBPP quality and detectability (vs human)."),
    ("bar_ds1000_vshuman", "Grouped bars: DS-1000 NumPy quality and detectability (vs human)."),
    ("bar_hep_cpp_vshuman", "Grouped bars: HumanEvalPack C++ quality and detectability (vs human)."),
    ("bar_hep_java_vshuman", "Grouped bars: HumanEvalPack Java quality and detectability (vs human)."),
    ("bar_hep_js_vshuman", "Grouped bars: HumanEvalPack JS quality and detectability (vs human)."),
    ("gof_vs_native_vshuman", "Native vs GoF detectors (AUROC and TPR@1%) under clean and code edits."),
    ("gof_by_temperature_vshuman", "Native vs pivot-sum detectability against temperature."),
    ("gof_frontier_T1_vshuman", "T=1 quality–detectability frontier, native to pivot-sum."),
    ("information_ceiling_T1_vshuman", "Information ceiling: detectability vs entropy per sample at T=1."),
    ("temperature_lines_vshuman", "Mean AUROC and Delta Pass@1 against temperature."),
    ("sps_tradeoff", "Speculative sampling: tokens per target call vs detectability."),
    ("heatmap_qwen_T06", "Qwen2.5-Coder-7B heatmap at T=0.6."),
    ("radar_qwen", "Qwen2.5-Coder-7B radar across benchmarks."),
]


def write_calibration_table(
    path: Path = CALIBRATION_TABLE_PATH,
    csv_path: Path = CALIBRATION_CSV,
    attacks: tuple = ("none", "whitespace", "identifier_rename", "dead_code"),
) -> str:
    """Null calibration rates for GoF p-values (human negatives).

    A calibrated test rejects at rate close to the nominal level on negatives.
    EXPEdit p-values are Bonferroni-adjusted for 100 key shifts in the CSV.
    """
    frame = pd.read_csv(csv_path)
    frame = frame[frame["attack"].isin(attacks)].copy()
    test_names = {"fisher": "Pivot sum", "hc": r"Tr-GoF ($s{=}2$)", "kuiper": "Kuiper"}
    attack_names = {
        "none": "Clean",
        "whitespace": "Whitespace",
        "identifier_rename": "Rename",
        "dead_code": "Dead code",
    }
    lines = [
        "% GoF null calibration (human negatives). Written by notebooks/paper_main_results.py",
        "% (write_calibration_table) from outputs/gof/analysis/calibration_vshuman.csv.",
        "% Requires booktabs, multirow.",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{GoF null calibration on human reference solutions. "
        r"Each cell is the empirical rejection rate at nominal levels "
        r"$\alpha\in\{0.1\%,1\%,5\%\}$ (target: rate $\approx\alpha$), plus a "
        r"Kolmogorov--Smirnov $p$-value against Uniform$(0,1)$. "
        r"EXPEdit GoF scores use all $n_{\mathrm{shift}}{=}100$ rows of the "
        r"length-$100$ key table and are Bonferroni-adjusted by $\times 100$ "
        r"(native main-result tables use $50$ shifts; see "
        r"Appendix~\ref{app:main-results-setup}). "
        r"Tail extrapolation uses a generalized Pareto fit beyond the simulated "
        r"null's 99th percentile.}",
        r"\label{tab:gof-calibration}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{@{}llccccccc@{}}",
        r"\toprule",
        r"Method & $T$ & Attack & Test & $n$ & "
        r"Rate$_{0.1\%}$ & Rate$_{1\%}$ & Rate$_{5\%}$ & KS $p$ \\",
        r"\midrule",
    ]
    attack_rank = {a: i for i, a in enumerate(attacks)}
    test_rank = {"fisher": 0, "hc": 1, "kuiper": 2}
    for method in GOF_METHODS:
        block = frame[frame["method"] == method].copy()
        block["_ar"] = block["attack"].map(attack_rank)
        block["_tr"] = block["test"].map(test_rank)
        for _, row in block.sort_values(["T", "_ar", "_tr"]).iterrows():
            lines.append(
                " & ".join([
                    method,
                    f"{row['T']:g}",
                    attack_names.get(row["attack"], row["attack"]),
                    test_names.get(row["test"], row["test"]),
                    str(int(row["n"])),
                    f"{100 * row['rate_1e-3']:.2f}",
                    f"{100 * row['rate_1e-2']:.2f}",
                    f"{100 * row['rate_5e-2']:.2f}",
                    f"{row['ks_p']:.3g}",
                ]) + r" \\"
            )
        if method != GOF_METHODS[-1]:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    # Compact clean-only companion (attack=none), grouped by method/test with T columns.
    clean = frame[frame["attack"] == "none"]
    temps = sorted(clean["T"].unique())
    compact = [
        r"% Compact clean-only companion (rates in %).",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Clean-only GoF calibration (human negatives, \%). "
        r"Each triple is Rate$_{0.1\%}$ / Rate$_{1\%}$ / Rate$_{5\%}$. "
        r"Nominal targets: $0.1$ / $1$ / $5$.}",
        r"\label{tab:gof-calibration-clean}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{@{}ll" + "c" * len(temps) + "@{}}",
        r"\toprule",
        "Method & Test & " + " & ".join(rf"$T{{=}}{t:g}$" for t in temps) + r" \\",
        r"\midrule",
    ]
    for m_index, method in enumerate(GOF_METHODS):
        for t_index, test in enumerate(("fisher", "hc", "kuiper")):
            cells = []
            for t in temps:
                rows = clean[(clean["method"] == method) & (clean["test"] == test)
                             & np.isclose(clean["T"], t)]
                if rows.empty:
                    cells.append("--")
                else:
                    r = rows.iloc[0]
                    cells.append(
                        f"{100 * r['rate_1e-3']:.2f}\\,/\\,"
                        f"{100 * r['rate_1e-2']:.2f}\\,/\\,"
                        f"{100 * r['rate_5e-2']:.2f}"
                    )
            first = rf"\multirow{{3}}{{*}}{{{method}}}" if t_index == 0 else ""
            compact.append(
                f"{first} & {test_names[test]} & " + " & ".join(cells) + r" \\"
            )
        compact.append(r"\midrule" if m_index < len(GOF_METHODS) - 1 else r"\bottomrule")
    compact += [r"\end{tabular}", r"\end{table}", ""]
    text = "\n".join(lines + [""] + compact)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    print(f"Wrote {path}")
    return text


def write_gof_table_with_tpr05(
    frame: pd.DataFrame, path: Path = GOF_TABLE_TPR_PATH
) -> str:
    """Appendix GoF table: each cell is AUROC / TPR@1% / TPR@5%."""
    means = _gof_means(frame)
    wide = frame.pivot_table(index=["setting", "algorithm", "attack"], columns="detector", values="auroc")
    n_settings = frame["setting"].nunique()
    if "temperature" in frame.columns:
        temps = sorted({f"{t:g}" for t in frame["temperature"].unique()})
    else:
        temps = sorted({s.rsplit("T=", 1)[-1].split()[0] for s in frame["setting"]})
    lines = [
        "% Native vs GoF with TPR@1% and TPR@5%. Written by notebooks/paper_main_results.py",
        "% (write_gof_table_with_tpr05). Requires booktabs, multirow.",
        r"\begin{table*}[t]",
        r"\centering",
        (
            r"\caption{Native vs.\ pivot-based detection (\%), mean over "
            rf"{n_settings} settings ($T{{=}}{','.join(temps)}$, vs human). "
            r"Each cell is AUROC / TPR at FPR~$\leq 1\%$ / TPR at FPR~$\leq 5\%$. "
            r"\#$>$N counts (setting, attack) pairs where AUROC exceeds native. "
            r"\textbf{Bold}: best AUROC per method and condition.}"
        ),
        r"\label{tab:gof-vs-native-tpr}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.5pt}",
        r"\begin{tabular}{@{}ll" + "c" * len(GOF_ATTACKS) + "c@{}}",
        r"\toprule",
        "Method & Detector & " + " & ".join(label for _, label in GOF_ATTACKS) + r" & \#$>$N \\",
        r"\midrule",
    ]
    for m_index, method in enumerate(GOF_METHODS):
        best = {
            attack: max(means.loc[(method, d, attack), "auroc"] for d, _ in GOF_DETECTORS)
            for attack, _ in GOF_ATTACKS
        }
        for d_index, (detector, label) in enumerate(GOF_DETECTORS):
            cells = []
            for attack, _ in GOF_ATTACKS:
                auroc, tpr1, tpr5 = means.loc[(method, detector, attack), ["auroc", "tpr1", "tpr5"]]
                auroc_text = _bold(f"{auroc:.1f}", np.isclose(auroc, best[attack]))
                cells.append(f"{auroc_text}\\,/\\,{tpr1:.1f}\\,/\\,{tpr5:.1f}")
            if detector == "native":
                wins = "--"
            else:
                rows = wide.xs(method, level="algorithm")
                wins = str(int((rows[detector] > rows["native"]).sum()))
            first = rf"\multirow{{{len(GOF_DETECTORS)}}}{{*}}{{{method}}}" if d_index == 0 else ""
            lines.append(f"{first} & {label} & " + " & ".join(cells) + f" & {wins} \\\\")
        lines.append(r"\midrule" if m_index < len(GOF_METHODS) - 1 else r"\bottomrule")
    lines += [r"\end{tabular}", r"\end{table*}", ""]
    text = "\n".join(lines)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    print(f"Wrote {path}")
    return text


APPENDIX_MAIN_SETUP = r"""
\subsection*{Experimental setup for the main-result tables}
\label{app:main-results-setup}

\paragraph{How the tables are organized.}
We split the full quality--detectability matrix so that each table is readable
on one page.
Every table below is for \emph{one} model and \emph{one} decoding temperature,
and reports \emph{exactly two} benchmarks side by side:
HumanEval with MBPP; DS-1000 (NumPy) with HumanEvalPack C++; and
HumanEvalPack Java with HumanEvalPack JavaScript.
(For HumanEvalPack the two columns are languages of the same suite rather than
two datasets.)
The three models are Qwen2.5-Coder-7B, OpenCoder-1.5B-Instruct, and
StarCoder2-7B; the three temperatures are $T\in\{0.2,0.6,1.0\}$.
Within each table, rows are Base, then the distortionary methods (KGW, SWEET),
then SynthID, Unbiased, and EXPEdit.
Each watermarked cell reports Pass@$1$, Pass@$10$ (when defined), AUROC, and
TPR at FPR~$\leq 1\%$\,/\,$\leq 5\%$ (\%).
\textbf{Bold} marks the best detectability entry in each column among
watermarked rows.

\paragraph{What the Base row is.}
Base is the \emph{unwatermarked} Pass@$k$ from the Unbiased generation caches
at the same model and temperature, under the shared nucleus protocol
($\mathrm{top\text{-}}p{=}0.95$, no top-$k$).
It is \emph{not} a per-method matched control.
For KGW, SWEET, Unbiased, and EXPEdit the watermarked sampler matches that
protocol, so Base is the right quality reference.
SynthID uses a different sampler (below); its Pass@$k$ gap versus Base mixes
sampler truncation with any watermark effect and should not be read as
tournament distortion.

\paragraph{Shared decoding and evaluation protocol.}
Unless a method overrides a knob below, every run uses
$n{=}20$ samples per task, nucleus sampling with $\mathrm{top\text{-}}p{=}0.95$,
at most $200$ new tokens, completion-mode prompts, and \texttt{bfloat16}
weights on GPU.
Detectability scores the stop-truncated completion body only (first sample
per task); Pass@$k$ reassembles the program (stub/prompt + body) before
execution.

\paragraph{Detectability metrics and the target-FPR rule.}
Negatives for all ROC-style metrics are human-written reference solutions
(one per task; $N_{\mathrm{neg}}$ equals the benchmark size when every
reference is scorable---$164$ on HumanEval / HumanEvalPack, $257$ on MBPP,
$220$ on DS-1000 NumPy).
AUROC is threshold-free.
TPR uses MarkLLM's \emph{target-FPR} rule: on the pooled score list, choose the
most permissive threshold whose empirical FPR on the human negatives is
$\le$ the target ($1\%$ or $5\%$).
With $164$ negatives, FPR~$\le 1\%$ admits at most one false positive
($\approx 0.61\%$).
Empty or too-short bodies (and any completion the detector marks
\texttt{invalid}, e.g.\ shorter than the method's $n$-gram / prefix) are
\emph{skipped}, never scored with a dummy value; a task contributes to TPR /
AUROC only when both the watermarked body and the paired negative are
scorable.
The TPR denominator is therefore that method-specific scored count $N$, which
can be $<N_{\mathrm{task}}$ (e.g.\ Qwen HumanEval at $T{=}0.2$: KGW $N{=}137$,
SWEET $N{=}43$, Unbiased $N{=}159$, EXPEdit $N{=}164$).
AUROC below $50\%$ is reported as computed: it means human negatives scored
\emph{more} watermark-like than the watermarked completions under that
detector (no usable signal). Scores are \emph{not} inverted to force
AUROC~$\ge 50$.

\paragraph{KGW.}
Kirchenbauer et al.\ green-list bias with green-list fraction
$\gamma{=}0.5$, logit boost $\delta{=}2.0$, hash-seeded green lists from a
prefix of length $1$, left window, and time-based $f$-scheme.
The native detector's reference $z$-score threshold is $4.0$ (the metrics
in these tables are ROC-based, not that fixed cut).

\paragraph{SWEET.}
Same green-list geometry as KGW ($\gamma{=}0.5$, $\delta{=}2.0$,
prefix length $1$, $z$-threshold $4.0$), plus SWEET's entropy gate:
watermarking is applied only when the next-token entropy exceeds $0.9$.
\emph{Failure case:} StarCoder2-7B on HumanEvalPack JavaScript collapses at
every temperature (Pass@$1$ about half of Base at $T{=}0.2$; AUROC
$28$--$57$).
We flag it as a method$\times$model$\times$language failure (entropy gate and/or
JS tokenization / stop behaviour) rather than a representative SWEET point.

\paragraph{SynthID.}
Non-distortionary tournament watermark with Bernoulli $g$-values,
$n$-gram length $5$, mean detector, and decision threshold $0.52$.
Terminology (matches the implementation): the config holds a list of
$30$ keys---one key per tournament \emph{layer}---so the watermarking depth
is $d{=}30$; $\mathrm{num\_leaves}{=}2$ is the match arity of each layer
(binary tournament), \emph{not} the depth.
(The GoF binomial PIT therefore uses $\mathrm{Binomial}(d{=}30,\tfrac12)$,
not $d{=}2$; see Appendix~\ref{app:gof}.)
To match the reference SynthID sampling setup we (i)~restrict the tournament
to the top-$k{=}40$ tokens of the tempered distribution and (ii)~turn nucleus
sampling \emph{off} ($\mathrm{top\text{-}}p{=}1$) so top-$k$ is not composed
with a second truncation; the matched unwatermarked half of each SynthID cache
uses the same top-$k$/no-nucleus settings.
Every sequence uses its own key offset.
Under that matched control, mean $\Delta$Pass@$1$
(watermarked $-$ matched unwatermarked) stays near zero at every temperature
($\approx -0.2$\,pp over the $18$ model$\times$benchmark cells).
The growing gap versus the Base row at high $T$ (mean $\Delta$Pass@$1$
$-0.2$, $-1.5$, $-5.3$\,pp at $T{=}0.2,0.6,1$) is a top-$k$ sampler effect,
not evidence that the tournament is distortionary.

\paragraph{EXPEdit.}
Edit-distance / Gumbel-max watermark.
Native detectability in \emph{these} tables uses pseudo-sequence length
$100$ and $n_{\mathrm{shift}}{=}50$ detection key-shift runs (defaults in the
broader literature are often $256$ and $100$), with $p$-threshold $0.2$ and no
top-$k$ truncation of the sampler.
Fewer shifts reduce detector cost on long code; we did \emph{not} ablate
$50$ vs.\ $100$ shifts for AUROC / target-FPR TPR, so we do not claim equal
power.
(The GoF appendix is a separate pipeline: it scores all
$n_{\mathrm{shift}}{=}100$ rows of the length-$100$ key table and
Bonferroni-adjusts calibration by $\times 100$; see Appendix~\ref{app:gof}.)

\paragraph{Unbiased.}
Delta-reweight (inverse-CDF) unbiased watermark: grid size $10$, context
prefix length $5$, and detection $p$-threshold $5{\times}10^{-4}$.
Delta-reweight preserves the \emph{next-token} distribution in expectation
over the secret randomness: $\mathbb{E}_E[R_E(P)]=P$ at every step.
We set $\mathrm{ignore\_history}{=}0$ for both generation and detection, so
the skip-on-repeat rule is \emph{on}: when a context hash repeats, that step
is left un-reweighted (generation) / dropped from the LLR sum (detection).
This is the canonical sequence-level unbiased setting; the GoF pivot extractor
likewise keeps only the first visit to each context.
Pass@$1$ remains close to Base in the tables below.
""".strip()


def write_appendix_main_tables(negatives: str = "human") -> str:
    """Full appendix main results: Pass@k + AUROC + TPR@1%/5% at T in {0.2, 0.6, 1.0}.

    Writes ``tables/appendix_main_results[_vshuman].tex`` and regenerates the
    per-temperature ``detectability_quality_T*`` files with the combined TPR cell.
    """
    tag = _negatives_tag(negatives)
    frame = load_table_frame(negatives)
    path = TABLE_DIR / f"appendix_main_results{tag}.tex"
    temps = (0.2, 0.6, 1.0)
    pairs = [
        (("humaneval", "mbpp"), "HumanEval and MBPP", "py"),
        (("ds1000", "cpp"), "DS-1000 NumPy and HumanEvalPack C++", "dscpp"),
        (("java", "js"), "HumanEvalPack Java and JavaScript", "javajs"),
    ]
    tables = []
    for temperature in temps:
        # Also refresh the standalone per-temperature file.
        write_per_model_tables(frame, temperature=temperature, negatives=negatives)
        t_tag = f"{temperature:g}".replace(".", "")
        for model, _label, short in TABLE_MODELS:
            for benches, name, pair_tag in pairs:
                def rows(methods, model=model, temperature=temperature):
                    return [{"labels": [m], "method": m, "model": model, "temperature": temperature}
                            for m in methods]

                base = {b: _base_quality(frame, model, b, temperature) for b in benches}
                groups = [
                    (None, [{"labels": ["Base"], "base": base}]),
                    (None, rows(DISTORTIONARY)),
                    (None, rows(NON_DISTORTIONARY)),
                ]
                tables.append(_block_table(
                    frame, groups=groups, benches=list(benches),
                    metrics=["pass1", "pass10", "auroc", "tpr"],
                    first_headers=["Method"], env="table", colsep="2.5pt",
                    label=f"tab:app-t{t_tag}-{short}-{pair_tag}" + tag.replace("_", "-"),
                    caption=(
                        rf"{TABLE_MODEL_TITLES[model]} at $T{{=}}{temperature:g}$: {name} (\%)." "\n"
                        r"Base is Unbiased unwatermarked Pass@k "
                        r"($\mathrm{top\text{-}}p{=}0.95$; not SynthID-matched)." "\n"
                        r"TPR is at FPR~$\leq 1\%$ / $\leq 5\%$ on scorable bodies only. "
                        + _negatives_note(negatives) + "\n"
                        r"\textbf{Bold}: best per detectability number."
                    ),
                ))
    header = [
        "% Appendix main results: Pass@k, AUROC, TPR@1% / TPR@5% at T=0.2, 0.6, 1.0.",
        f"% Written by notebooks/paper_main_results.py (write_appendix_main_tables, negatives={negatives}).",
        "% Detectability: outputs/detectability/clean/ (fpr0.01 and fpr0.05). AUROC is threshold-free.",
        "% SynthID rows are the top-k 40, no-nucleus runs with one key per sample.",
        "% TPR column is TPR at FPR <= 1% / TPR at FPR <= 5%.",
        "% Scores are percentages, two decimals. Detect uses --detect_sample_index 0.",
        "% Requires: \\usepackage{booktabs,multirow}",
        "",
        APPENDIX_MAIN_SETUP,
    ]
    return _write_tables(path, header, tables)


def write_figure_wrapper(stem: str, caption: str, label: str | None = None) -> Path:
    """Write ``figures/<stem>.tex`` wrapping ``figures/<stem>.pdf``."""
    PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
    label = label or f"fig:{stem.replace('_', '-')}"
    text = "\n".join([
        f"% Auto wrapper for appendix figure {stem}.",
        r"\begin{figure}[t]",
        r"\centering",
        rf"\includegraphics[width=\linewidth]{{figures/{stem}.pdf}}",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\end{figure}",
        "",
    ])
    out = PAPER_FIG_DIR / f"{stem}.tex"
    out.write_text(text)
    return out


def copy_appendix_figures() -> list[Path]:
    """Copy selected PDFs from notebooks/figures/ into figures/ and write .tex wrappers."""
    written = []
    PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
    for stem, caption in APPENDIX_FIGURES:
        src = FIG_DIR / f"{stem}.pdf"
        if not src.exists():
            print(f"Skip missing figure {src}")
            continue
        dst = PAPER_FIG_DIR / f"{stem}.pdf"
        dst.write_bytes(src.read_bytes())
        written.append(write_figure_wrapper(stem, caption))
        print(f"Copied {src.name} -> {dst}")
    return written


def build_appendix_assets(negatives: str = "human") -> None:
    """Regenerate appendix tables and copy appendix figures into ``tables/`` / ``figures/``."""
    tag = _negatives_tag(negatives)
    frame = load_table_frame(negatives)
    write_appendix_main_tables(negatives=negatives)
    write_clean_detect_quality_tables(frame, temperature=0.2, negatives=negatives)
    write_temperature_ablation_tables(frame, temperatures=(0.2, 1.0), negatives=negatives)
    write_main_table_from_frame(frame, negatives=negatives)
    write_calibration_table()
    gof = load_gof_summary(negatives=negatives, temperature=1.0)
    write_gof_table(gof, path=TABLE_DIR / f"gof_vs_native{tag}.tex")
    write_gof_table_with_tpr05(gof, path=TABLE_DIR / f"gof_vs_native_tpr{tag}.tex")
    write_sps_mws_mse_table()  # Unbiased overlays g4_*_ignore_history0 when present
    write_sps_table(load_sps())
    copy_appendix_figures()
    print("Appendix assets ready.")


def main() -> None:
    quality, detect, joined = load_frames()
    _warn_unmatched(quality, detect, joined)
    write_main_table(quality, detect)
    plot_heatmaps(quality, detect, FIG_DIR / "heatmap_qwen_T06.pdf")
    plot_radar(joined, FIG_DIR / "radar_qwen.pdf")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "appendix":
        build_appendix_assets(negatives="human")
    else:
        main()
