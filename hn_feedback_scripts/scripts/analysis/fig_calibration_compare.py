"""
fig_calibration_compare.py
==========================
One figure that compares two detectors on the HOLDOUT half of the HN test set as grouped columns:
TPR in 5 groups on the left (all AI texts, mode new, mode edit, Phi-4-mini, Qwen3-4B) and FPR on human
texts on the right (its own 0-2 % axis, with the 1 % target marked), each value with its 95 % bootstrap CI. If outputs/predictions/<run>__hn_testset.parquet
exists, the holdout AUROC is added to the legend.

Runs on: local (no GPU, a few seconds)
Input  : outputs/reports/calibration/<run>__calibration.json   (step 7.1, one per run)
         outputs/predictions/<run>__hn_testset.parquet         (step 5.5, optional: AUROC in the legend)
Output : <FIGURES_DIR>/calibration_compare.png (300 dpi) and .pdf;
         with --copy also report/figures/

Usage:
  python scripts/analysis/fig_calibration_compare.py
  python scripts/analysis/fig_calibration_compare.py --runs B_ratio3_weighted perplexity --copy
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
import numpy as np                                    # noqa: E402
from matplotlib.ticker import PercentFormatter        # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as C                                    # noqa: E402

REPO = Path(__file__).resolve().parents[2]
SERIES = ["#257de0", "#f47230"]                       # same order as plots.py: first run blue, second orange
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
LABELS = {"B_ratio3_weighted": "RoBERTa B (fine-tuned)", "perplexity": "Perplexity GPT-2 (zero-shot)"}

# TPR column groups, left to right: (label under the group, function that picks the entry from the holdout block)
GROUPS = [
    ("All AI texts", lambda h: h["tpr_all"]),
    ("Mode = new\n(fully AI-written)", lambda h: h["tpr_by_mode"].get("new")),
    ("Mode = edit\n(AI-polished)", lambda h: h["tpr_by_mode"].get("edit")),
    ("Phi-4-mini\n(both modes)", lambda h: h["tpr_by_generator"].get("microsoft/Phi-4-mini-instruct")),
    ("Qwen3-4B\n(both modes)", lambda h: h["tpr_by_generator"].get("Qwen/Qwen3-4B-Instruct-2507")),
]


def load(run):
    path = Path(C.REPORTS_DIR) / "calibration" / f"{run}__calibration.json"
    if not path.exists():
        sys.exit(f"ERROR: {path} not found - run scripts/analysis/calibrate.py --run {run} first")
    d = json.loads(path.read_text(encoding="utf-8"))
    return d["holdout"], d["threshold"], d.get("target_fpr", 0.01)


def entry(d):
    """(value, err_low, err_high) of one {value, ci_low, ci_high} entry; NaN when missing."""
    if not d or d.get("value") is None:
        return np.nan, 0.0, 0.0
    v = d["value"]
    return v, max(v - d["ci_low"], 0.0), max(d["ci_high"] - v, 0.0)


def holdout_auroc(run):
    """AUROC on the holdout half from the prediction file (rank formula), or None when the file is missing."""
    path = Path(C.PREDICTIONS_DIR) / f"{run}__hn_testset.parquet"
    if not path.exists():
        return None
    import pandas as pd
    df = pd.read_parquet(path, columns=None)
    if "split" in df.columns:
        df = df[df["split"] == "holdout"]
    ranks = df["score"].rank(method="average").to_numpy()
    pos = (df["label"] == 1).to_numpy()
    n1, n0 = pos.sum(), (~pos).sum()
    if n1 == 0 or n0 == 0:
        return None
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs=2, default=["B_ratio3_weighted", "perplexity"],
                    help="two runs with a calibration JSON (default: B_ratio3_weighted perplexity)")
    ap.add_argument("--copy", action="store_true", help="also copy the PNG and PDF to report/figures/")
    args = ap.parse_args()

    data = {r: load(r) for r in args.runs}

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, (ax, ax_f) = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw={"width_ratios": [4.2, 1.1], "wspace": 0.18})
    target = data[args.runs[0]][2]
    w = 0.8 / len(args.runs)

    def columns(axis, picks, fmt, gap):
        """Grouped columns for every run, CI whiskers and a value label; returns the highest whisker."""
        x = np.arange(len(picks))
        top = 0.0
        for j, run in enumerate(args.runs):
            vals = [entry(pick(data[run][0])) for pick in picks]
            v = np.array([e[0] for e in vals])
            lo = np.array([e[1] for e in vals])
            hi = np.array([e[2] for e in vals])
            pos = x - 0.4 + w * (j + 0.5)
            axis.bar(pos, v, width=w * 0.88, color=SERIES[j], label=labels[run], zorder=2)
            axis.errorbar(pos, v, yerr=np.vstack([lo, hi]), fmt="none", ecolor=INK, elinewidth=1, capsize=3, zorder=3)
            for xi, val, up in zip(pos, v, v + hi):
                if not np.isnan(val):
                    axis.text(xi, up + gap, fmt(val), ha="center", va="bottom", fontsize=9.5, color=INK)
            top = max(top, np.nanmax(v + hi))
        return top

    def tidy(axis):
        for s_ in ("top", "right"):
            axis.spines[s_].set_visible(False)
        for s_ in ("left", "bottom"):
            axis.spines[s_].set_color(AXIS)
        axis.tick_params(axis="y", colors=INK2, labelsize=10)
        axis.tick_params(axis="x", length=0, pad=8)
        axis.grid(axis="y", color=GRID, lw=0.8, zorder=0)
        axis.set_axisbelow(True)

    labels = {}
    for run in args.runs:
        auc = holdout_auroc(run)
        labels[run] = LABELS.get(run, run) + (f" (AUROC {auc:.3f})" if auc is not None else "")

    # left: 5 TPR groups
    top = columns(ax, [pick for _, pick in GROUPS], lambda v: f"{100 * v:.1f} %", 0.012)
    ax.set_xticks(np.arange(len(GROUPS)), [g for g, _ in GROUPS], fontsize=10, color=INK)
    ax.set_ylim(0, top * 1.15)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_title("True positive rate on AI texts (higher is better)", fontsize=11, color=INK, loc="left")
    tidy(ax)

    # right: FPR on its own scale
    top_f = columns(ax_f, [lambda h: h["fpr"]], lambda v: f"{100 * v:.2f} %", 0.0004)
    ax_f.axhline(target, color=INK2, lw=1, ls="--", zorder=1)
    ax_f.text(-0.58, target, f"target {100 * target:.0f} %", ha="left", va="bottom", fontsize=9, color=INK2)
    ax_f.set_xticks([0], ["Human texts"], fontsize=10, color=INK)
    ax_f.set_xlim(-0.6, 0.6)
    ax_f.set_ylim(0, max(top_f, target) * 1.35)
    ax_f.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
    ax_f.set_title("False positive rate\n(lower is better)", fontsize=11, color=INK, loc="left")
    tidy(ax_f)

    thr = " · ".join(f"{LABELS.get(r, r)}: threshold {data[r][1]:.3f}" for r in args.runs)
    fig.suptitle("Detectors on the HN test set, holdout half (95 % CI)", x=0.01, ha="left",
                 fontsize=13, fontweight="bold", color=INK)
    fig.text(0.01, 0.905, thr, ha="left", fontsize=9, color=INK2)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, fontsize=10,
               bbox_to_anchor=(0.5, -0.01))
    fig.subplots_adjust(left=0.06, right=0.98, top=0.82, bottom=0.2)

    out_dir = Path(C.FIGURES_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    outs = [out_dir / "calibration_compare.png", out_dir / "calibration_compare.pdf"]
    fig.savefig(outs[0], dpi=300)
    fig.savefig(outs[1])
    plt.close(fig)
    for p in outs:
        print(f"Saved {p}")
    if args.copy:
        dst = REPO / "report" / "figures"
        dst.mkdir(parents=True, exist_ok=True)
        for p in outs:
            shutil.copy2(p, dst / p.name)
            print(f"Copied to {dst / p.name}")


if __name__ == "__main__":
    main()
