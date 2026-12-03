"""
compare_runs.py
==================
COMPARISON OF SEVERAL RUNS on the same evaluation data
(e.g. run A ratio 1:1 vs run B ratio 1:3 + class weight vs run C ratio 1:3 + oversampling).

Input : two or more predictions parquet files (columns `label`, `score`)
Output: outputs/reports/compare/<name>.csv / .md  — one row per run
        outputs/reports/compare/<name>_roc.png     — ROC curves (log-scale FPR axis)

Usage:
  python scripts/detector/compare_runs.py --name raid_val \
      --preds outputs/predictions/A_ratio1__raid_val.parquet \
              outputs/predictions/B_ratio3_weighted__raid_val.parquet \
              outputs/predictions/C_ratio3_oversample__raid_val.parquet
"""

import argparse
import glob
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import pandas as pd               # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as C                             # noqa: E402
from src.metrics import roc_points, summarize  # noqa: E402

OUT_DIR = C.REPORTS_DIR / "compare"


def parse_args():
    p = argparse.ArgumentParser(description="Compare several detector runs.")
    p.add_argument("--preds", nargs="+", required=True)
    p.add_argument("--labels", nargs="*", default=None, help="display names (default: run name from file)")
    p.add_argument("--name", default="comparison")
    p.add_argument("--target_fpr", type=float, default=C.TARGET_FPR)
    return p.parse_args()


def expand(patterns):
    """Expand wildcards here, because Windows PowerShell passes '*' to Python unexpanded."""
    files = []
    for pat in patterns:
        hits = sorted(glob.glob(pat)) if glob.has_magic(pat) else [pat]
        if not hits:
            sys.exit(f"ERROR: no file matches {pat}")
        files += hits
    return files


def main():
    args = parse_args()
    args.preds = expand(args.preds)
    print("Comparing:", *args.preds, sep="\n  ")
    if args.labels and len(args.labels) != len(args.preds):
        sys.exit("ERROR: --labels must have the same length as --preds")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    key = f"at_fpr_{args.target_fpr:g}"

    rows = []
    fig, ax = plt.subplots(figsize=(6, 5))
    for i, path in enumerate(args.preds):
        df = pd.read_parquet(path)
        run = args.labels[i] if args.labels else Path(path).stem.split("__")[0]
        s = summarize(df["label"], df["score"], args.target_fpr, probs=df["prob"] if "prob" in df.columns else None)
        rows.append({
            "run": run,
            "n": s["n"],
            "auroc": s["auroc"],
            "average_precision": s["average_precision"],
            f"tpr@fpr={args.target_fpr:g}": s[key]["tpr"],
            "threshold": s[key]["threshold"],
            "f1@0.5": s["at_0.5"]["f1"],
            "fpr@0.5": s["at_0.5"]["fpr"],
        })
        fpr, tpr = roc_points(df["label"], df["score"])
        ax.plot(fpr, tpr, label=f"{run} (AUROC {s['auroc']:.3f})")

    table = pd.DataFrame(rows).sort_values("auroc", ascending=False)
    table.to_csv(OUT_DIR / f"{args.name}.csv", index=False)
    md = [f"# Run comparison: {args.name}", "",
          table.to_markdown(index=False, floatfmt=".4f")]
    (OUT_DIR / f"{args.name}.md").write_text("\n".join(md), encoding="utf-8")

    ax.axvline(args.target_fpr, linestyle="--", linewidth=1, color="grey")
    ax.set_xscale("log")
    ax.set_xlim(1e-4, 1)
    ax.set_xlabel("False positive rate (log scale)")
    ax.set_ylabel("True positive rate")
    ax.set_title(f"ROC — {args.name}")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"{args.name}_roc.png", dpi=150)

    print(table.to_string(index=False))
    print(f"\nWritten: {OUT_DIR / (args.name + '.md')}, .csv, _roc.png")


if __name__ == "__main__":
    main()
