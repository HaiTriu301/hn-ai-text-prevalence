"""
evaluate.py
==============
EVALUATION OF ONE RUN: metrics for a single predictions file.

Input : predictions parquet with columns `label` (0 human / 1 AI) and `score`
        (optional: `model`, `domain`, `n_words` for breakdowns)
Output: outputs/reports/eval/<name>.json and <name>.md
  - overall: AUROC, average precision, metrics at threshold 0.5
  - metrics at the threshold that gives FPR = TARGET_FPR on human texts
    (the same rule we will use on Hacker News)
  - breakdown at that threshold by generator model, domain and length bucket

Usage:
  python scripts/detector/evaluate.py --pred outputs/predictions/A_ratio1__raid_val.parquet
  python scripts/detector/evaluate.py --pred file.parquet --target_fpr 0.01 --name my_eval
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as C                                    # noqa: E402
from src.metrics import breakdown, summarize          # noqa: E402

OUT_DIR = C.REPORTS_DIR / "eval"


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate one predictions file.")
    p.add_argument("--pred", required=True)
    p.add_argument("--name", default=None, help="report name (default: file name)")
    p.add_argument("--target_fpr", type=float, default=C.TARGET_FPR)
    return p.parse_args()


def fmt(x):
    return f"{x:.4f}" if isinstance(x, float) else str(x)


def main():
    args = parse_args()
    df = pd.read_parquet(args.pred)
    for col in ("label", "score"):
        if col not in df.columns:
            sys.exit(f"ERROR: column '{col}' missing in {args.pred}")
    name = args.name or Path(args.pred).stem
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    summary = summarize(df["label"], df["score"], args.target_fpr)
    key = f"at_fpr_{args.target_fpr:g}"
    thr = summary[key]["threshold"] if key in summary else 0.5

    tables = {}
    if "model" in df.columns:
        tables["by_model"] = breakdown(df, "model", thr)
    if "domain" in df.columns:
        tables["by_domain"] = breakdown(df, "domain", thr)
    if "n_words" in df.columns:
        df["length_bucket"] = pd.cut(df["n_words"], bins=C.LENGTH_BUCKETS, right=False).astype(str)
        tables["by_length"] = breakdown(df, "length_bucket", thr)

    # JSON (machine-readable, used by compare_runs.py if needed)
    result = {"name": name, "pred_file": str(args.pred), "target_fpr": args.target_fpr,
              "summary": summary, **{k: v.to_dict(orient="records") for k, v in tables.items()}}
    (OUT_DIR / f"{name}.json").write_text(json.dumps(result, indent=2, default=float), encoding="utf-8")

    # Markdown (human-readable)
    s = summary
    lines = [f"# Evaluation: {name}", "", f"Predictions: `{args.pred}`", "",
             f"- Rows: {s['n']:,} (human {s['n_human']:,} / AI {s['n_ai']:,})",
             f"- AUROC: {fmt(s['auroc'])}",
             f"- Average precision: {fmt(s['average_precision'])}", ""]
    for label, block in (("threshold 0.5", s["at_0.5"]), (f"FPR = {args.target_fpr:g}", s.get(key))):
        if block:
            lines += [f"## At {label} (threshold = {block['threshold']:.4f})", "",
                      "| TPR | FPR | Precision | F1 | Accuracy |", "|---|---|---|---|---|",
                      f"| {fmt(block['tpr'])} | {fmt(block['fpr'])} | {fmt(block['precision'])} | "
                      f"{fmt(block['f1'])} | {fmt(block['accuracy'])} |", ""]
    for tname, table in tables.items():
        lines += [f"## {tname} (flag_rate at FPR-calibrated threshold)", "",
                  table.to_markdown(index=False, floatfmt=".4f"), ""]
    (OUT_DIR / f"{name}.md").write_text("\n".join(lines), encoding="utf-8")

    print("\n".join(lines[:8]))
    if key in s:
        print(f"TPR at FPR={args.target_fpr:g}: {fmt(s[key]['tpr'])}  (threshold {s[key]['threshold']:.4f})")
    print(f"Reports: {OUT_DIR / (name + '.md')}  and  .json")


if __name__ == "__main__":
    main()
