"""
compare_pair.py
===============
EVALUATION ONLY: decide whether detector A is really better than detector B on the SAME evaluation set,
or whether the gap is within noise.

Why: tpr@fpr=0.01 is set by only ~1 % of the human texts (≈ 10 texts on the RAID val set), so two
detectors can swap places from one training run to the next. This script reports
  1. paired bootstrap 95 % confidence intervals of the DIFFERENCE (B - A), resampling whole sources
     (one human text + its AI versions together, as they are not independent)
  2. metrics over the whole low-FPR region instead of a single point:
     TPR at FPR = 0.1 % / 0.5 % / 1 % / 2 % / 5 %, and partial AUROC up to FPR 1 % and 5 %
  3. per-domain FPR and TPR at each detector's global FPR = 1 % threshold
     (the `reddit` domain is the closest to Hacker News comments)
A difference is "clear" only when its 95 % interval does not contain 0.

Input : two prediction files with the same rows (columns id, label, score; source_id and domain if present)
Output: outputs/reports/compare/<name>.md  and  <name>.csv

Usage:
  python scripts/detector/compare_pair.py --a "$S/outputs/predictions/A_ratio1__raid13_val.parquet" \
      --b "$S/outputs/predictions/B_ratio3_weighted__raid13_val.parquet" --name A_vs_B
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as C                                              # noqa: E402
from src.metrics import rates_at_threshold, threshold_at_fpr    # noqa: E402

FPRS = [0.001, 0.005, 0.01, 0.02, 0.05]
PAUC_MAX = [0.01, 0.05]
OUT_DIR = C.REPORTS_DIR / "compare"


def parse_args():
    p = argparse.ArgumentParser(description="Paired comparison of two detectors with bootstrap CIs.")
    p.add_argument("--a", required=True, help="prediction file of detector A")
    p.add_argument("--b", required=True, help="prediction file of detector B")
    p.add_argument("--name_a", default=None)
    p.add_argument("--name_b", default=None)
    p.add_argument("--name", default=None, help="report name (default: <a>_vs_<b>)")
    p.add_argument("--rounds", type=int, default=C.BOOTSTRAP_ROUNDS)
    p.add_argument("--target_fpr", type=float, default=C.TARGET_FPR)
    p.add_argument("--seed", type=int, default=C.SEED)
    return p.parse_args()


def metrics(y, s) -> dict:
    """Low-FPR metrics of one detector on one (re)sample."""
    out = {}
    for f in FPRS:
        out[f"tpr@fpr={f:g}"] = rates_at_threshold(y, s, threshold_at_fpr(y, s, f))["tpr"]
    for m in PAUC_MAX:
        out[f"pauc@fpr<={m:g}"] = roc_auc_score(y, s, max_fpr=m)   # McClish-standardised: 0.5 = random, 1 = perfect
    out["auroc"] = roc_auc_score(y, s)
    return out


def load_pair(path_a, path_b):
    a, b = pd.read_parquet(path_a), pd.read_parquet(path_b)
    for name, df in (("--a", a), ("--b", b)):
        missing = {"id", "label", "score"} - set(df.columns)
        if missing:
            sys.exit(f"ERROR: {name} file lacks columns {sorted(missing)}")
    keep = [c for c in ("id", "label", "score", "source_id", "domain") if c in a.columns]
    m = a[keep].merge(b[["id", "label", "score"]], on="id", suffixes=("_a", "_b"))
    if len(m) != len(a) or len(m) != len(b):
        sys.exit(f"ERROR: the two files do not contain the same rows ({len(a)} vs {len(b)}, {len(m)} shared ids).")
    if (m["label_a"] != m["label_b"]).any():
        sys.exit("ERROR: labels differ between the two files for the same ids.")
    return m.rename(columns={"label_a": "label"}).drop(columns="label_b")


def main():
    args = parse_args()
    name_a = args.name_a or Path(args.a).stem.split("__")[0]
    name_b = args.name_b or Path(args.b).stem.split("__")[0]
    name = args.name or f"{name_a}_vs_{name_b}"
    df = load_pair(args.a, args.b)
    y, sa, sb = df["label"].to_numpy(), df["score_a"].to_numpy(), df["score_b"].to_numpy()
    print(f"{len(df):,} shared rows (human {(y == 0).sum():,} / AI {(y == 1).sum():,})")

    # 1) point estimates
    ma, mb = metrics(y, sa), metrics(y, sb)

    # 2) paired cluster bootstrap: resample sources, keep every row of a sampled source
    groups = df["source_id"].to_numpy() if "source_id" in df.columns else df["id"].to_numpy()
    rows_of = [ix for ix in pd.Series(np.arange(len(df))).groupby(groups).indices.values()]
    rng = np.random.default_rng(args.seed)
    diffs = {k: [] for k in ma}
    for _ in range(args.rounds):
        pick = rng.integers(0, len(rows_of), len(rows_of))
        idx = np.concatenate([rows_of[i] for i in pick])
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        da, db = metrics(yy, sa[idx]), metrics(yy, sb[idx])
        for k in diffs:
            diffs[k].append(db[k] - da[k])

    rows = []
    for k in ma:
        d = np.asarray(diffs[k])
        lo, hi = np.percentile(d, [2.5, 97.5])
        verdict = (f"{name_b} better" if lo > 0 else f"{name_a} better" if hi < 0 else "no clear difference")
        rows.append({"metric": k, name_a: ma[k], name_b: mb[k], "diff (b - a)": mb[k] - ma[k],
                     "ci_low": lo, "ci_high": hi, "P(b > a)": float((d > 0).mean()), "verdict": verdict})
    table = pd.DataFrame(rows)

    # 3) per-domain FPR / TPR at each detector's global FPR = target threshold
    dom = None
    if "domain" in df.columns:
        ta = threshold_at_fpr(y, sa, args.target_fpr)
        tb = threshold_at_fpr(y, sb, args.target_fpr)
        recs = []
        for d, part in df.groupby("domain"):
            yy = part["label"].to_numpy()
            ra = rates_at_threshold(yy, part["score_a"].to_numpy(), ta)
            rb = rates_at_threshold(yy, part["score_b"].to_numpy(), tb)
            recs.append({"domain": d, "n_human": int((yy == 0).sum()), "n_ai": int((yy == 1).sum()),
                         f"fpr {name_a}": ra["fpr"], f"fpr {name_b}": rb["fpr"],
                         f"tpr {name_a}": ra["tpr"], f"tpr {name_b}": rb["tpr"]})
        dom = pd.DataFrame(recs)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_DIR / f"{name}.csv", index=False)
    pd.set_option("display.width", 200)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    lines = [f"# Paired comparison: {name_a} vs {name_b}", "",
             f"- Rows: {len(df):,} (human {(y == 0).sum():,} / AI {(y == 1).sum():,})",
             f"- Paired bootstrap: {args.rounds} rounds, resampling "
             f"{'sources (source_id)' if 'source_id' in df.columns else 'rows'}",
             "- A difference is clear only when the 95 % interval excludes 0.", "",
             table.to_markdown(index=False, floatfmt=".4f"), ""]
    if dom is not None:
        print("\nPer domain at each detector's global FPR = %g threshold:" % args.target_fpr)
        print(dom.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        lines += [f"## Per domain at each detector's global FPR = {args.target_fpr:g} threshold", "",
                  "Domains with a high FPR are where the detector over-flags human writing; "
                  "`reddit` is the closest to Hacker News comments.", "",
                  dom.to_markdown(index=False, floatfmt=".3f"), ""]
    (OUT_DIR / f"{name}.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWritten: {OUT_DIR / (name + '.md')}  and  .csv")


if __name__ == "__main__":
    main()