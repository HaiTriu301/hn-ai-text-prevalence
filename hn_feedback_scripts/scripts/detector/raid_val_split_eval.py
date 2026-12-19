"""
raid_val_split_eval.py
======================
A held-out RAID test without retraining. The official RAID test split has no public labels (it is scored
only through the RAID leaderboard), so the 10% validation split was used both to choose the run (A/B/C)
and to report RAID results. This script splits the validation sources into two disjoint halves by a hash
of `source_id` (a human text and its AI versions stay together):
  - select half: choose the run (TPR at 1% FPR) and set the threshold at 1% FPR;
  - test half  : apply that run and threshold unchanged -> unbiased RAID test numbers.

Owner : TV3 (detector)
Runs on: local (pandas, seconds; uses the existing validation predictions, no GPU)
Input : outputs/predictions/<run>__raid13_val.parquet for each run (columns source_id, label, score)
Output: outputs/reports/eval/raid_val_split.csv   run x half: n, threshold, FPR, TPR (95% CI), AUROC
        outputs/reports/eval/raid_val_split.md    short summary for the report
Usage:
  python scripts/detector/raid_val_split_eval.py
  python scripts/detector/raid_val_split_eval.py --runs A_ratio1 B_ratio3_weighted C_ratio3_oversample \
      --pred_pattern "{run}__raid13_val.parquet"
"""

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as C   # noqa: E402

OUT_DIR = C.REPORTS_DIR / "eval"


def parse_args():
    p = argparse.ArgumentParser(description="Select on one half of RAID validation, test on the other.")
    p.add_argument("--runs", nargs="*", default=["A_ratio1", "B_ratio3_weighted", "C_ratio3_oversample"])
    p.add_argument("--pred_dir", default=str(C.PREDICTIONS_DIR))
    p.add_argument("--pred_pattern", default="{run}__raid13_val.parquet")
    p.add_argument("--target_fpr", type=float, default=C.TARGET_FPR if hasattr(C, "TARGET_FPR") else 0.01)
    p.add_argument("--rounds", type=int, default=C.BOOTSTRAP_ROUNDS)
    p.add_argument("--seed", type=int, default=C.SEED)
    return p.parse_args()


def half_of(source_ids: pd.Series, seed: int) -> pd.Series:
    return source_ids.astype(str).map(
        lambda s: "select" if int(hashlib.md5(f"{seed}:{s}".encode()).hexdigest(), 16) % 2 == 0 else "test")


def threshold_at_fpr(human_scores: np.ndarray, fpr: float) -> float:
    """Smallest threshold with at most `fpr` of human scores strictly above it."""
    s = np.sort(human_scores)[::-1]
    k = int(np.floor(fpr * len(s)))
    return float(s[k]) if k < len(s) else float(s[-1])


def auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    ranks = pd.Series(scores).rank(method="average").to_numpy()
    n1 = int(labels.sum())
    n0 = len(labels) - n1
    if n0 == 0 or n1 == 0:
        return float("nan")
    return float((ranks[labels == 1].sum() - n1 * (n1 + 1) / 2) / (n0 * n1))


def boot_ci(flags: np.ndarray, rounds: int, rng) -> tuple:
    if len(flags) == 0:
        return (np.nan, np.nan)
    means = rng.choice(flags, size=(rounds, len(flags)), replace=True).mean(axis=1)
    return tuple(np.quantile(means, [0.025, 0.975]))


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    rows = []
    for run in args.runs:
        path = Path(args.pred_dir) / args.pred_pattern.format(run=run)
        if not path.exists():
            sys.exit(f"ERROR: {path} not found (run predict.py on the RAID validation split first).")
        df = pd.read_parquet(path)
        for col in ("source_id", "label", "score"):
            if col not in df.columns:
                sys.exit(f"ERROR: {path.name} has no `{col}` column; columns: {list(df.columns)}")
        if "attack" in df.columns:
            df = df[df["attack"].fillna("none") == "none"]
        df["half"] = half_of(df["source_id"], args.seed)

        sel = df[df["half"] == "select"]
        thr = threshold_at_fpr(sel.loc[sel["label"] == 0, "score"].to_numpy(float), args.target_fpr)
        for half, g in [("select", sel), ("test", df[df["half"] == "test"])]:
            y, s = g["label"].to_numpy(int), g["score"].to_numpy(float)
            flag = (s > thr).astype(float)
            tpr_lo, tpr_hi = boot_ci(flag[y == 1], args.rounds, rng)
            fpr_lo, fpr_hi = boot_ci(flag[y == 0], args.rounds, rng)
            rows.append({"run": run, "half": half, "n_sources": g["source_id"].nunique(),
                         "n_human": int((y == 0).sum()), "n_ai": int((y == 1).sum()),
                         "threshold_from_select": thr,
                         "fpr": flag[y == 0].mean(), "fpr_low": fpr_lo, "fpr_high": fpr_hi,
                         "tpr": flag[y == 1].mean(), "tpr_low": tpr_lo, "tpr_high": tpr_hi,
                         "auroc": auroc(y, s)})

    out = pd.DataFrame(rows)
    best = out[out["half"] == "select"].sort_values("tpr", ascending=False).iloc[0]["run"]
    test_best = out[(out["half"] == "test") & (out["run"] == best)].iloc[0]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_DIR / "raid_val_split.csv", index=False)
    pct = lambda v: f"{100 * v:.1f}"   # noqa: E731
    lines = ["# RAID: select on one half of validation, test on the other", "",
             f"Halves by a hash of source_id (seed {args.seed}); threshold at {args.target_fpr:.0%} FPR "
             "set on the select half and applied unchanged to the test half.", "",
             "| Run | Half | Human / AI | Threshold | FPR % (95% CI) | TPR % (95% CI) | AUROC |",
             "|---|---|---|---|---|---|---|"]
    lines += [f"| {r.run} | {r.half} | {r.n_human:,} / {r.n_ai:,} | {r.threshold_from_select:.3f} | "
              f"{pct(r.fpr)} [{pct(r.fpr_low)}, {pct(r.fpr_high)}] | "
              f"{pct(r.tpr)} [{pct(r.tpr_low)}, {pct(r.tpr_high)}] | {r.auroc:.3f} |" for r in out.itertuples()]
    lines += ["", f"Run chosen on the select half: **{best}**. Its held-out RAID test result: "
              f"TPR {pct(test_best.tpr)}% [{pct(test_best.tpr_low)}, {pct(test_best.tpr_high)}] at "
              f"FPR {pct(test_best.fpr)}%, AUROC {test_best.auroc:.3f}."]
    (OUT_DIR / "raid_val_split.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWritten: {OUT_DIR / 'raid_val_split.csv'} and .md")


if __name__ == "__main__":
    main()
