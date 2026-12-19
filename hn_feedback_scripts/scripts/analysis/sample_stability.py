"""
sample_stability.py
===================
Split-half check of the scored sample: is 1,000 rows per month enough for stable estimates?
The scored rows are split into two disjoint halves by a hash of the id (A / B, about 500 rows per month
each). Both halves are estimated exactly like estimate_prevalence.py (same weights, same threshold, same
holdout error rates, same bootstrap). If the sample covers the population well, the two halves give
estimates whose difference is small compared with their confidence intervals.

Owner : TV1
Runs on: local (pandas; about a minute)
Input : the same scored export, calibration JSON and holdout flags as estimate_prevalence.py
Output: outputs/reports/prevalence/<run>__split_half.csv   level (year / period) x kind x half (A, B, all)
        with n, q_cc, p_acc and their 95% CIs, plus `diff_A_minus_B` and `cis_overlap` on the A rows
Usage:
  python scripts/analysis/sample_stability.py --run B_ratio3_weighted
  python scripts/analysis/sample_stability.py --run B_ratio3_weighted --scored "<path to the scored export>"
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C                                                           # noqa: E402
from estimate_prevalence import CALIB_DIR, OUT_DIR, Estimator, load_scored, period_of, table  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="Split-half stability of the prevalence estimates.")
    p.add_argument("--run", default="B_ratio3_weighted")
    p.add_argument("--scored", default=None, help="default: data/processed/scored_<run> (folder or .parquet)")
    p.add_argument("--calibration", default=None)
    p.add_argument("--exclude_ids", default=str(C.INTERIM_DIR / "hn_testset_source_ids.csv"))
    p.add_argument("--rounds", type=int, default=C.BOOTSTRAP_ROUNDS)
    p.add_argument("--seed", type=int, default=C.SEED)
    return p.parse_args()


def half_of(ids: pd.Series, seed: int) -> pd.Series:
    """'A' or 'B' from a stable hash of (seed, id): the same split on every machine and every run."""
    return ids.astype(str).map(
        lambda s: "A" if int(hashlib.md5(f"{seed}:{s}".encode()).hexdigest(), 16) % 2 == 0 else "B")


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    calib_path = Path(args.calibration) if args.calibration else CALIB_DIR / f"{args.run}__calibration.json"
    flags_path = calib_path.with_name(calib_path.name.replace("__calibration.json", "__holdout_flags.parquet"))
    if not calib_path.exists() or not flags_path.exists():
        sys.exit(f"ERROR: {calib_path} / {flags_path.name} not found (run calibrate.py first).")
    calib = json.loads(calib_path.read_text(encoding="utf-8"))

    df = load_scored(Path(args.scored) if args.scored else C.PROCESSED_DIR / f"scored_{args.run}")
    if args.exclude_ids and Path(args.exclude_ids).exists() and "id" in df.columns:
        ids = set(pd.read_csv(args.exclude_ids, dtype={"id": str})["id"])
        df = df[~df["id"].astype(str).isin(ids)]
    if "id" not in df.columns:
        sys.exit("ERROR: the scored table needs an `id` column to split it.")
    df = df[df["year"].isin(C.HN_YEARS)].copy()
    df["flag"] = (df["score"].astype(float) > calib["threshold"]).astype(int)
    df["period"] = period_of(df["month"])
    df["half"] = half_of(df["id"], args.seed)
    print(f"half A: {int((df['half'] == 'A').sum()):,} rows | half B: {int((df['half'] == 'B').sum()):,} rows")

    est = Estimator(calib, pd.read_parquet(flags_path), args.rounds, rng)
    parts = []
    for level in ("year", "period"):
        for half, g in [("A", df[df["half"] == "A"]), ("B", df[df["half"] == "B"]), ("all", df)]:
            t = table(g, [level], est).rename(columns={level: "group"})
            parts.append(t.assign(level=level, half=half, group=t["group"].astype(str)))
    out = pd.concat(parts, ignore_index=True)

    keys = ["level", "group", "kind"]
    a = out[out["half"] == "A"].set_index(keys)
    b = out[out["half"] == "B"].set_index(keys)
    a, b = a.align(b, join="inner", axis=0)
    cmp = pd.DataFrame({"diff_A_minus_B": a["p_acc"] - b["p_acc"],
                        "cis_overlap": (a["p_acc_low"] <= b["p_acc_high"]) & (b["p_acc_low"] <= a["p_acc_high"])})
    out = out.merge(cmp.reset_index().assign(half="A"), on=keys + ["half"], how="left")
    cols = ["level", "group", "kind", "half", "n", "q_cc", "q_cc_low", "q_cc_high",
            "p_acc", "p_acc_low", "p_acc_high", "diff_A_minus_B", "cis_overlap"]
    out = out[cols].sort_values(["level", "group", "kind", "half"])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{args.run}__split_half.csv"
    out.to_csv(path, index=False)

    view = out[(out["kind"] == "all") & (out["half"] != "all")].copy()
    for c in ("q_cc", "p_acc", "p_acc_low", "p_acc_high", "diff_A_minus_B"):
        view[c] = view[c] * 100
    with pd.option_context("display.width", 200):
        print(view.drop(columns=["kind", "q_cc_low", "q_cc_high"])
              .to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    ok = cmp["cis_overlap"].mean()
    print(f"\nGroups where the 95% CIs of the two halves overlap: {ok:.0%} of {len(cmp)} (all kinds)")
    print(f"Written: {path}")


if __name__ == "__main__":
    main()
