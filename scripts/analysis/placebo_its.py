"""
placebo_its.py
==============
Placebo (falsification) test for the interrupted time series of breakpoint_its.py.

Idea: if the segmented regression finds "significant" breaks where nothing happened, the real break at
config.ITS_BREAK_MONTH (2022-12) is not convincing. So we refit the same model with FAKE break months
placed inside the pre-ChatGPT months only (default: every month before 2022-12, keeping at least
--margin months on each side), and count how often the fake level change b2 is significant.
A reliable setup gives about 5% significant placebo breaks (the nominal test size), and the real
break should be larger than most placebo breaks.

Owner : TV1
Runs on: local (pandas + statsmodels, a few seconds)
Input : <run>__by_month.csv from estimate_prevalence.py (columns month, kind, p_acc, ...)
Output: outputs/reports/its/<name>__placebo_breaks.csv   one row per kind x fake break month
        outputs/reports/its/<name>__placebo_summary.csv  one row per kind: share of placebo breaks with
                                                         p < alpha, median |b2|, real b2 and its percentile
Usage:
  python scripts/analysis/placebo_its.py --input "<STORAGE_ROOT>/outputs/reports/prevalence/B_ratio3_weighted__by_month.csv"
  python scripts/analysis/placebo_its.py --input file.csv --value p_acc_all --margin 9
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C                       # noqa: E402
from breakpoint_its import fit_its       # noqa: E402  (same model, same Newey-West errors)

OUT_DIR = C.REPORTS_DIR / "its"


def parse_args():
    p = argparse.ArgumentParser(description="Placebo breaks for the segmented regression.")
    p.add_argument("--input", required=True, help="<run>__by_month.csv")
    p.add_argument("--value", default="p_acc")
    p.add_argument("--real_break", default=C.ITS_BREAK_MONTH)
    p.add_argument("--margin", type=int, default=6, help="months kept on each side of a fake break")
    p.add_argument("--hac_lags", type=int, default=3)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--name", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    df = pd.read_csv(args.input, dtype={"month": str})
    for col in ("month", args.value):
        if col not in df.columns:
            sys.exit(f"ERROR: column '{col}' not in {list(df.columns)}")
    if "kind" not in df.columns:
        df["kind"] = "all"
    df = df.dropna(subset=[args.value])

    break_rows, summary_rows = [], []
    for kind, part in df.groupby("kind", sort=True):
        part = part.sort_values("month").reset_index(drop=True)

        # real break, fitted on the whole series (as in the report)
        try:
            real, _ = fit_its(part, args.value, args.real_break, args.hac_lags)
        except ValueError as e:
            print(f"skip {kind}: {e}")
            continue

        # placebo breaks: pre-ChatGPT months only, so no real event can be inside the window
        pre = part[part["month"] < args.real_break].reset_index(drop=True)
        fakes = pre["month"].iloc[args.margin: len(pre) - args.margin + 1].tolist()
        for fake in fakes:
            try:
                coef, _ = fit_its(pre, args.value, fake, args.hac_lags)
            except ValueError:
                continue
            break_rows.append({"kind": kind, "fake_break": fake, "n_months": coef["n_months"],
                               "b2_level_change": coef["b2_level_change"],
                               "b2_p": coef["b2_level_change_p"],
                               "b3_slope_change": coef["b3_slope_change"],
                               "b3_p": coef["b3_slope_change_p"]})

        pl = pd.DataFrame([r for r in break_rows if r["kind"] == kind])
        if pl.empty:
            print(f"skip {kind}: not enough pre-break months for placebo breaks")
            continue
        abs_b2 = pl["b2_level_change"].abs()
        summary_rows.append({
            "kind": kind,
            "n_placebo_breaks": len(pl),
            "placebo_months": f"{pl['fake_break'].iloc[0]}..{pl['fake_break'].iloc[-1]}",
            "share_b2_significant": float((pl["b2_p"] < args.alpha).mean()),
            "share_b3_significant": float((pl["b3_p"] < args.alpha).mean()),
            "placebo_median_abs_b2_pts": float(abs_b2.median() * 100),
            "placebo_max_abs_b2_pts": float(abs_b2.max() * 100),
            "real_b2_pts": real["b2_level_change"] * 100,
            "real_b2_p": real["b2_level_change_p"],
            # share of placebo breaks whose |b2| is below the real |b2| (1.0 = larger than every placebo)
            "real_abs_b2_percentile": float((abs_b2 < abs(real["b2_level_change"])).mean()),
        })

    if not summary_rows:
        sys.exit("ERROR: no kind could be tested.")
    name = args.name or f"{Path(args.input).stem}__{args.value}"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(break_rows).to_csv(OUT_DIR / f"{name}__placebo_breaks.csv", index=False)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT_DIR / f"{name}__placebo_summary.csv", index=False)

    with pd.option_context("display.width", 200):
        print(summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"Expected share of significant placebo breaks if the test is well calibrated: about {args.alpha:.0%}.")
    print(f"Written: {OUT_DIR / (name + '__placebo_summary.csv')}  and  __placebo_breaks.csv")


if __name__ == "__main__":
    main()
