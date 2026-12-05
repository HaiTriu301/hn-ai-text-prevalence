"""
breakpoint_its.py
=================
Interrupted time series (segmented regression) around the ChatGPT release — part of E6 / RQ1.

Model, fitted separately for every group (detector x estimator x kind):
    p_t = b0 + b1 * t + b2 * post_t + b3 * (t - t0) * post_t + e_t
  t      month index (0, 1, 2, ...)
  post_t 1 from config.ITS_BREAK_MONTH (first full month after 2022-11-30), else 0
  b2     immediate change in level at the break
  b3     change in monthly slope after the break
Standard errors: Newey-West (HAC), because monthly shares are autocorrelated.

Owner : TV5
Input : a monthly prevalence CSV from estimate_prevalence.py with at least `month` (YYYY-MM)
        and the value column (default `p_acc`); optional grouping columns (`kind`, `detector`, `estimator`)
Output: outputs/reports/its/<name>__coefficients.csv   one row per group: b0..b3, SE, p-values, n
        outputs/reports/its/<name>__fitted.csv         month, group, observed, fitted, counterfactual
        (counterfactual = pre-break trend extended; used by plots.py)

Usage:
  python scripts/analysis/breakpoint_its.py --input <STORAGE_ROOT>/outputs/reports/prevalence/B_ratio3_weighted__by_month.csv --group kind
  python scripts/analysis/breakpoint_its.py --input file.csv --value q_cc --group kind --hac_lags 6
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as C   # noqa: E402

OUT_DIR = C.REPORTS_DIR / "its"


def parse_args():
    p = argparse.ArgumentParser(description="Segmented regression around the ChatGPT release.")
    p.add_argument("--input", required=True)
    p.add_argument("--value", default="p_acc", help="column with the monthly share")
    p.add_argument("--group", nargs="*", default=None,
                   help="grouping columns (default: whichever of detector/estimator/kind exist)")
    p.add_argument("--break_month", default=C.ITS_BREAK_MONTH)
    p.add_argument("--hac_lags", type=int, default=3)
    p.add_argument("--name", default=None)
    return p.parse_args()


def fit_its(part: pd.DataFrame, value: str, break_month: str, hac_lags: int):
    part = part.sort_values("month").reset_index(drop=True)
    t = np.arange(len(part), dtype=float)
    post = (part["month"] >= break_month).to_numpy().astype(float)
    if post.sum() < 3 or (1 - post).sum() < 3:
        raise ValueError("need at least 3 months before and after the break")
    t0 = float(np.argmax(post))
    X = pd.DataFrame({"const": 1.0, "time": t, "post": post, "time_after": (t - t0) * post})
    y = part[value].astype(float).to_numpy()
    res = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags})

    coef = {"n_months": len(part), "r2": res.rsquared}
    for name, b, se, pv in zip(["b0_level", "b1_trend", "b2_level_change", "b3_slope_change"],
                               res.params, res.bse, res.pvalues):
        coef[name], coef[f"{name}_se"], coef[f"{name}_p"] = b, se, pv
    counterfactual = res.params["const"] + res.params["time"] * t
    fitted = pd.DataFrame({"month": part["month"], "observed": y, "fitted": res.fittedvalues,
                           "counterfactual": counterfactual})
    return coef, fitted


def main():
    args = parse_args()
    df = pd.read_csv(args.input, dtype={"month": str})
    if args.value not in df.columns:
        sys.exit(f"ERROR: column '{args.value}' not in {list(df.columns)}")
    groups = args.group if args.group is not None else [c for c in ("detector", "estimator", "kind")
                                                         if c in df.columns]
    df = df.dropna(subset=[args.value])

    coef_rows, fitted_parts = [], []
    for key, part in (df.groupby(groups) if groups else [((), df)]):
        key = key if isinstance(key, tuple) else (key,)
        label = dict(zip(groups, key))
        try:
            coef, fitted = fit_its(part, args.value, args.break_month, args.hac_lags)
        except ValueError as e:
            print(f"skip {label}: {e}")
            continue
        coef_rows.append({**label, **coef})
        fitted_parts.append(fitted.assign(**label))

    if not coef_rows:
        sys.exit("ERROR: no group could be fitted.")
    name = args.name or f"{Path(args.input).stem}__{args.value}"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    coefs = pd.DataFrame(coef_rows)
    coefs.to_csv(OUT_DIR / f"{name}__coefficients.csv", index=False)
    pd.concat(fitted_parts).to_csv(OUT_DIR / f"{name}__fitted.csv", index=False)

    show = groups + ["n_months", "b2_level_change", "b2_level_change_p", "b3_slope_change", "b3_slope_change_p"]
    print(coefs[show].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"Written: {OUT_DIR / (name + '__coefficients.csv')}  and  __fitted.csv")


if __name__ == "__main__":
    main()
