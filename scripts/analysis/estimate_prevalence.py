"""
estimate_prevalence.py   (step 7.2)
======================
Monthly share of AI-written text on HN, 2019–2026, with 95 % confidence intervals.

Owner : TV5
Runs on: local (pandas; ~95k scored rows, about a minute with 1,000 bootstrap rounds)

Input :
  - data/processed/scored_<run>/   local copy of S3_HN_SCORED/<run>_export/ (phase 6.4): 1,000 random rows per
    month (config.HN_SCORE_PER_MONTH) with `score`, the month, and the sample's `weight` / `kind` / stratum
  - outputs/reports/calibration/<run>__calibration.json and __holdout_flags.parquet (step 7.1)
  - data/interim/hn_testset_source_ids.csv (step 5.2): texts used in the test set, excluded here
Output (outputs/reports/prevalence/):
  - <run>__by_month.csv    month, kind (`all` + every kind), n, n_flagged, q_cc (+ CI), p_acc (+ CI),
                           p_acc_all (+ CI)  — input of breakpoint_its.py (value column p_acc)
  - <run>__by_quarter.csv, <run>__by_year.csv, <run>__by_period.csv (2019–2021 control / 2022-01..11 /
    from 2022-12), <run>__by_length.csv (year x length stratum)
  - <run>__summary.md

Steps:
  1. flag = score > threshold of 7.1.
  2. q_cc = weighted share of flagged rows (the sample's `weight`: rows of rare strata were over-sampled).
  3. p_acc = (q - FPR) / (TPR(new) - FPR), clipped to [0, 1]: share of fully AI-written texts (main, a lower
     bound of all AI use). p_acc_all uses TPR(all modes): scenario where about half of AI texts are AI-polished.
  4. 95 % CI by bootstrap: every round resamples the rows of the group AND the holdout flags of 7.1, so the
     uncertainty of TPR / FPR is included (the same holdout draws are shared by all groups).
  5. One month (~1,000 rows) is noisy (about ±6 points): quarters, years and the three periods pool months.
  6. Control check: the 2019–2021 period should be ~0 % (if not, it is detector bias: report it).

Usage:
  python scripts/analysis/estimate_prevalence.py --run B_ratio3_weighted
  python scripts/analysis/estimate_prevalence.py --run perplexity
  python scripts/analysis/estimate_prevalence.py --run B_ratio3_weighted --scored "<path to a scored folder or file>"
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as C                                                        # noqa: E402
from src.estimation import adjusted_count_array, bootstrap_means          # noqa: E402

CALIB_DIR = C.REPORTS_DIR / "calibration"
OUT_DIR = C.REPORTS_DIR / "prevalence"
WEIGHT_CANDIDATES = ["weight", "sample_weight", "w"]
KIND_CANDIDATES = ["kind", "root_kind"]
LENGTH_CANDIDATES = ["length_stratum", "stratum", "len_stratum"]


def parse_args():
    p = argparse.ArgumentParser(description="Step 7.2: monthly AI share on HN with bootstrap CIs.")
    p.add_argument("--run", required=True, help="B_ratio3_weighted or perplexity")
    p.add_argument("--scored", default=None, help="default: data/processed/scored_<run> (folder or .parquet)")
    p.add_argument("--calibration", default=None, help="default: outputs/reports/calibration/<run>__calibration.json")
    p.add_argument("--exclude_ids", default=str(C.INTERIM_DIR / "hn_testset_source_ids.csv"),
                   help="CSV with an `id` column of texts to leave out (test-set texts); '' = none")
    p.add_argument("--rounds", type=int, default=C.BOOTSTRAP_ROUNDS)
    p.add_argument("--seed", type=int, default=C.SEED)
    return p.parse_args()


# ------------------------------------------------------------------ input preparation

def month_key(df: pd.DataFrame) -> pd.Series:
    """'YYYY-MM' for every row, whatever the sample stores (YYYY-MM text, year + month number, date, time)."""
    if "month" in df.columns:
        m = df["month"]
        if pd.api.types.is_datetime64_any_dtype(m):
            return m.dt.strftime("%Y-%m")
        if pd.api.types.is_numeric_dtype(m):
            if "year" not in df.columns:
                sys.exit("ERROR: `month` is a number 1-12 but there is no `year` column.")
            return df["year"].astype(int).astype(str) + "-" + m.astype(int).map("{:02d}".format)
        s = m.astype(str).str.slice(0, 7)
        if s.str.match(r"^\d{4}-\d{2}$").all():
            return s
    if "time" in df.columns:
        t = df["time"]
        t = pd.to_datetime(t, unit="s") if pd.api.types.is_numeric_dtype(t) else pd.to_datetime(t)
        return t.dt.strftime("%Y-%m")
    sys.exit(f"ERROR: cannot find the month (`month` as YYYY-MM, `year` + `month`, or `time`). "
             f"Columns: {list(df.columns)}")


def length_from_words(n_words: pd.Series) -> pd.Series:
    edges = C.HN_LENGTH_STRATA
    labels = [f"{a}-{b}" for a, b in zip(edges[:-1], edges[1:])]
    return pd.cut(n_words, bins=edges, labels=labels, right=False).astype(str)


def load_scored(path: Path) -> pd.DataFrame:
    if not path.exists() and Path(str(path) + ".parquet").exists():
        path = Path(str(path) + ".parquet")
    if not path.exists():
        sys.exit(f"ERROR: {path} not found. Copy the scored export from S3 first (step 6.4).")
    df = pd.read_parquet(path)
    if "score" not in df.columns:
        sys.exit(f"ERROR: no `score` column in {path}. Columns: {list(df.columns)}")
    df = df[df["score"].notna()].copy()
    df["month"] = month_key(df)
    df["year"] = df["month"].str.slice(0, 4).astype(int)
    wcol = next((c for c in WEIGHT_CANDIDATES if c in df.columns), None)
    df["w"] = df[wcol].astype(float) if wcol else 1.0
    kcol = next((c for c in KIND_CANDIDATES if c in df.columns), None)
    df["kind"] = df[kcol].astype(str) if kcol else "all"
    lcol = next((c for c in LENGTH_CANDIDATES if c in df.columns), None)
    if lcol:
        df["length"] = df[lcol].astype(str)
    elif "n_words" in df.columns:
        df["length"] = length_from_words(df["n_words"])
    print(f"scored rows: {len(df):,}  months: {df['month'].nunique()}  ({df['month'].min()} .. {df['month'].max()})")
    print(f"  weight column: {wcol or 'none -> unweighted (each row counts 1)'} | kind column: {kcol or 'none'} | "
          f"length: {lcol or ('from n_words' if 'length' in df.columns else 'none')}")
    return df


# ------------------------------------------------------------------ estimation

class Estimator:
    """Point estimates and bootstrap CIs of q, p_acc (TPR new) and p_acc_all (TPR all modes) for a group of rows."""

    def __init__(self, calib: dict, flags: pd.DataFrame, rounds: int, rng):
        est = calib["for_estimation"]
        self.fpr, self.tpr_new, self.tpr_all = est["fpr"], est["tpr_new"], est["tpr_all"]
        self.rounds, self.rng = rounds, rng
        hum = flags.loc[flags["label"] == 0, "flag"].to_numpy(float)
        ai = flags[flags["label"] == 1]
        ai_new = ai.loc[ai["mode"] == "new", "flag"].to_numpy(float) if "mode" in ai.columns else np.array([])
        if len(ai_new) == 0:
            ai_new = ai["flag"].to_numpy(float)
        # shared replicates of the calibration numbers (their uncertainty enters every CI)
        self.fpr_b = bootstrap_means(hum, rounds, rng)
        self.tpr_new_b = bootstrap_means(ai_new, rounds, rng)
        self.tpr_all_b = bootstrap_means(ai["flag"].to_numpy(float), rounds, rng)

    def __call__(self, g: pd.DataFrame) -> dict:
        f, w = g["flag"].to_numpy(float), g["w"].to_numpy(float)
        q = float((w * f).sum() / w.sum())
        qb = bootstrap_means(f, self.rounds, self.rng, weights=w)
        p_b = adjusted_count_array(qb, self.tpr_new_b, self.fpr_b)
        pa_b = adjusted_count_array(qb, self.tpr_all_b, self.fpr_b)

        def ci(b):
            b = b[~np.isnan(b)]
            return np.quantile(b, [0.025, 0.975]) if len(b) else (np.nan, np.nan)

        (ql, qh), (pl, ph), (al, ah) = ci(qb), ci(p_b), ci(pa_b)
        return {"n": len(g), "n_flagged": int(f.sum()),
                "q_cc": q, "q_cc_low": ql, "q_cc_high": qh,
                "p_acc": float(adjusted_count_array(q, self.tpr_new, self.fpr)), "p_acc_low": pl, "p_acc_high": ph,
                "p_acc_all": float(adjusted_count_array(q, self.tpr_all, self.fpr)),
                "p_acc_all_low": al, "p_acc_all_high": ah}


def table(df: pd.DataFrame, keys: list, est: Estimator, with_kinds: bool = True) -> pd.DataFrame:
    """One row per group of `keys`, for all kinds together (kind = 'all') and, if asked, per kind."""
    rows = []
    for k, g in df.groupby(keys, sort=True):
        k = k if isinstance(k, tuple) else (k,)
        rows.append({**dict(zip(keys, k)), "kind": "all", **est(g)})
    if with_kinds and df["kind"].nunique() > 1:
        for k, g in df.groupby(keys + ["kind"], sort=True):
            rows.append({**dict(zip(keys + ["kind"], k)), **est(g)})
    out = pd.DataFrame(rows)
    return out[keys + ["kind"] + [c for c in out.columns if c not in keys + ["kind"]]]


def period_of(month: pd.Series) -> pd.Series:
    brk = C.ITS_BREAK_MONTH
    return np.select([month <= "2021-12", month < brk], ["1_control_2019-2021", f"2_2022-01_to_before_{brk}"],
                     default=f"3_from_{brk}")


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    calib_path = Path(args.calibration) if args.calibration else CALIB_DIR / f"{args.run}__calibration.json"
    flags_path = calib_path.with_name(calib_path.name.replace("__calibration.json", "__holdout_flags.parquet"))
    if not calib_path.exists() or not flags_path.exists():
        sys.exit(f"ERROR: {calib_path} / {flags_path.name} not found. Run step 7.1: "
                 f"python scripts/analysis/calibrate.py --run {args.run}")
    calib = json.loads(calib_path.read_text(encoding="utf-8"))
    thr = calib["threshold"]

    df = load_scored(Path(args.scored) if args.scored else C.PROCESSED_DIR / f"scored_{args.run}")
    if args.exclude_ids and Path(args.exclude_ids).exists() and "id" in df.columns:
        ids = set(pd.read_csv(args.exclude_ids, dtype={"id": str})["id"])
        before = len(df)
        df = df[~df["id"].astype(str).isin(ids)]
        print(f"  excluded {before - len(df):,} rows used in the HN test set")
    df["flag"] = (df["score"].astype(float) > thr).astype(int)
    outside = ~df["year"].isin(C.HN_YEARS)
    if outside.any():
        print(f"  left out {int(outside.sum()):,} rows outside the analysis years "
              f"{min(C.HN_YEARS)}–{max(C.HN_YEARS)} (config.HN_YEARS)")
        df = df[~outside]
    df["quarter"] = df["month"].str.slice(0, 4) + "-Q" + ((df["month"].str.slice(5, 7).astype(int) - 1) // 3 + 1).astype(str)
    df["period"] = period_of(df["month"])

    est = Estimator(calib, pd.read_parquet(flags_path), args.rounds, rng)
    print(f"threshold {thr:.4f} | FPR {est.fpr:.4f} | TPR(new) {est.tpr_new:.4f} | TPR(all) {est.tpr_all:.4f}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    outs = {
        "by_month": table(df, ["month"], est),
        "by_quarter": table(df, ["quarter"], est),
        "by_year": table(df, ["year"], est),
        "by_period": table(df, ["period"], est),
    }
    if "length" in df.columns:
        outs["by_length"] = table(df, ["year", "length"], est, with_kinds=False)
    for name, t in outs.items():
        t.insert(0, "detector", args.run)
        t.to_csv(OUT_DIR / f"{args.run}__{name}.csv", index=False)

    # summary
    def fmt(t, key):
        cols = [key, "n", "q_cc", "p_acc", "p_acc_low", "p_acc_high", "p_acc_all"]
        x = t[t["kind"] == "all"][cols].copy()
        for c in cols[2:]:
            x[c] = (100 * x[c]).round(1)
        return x.rename(columns={c: f"{c} %" for c in cols[2:]})

    per, yr = outs["by_period"], outs["by_year"]
    ctrl = per[(per["kind"] == "all") & (per["period"].str.startswith("1_"))].iloc[0]
    lines = [f"# Prevalence of AI-written text on HN: {args.run}", "",
             f"- Threshold {thr:.4f}; FPR {est.fpr:.2%}; TPR(new) {est.tpr_new:.2%} (main); "
             f"TPR(all modes) {est.tpr_all:.2%} (scenario) — from `{calib_path.name}`",
             f"- Rows: {len(df):,} over {df['month'].nunique()} months; bootstrap {args.rounds} rounds (rows + holdout flags)",
             f"- `p_acc` = share of fully AI-written texts (lower bound of all AI use); "
             f"`p_acc_all` = scenario with AI-polished texts", "",
             "## Control check (2019–2021 should be ~0 %)", "",
             f"p_acc = {100 * ctrl['p_acc']:.2f} % [{100 * ctrl['p_acc_low']:.2f}, {100 * ctrl['p_acc_high']:.2f}]  "
             f"(q_cc {100 * ctrl['q_cc']:.2f} % vs FPR {100 * est.fpr:.2f} %)", "",
             "## By period", "", fmt(per, "period").to_markdown(index=False), "",
             "## By year", "", fmt(yr, "year").to_markdown(index=False), ""]
    if per["kind"].nunique() > 1:
        x = per[per["kind"] != "all"][["period", "kind", "n", "p_acc", "p_acc_low", "p_acc_high"]].copy()
        for c in ("p_acc", "p_acc_low", "p_acc_high"):
            x[c] = (100 * x[c]).round(1)
        lines += ["## By period and kind (%)", "", x.to_markdown(index=False), ""]
    (OUT_DIR / f"{args.run}__summary.md").write_text("\n".join(lines), encoding="utf-8")

    print("\n" + fmt(per, "period").to_string(index=False))
    print("\n" + fmt(yr, "year").to_string(index=False))
    flag = "OK" if ctrl["p_acc_low"] <= 0.01 else "CHECK: control years not ~0 %, report as detector bias"
    print(f"\ncontrol 2019–2021: p_acc {100 * ctrl['p_acc']:.2f} % [{100 * ctrl['p_acc_low']:.2f}, "
          f"{100 * ctrl['p_acc_high']:.2f}]  -> {flag}")
    print(f"Written: {OUT_DIR / (args.run + '__by_month.csv')} (+ by_quarter, by_year, by_period"
          f"{', by_length' if 'by_length' in outs else ''}, summary.md)")


if __name__ == "__main__":
    main()
