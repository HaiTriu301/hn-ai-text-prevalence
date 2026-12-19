"""
selfpost_calibration.py
=======================
Per-kind calibration for self-posts (Ask HN, Show HN, other text posts).

Why: the HN test set has only 35 human self-posts, so the false positive rate (FPR) used for every kind is
in practice the FPR of comments (0.89%). Self-posts already score 7-11% in 2019-2021, before ChatGPT, which
shows their FPR is much higher. Here the FPR is measured per kind on thousands of human self-posts from the
control years (export of scripts/testset/04_export_selfposts.py), and the self-post shares are re-estimated
with that kind-specific FPR.

Design:
  - texts used in the HN test set or in the scored sample are left out, so calibration and measurement
    texts never overlap;
  - FPR per kind is set on --calib_years (default 2019-2020) and checked on --check_years (default 2021):
    with the kind-specific FPR, the 2021 scored self-posts should come out at about 0% (an out-of-sample
    check, like the 2019-2021 control check for comments);
  - TPR stays the holdout TPR of fully AI-written texts (mode new): AI self-posts in the test set are too
    few for a per-kind TPR (stated as a limitation);
  - 95% CIs: 1,000 bootstrap rounds resampling the scored rows, the self-post calibration texts and the
    holdout AI texts; the change "after ChatGPT minus control" uses the same draws for both periods.

Owner : TV1 (analysis) + TV5 (scoring on a laptop GPU, ~31k texts = a few minutes)
Runs on: local (GPU if available; CPU works but is slower)
Input : data/interim/hn_selfposts_control/          export of 04_export_selfposts.py (folder or .parquet)
        data/processed/scored_<run>/                 scored sample (as for estimate_prevalence.py)
        outputs/reports/calibration/<run>__calibration.json and __holdout_flags.parquet
        data/interim/hn_testset_source_ids.csv       test-set texts (left out)
        models/<run>/                                detector (only when scores are not cached yet)
Output: outputs/predictions/<run>__selfposts_control.parquet         cached scores (id, kind, year, score)
        outputs/reports/selfpost/<run>__selfpost_fpr.csv            FPR per kind x year set, with 95% CI
        outputs/reports/selfpost/<run>__selfpost_estimates.csv      per kind x period: q, p with holdout FPR,
                                                                    p with kind FPR (+ CIs), change vs control
        outputs/reports/selfpost/<run>__selfpost_summary.md
Usage:
  python scripts/analysis/selfpost_calibration.py --run B_ratio3_weighted
  python scripts/analysis/selfpost_calibration.py --run B_ratio3_weighted --batch_size 32 --rescore
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C                                                      # noqa: E402
from src.estimation import adjusted_count_array, bootstrap_means        # noqa: E402
from estimate_prevalence import CALIB_DIR, load_scored, period_of        # noqa: E402

OUT_DIR = C.REPORTS_DIR / "selfpost"
SELF_KINDS = ["ask_hn", "show_hn", "other_self_post"]


def parse_args():
    p = argparse.ArgumentParser(description="Per-kind FPR for self-posts and re-estimated self-post shares.")
    p.add_argument("--run", default="B_ratio3_weighted")
    p.add_argument("--model_dir", default=None, help="default: models/<run>")
    p.add_argument("--selfposts", default=str(C.INTERIM_DIR / "hn_selfposts_control"))
    p.add_argument("--scored", default=None, help="default: data/processed/scored_<run>")
    p.add_argument("--calibration", default=None)
    p.add_argument("--exclude_ids", default=str(C.INTERIM_DIR / "hn_testset_source_ids.csv"))
    p.add_argument("--calib_years", nargs="*", type=int, default=[2019, 2020])
    p.add_argument("--check_years", nargs="*", type=int, default=[2021])
    p.add_argument("--batch_size", type=int, default=C.EVAL_BATCH_SIZE)
    p.add_argument("--rescore", action="store_true", help="ignore cached scores")
    p.add_argument("--rounds", type=int, default=C.BOOTSTRAP_ROUNDS)
    p.add_argument("--seed", type=int, default=C.SEED)
    return p.parse_args()


def read_parquet_any(path: Path) -> pd.DataFrame:
    if not path.exists() and Path(str(path) + ".parquet").exists():
        path = Path(str(path) + ".parquet")
    if not path.exists():
        sys.exit(f"ERROR: {path} not found.")
    return pd.read_parquet(path)


def score_selfposts(df: pd.DataFrame, model_dir: Path, batch_size: int) -> np.ndarray:
    from src.inference import load_detector, score_texts     # torch is imported only when scoring is needed
    if not (model_dir / "config.json").exists():
        sys.exit(f"ERROR: no model in {model_dir} (copy models/<run>/ from Drive or S3).")
    tok, model, device = load_detector(str(model_dir))
    print(f"scoring {len(df):,} self-posts on {device} (batch {batch_size}, max_length {C.MAX_LENGTH}) ...")
    return score_texts(df["text_clean"].tolist(), tok, model, device, batch_size=batch_size,
                       max_length=C.MAX_LENGTH)


def ci(b: np.ndarray):
    b = b[~np.isnan(b)]
    return tuple(np.quantile(b, [0.025, 0.975])) if len(b) else (np.nan, np.nan)


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    calib_path = Path(args.calibration) if args.calibration else CALIB_DIR / f"{args.run}__calibration.json"
    flags_path = calib_path.with_name(calib_path.name.replace("__calibration.json", "__holdout_flags.parquet"))
    if not calib_path.exists() or not flags_path.exists():
        sys.exit(f"ERROR: {calib_path} / {flags_path.name} not found (run calibrate.py first).")
    calib = json.loads(calib_path.read_text(encoding="utf-8"))
    thr = calib["threshold"]
    fpr_hold, tpr_new = calib["for_estimation"]["fpr"], calib["for_estimation"]["tpr_new"]

    # ---------------- scored sample (measurement texts)
    sc = load_scored(Path(args.scored) if args.scored else C.PROCESSED_DIR / f"scored_{args.run}")
    exclude = set()
    if args.exclude_ids and Path(args.exclude_ids).exists():
        exclude = set(pd.read_csv(args.exclude_ids, dtype={"id": str})["id"])
        sc = sc[~sc["id"].astype(str).isin(exclude)]
    sc = sc[sc["year"].isin(C.HN_YEARS)].copy()
    sc["flag"] = (sc["score"].astype(float) > thr).astype(int)
    sc["period"] = period_of(sc["month"])

    # ---------------- human self-posts of the control years (calibration texts)
    cache = C.PREDICTIONS_DIR / f"{args.run}__selfposts_control.parquet"
    if cache.exists() and not args.rescore:
        sp = pd.read_parquet(cache)
        print(f"cached scores: {cache} ({len(sp):,} rows)")
    else:
        sp = read_parquet_any(Path(args.selfposts))
        before = len(sp)
        used = exclude | set(sc["id"].astype(str))
        sp = sp[~sp["id"].astype(str).isin(used) & sp["kind"].isin(SELF_KINDS)].reset_index(drop=True)
        print(f"self-posts: {before:,} exported, {len(sp):,} kept (test-set and scored texts left out)")
        sp["score"] = score_selfposts(sp, Path(args.model_dir) if args.model_dir else C.MODELS_DIR / args.run,
                                      args.batch_size)
        sp = sp[["id", "kind", "year", "n_words", "score"]]
        cache.parent.mkdir(parents=True, exist_ok=True)
        sp.to_parquet(cache, index=False)
        print(f"scores cached: {cache}")
    sp["flag"] = (sp["score"].astype(float) > thr).astype(int)

    # ---------------- FPR per kind
    sets = {"calibration " + "-".join(map(str, (min(args.calib_years), max(args.calib_years)))): args.calib_years,
            "check " + "-".join(map(str, (min(args.check_years), max(args.check_years)))): args.check_years,
            "all control years": sorted(set(args.calib_years) | set(args.check_years))}
    fpr_rows, fpr_kind_b = [], {}
    for kind in SELF_KINDS:
        for label, years in sets.items():
            f = sp.loc[(sp["kind"] == kind) & sp["year"].isin(years), "flag"].to_numpy(float)
            b = bootstrap_means(f, args.rounds, rng)
            lo, hi = ci(b)
            fpr_rows.append({"kind": kind, "texts": label, "n": len(f), "n_flagged": int(f.sum()),
                             "fpr": f.mean() if len(f) else np.nan, "fpr_low": lo, "fpr_high": hi})
            if label.startswith("calibration"):
                fpr_kind_b[kind] = (f.mean() if len(f) else np.nan, b)
    fpr_rows.append({"kind": "comment (HN test set holdout)", "texts": "holdout", "n": calib["holdout"]["n_human"],
                     "n_flagged": int(round(fpr_hold * calib["holdout"]["n_human"])), "fpr": fpr_hold,
                     "fpr_low": calib["holdout"]["fpr"]["ci_low"], "fpr_high": calib["holdout"]["fpr"]["ci_high"]})

    # ---------------- shared bootstrap draws of the holdout rates
    hold = pd.read_parquet(flags_path)
    fpr_hold_b = bootstrap_means(hold.loc[hold["label"] == 0, "flag"].to_numpy(float), args.rounds, rng)
    tpr_new_b = bootstrap_means(hold.loc[(hold["label"] == 1) & (hold["mode"] == "new"), "flag"].to_numpy(float),
                                args.rounds, rng)

    # ---------------- re-estimate self-post shares per period (+ the out-of-sample check years)
    est_rows = []
    for kind in SELF_KINDS:
        fk, fk_b = fpr_kind_b[kind]
        g_kind = sc[sc["kind"] == kind]
        groups = [(per, g) for per, g in g_kind.groupby("period", sort=True)]
        groups.append(("check years " + "-".join(map(str, args.check_years)),
                       g_kind[g_kind["year"].isin(args.check_years)]))
        draws = {}
        for per, g in groups:
            f, w = g["flag"].to_numpy(float), g["w"].to_numpy(float)
            if len(f) == 0:
                continue
            q = float((w * f).sum() / w.sum())
            qb = bootstrap_means(f, args.rounds, rng, weights=w)
            ph_b = adjusted_count_array(qb, tpr_new_b, fpr_hold_b)
            pk_b = adjusted_count_array(qb, tpr_new_b, fk_b)
            draws[per] = pk_b
            (ql, qh), (hl, hh), (kl, kh) = ci(qb), ci(ph_b), ci(pk_b)
            est_rows.append({"kind": kind, "period": per, "n": len(f), "q_cc": q, "q_cc_low": ql, "q_cc_high": qh,
                             "p_holdout_fpr": float(adjusted_count_array(q, tpr_new, fpr_hold)),
                             "p_holdout_fpr_low": hl, "p_holdout_fpr_high": hh,
                             "fpr_kind": fk,
                             "p_kind_fpr": float(adjusted_count_array(q, tpr_new, fk)),
                             "p_kind_fpr_low": kl, "p_kind_fpr_high": kh})
        ctrl = next((k for k in draws if k.startswith("1_")), None)
        post = next((k for k in draws if k.startswith("3_")), None)
        if ctrl and post:
            d = draws[post] - draws[ctrl]
            lo, hi = ci(d)
            row = next(r for r in est_rows if r["kind"] == kind and r["period"] == post)
            row.update({"change_vs_control": row["p_kind_fpr"] - next(
                r["p_kind_fpr"] for r in est_rows if r["kind"] == kind and r["period"] == ctrl),
                "change_low": lo, "change_high": hi})

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fpr_df, est_df = pd.DataFrame(fpr_rows), pd.DataFrame(est_rows)
    fpr_df.to_csv(OUT_DIR / f"{args.run}__selfpost_fpr.csv", index=False)
    est_df.to_csv(OUT_DIR / f"{args.run}__selfpost_estimates.csv", index=False)

    pct = lambda v: "" if pd.isna(v) else f"{100 * v:.1f}"                        # noqa: E731
    lines = [f"# Self-post calibration ({args.run}, threshold {thr:.3f})", "",
             "## FPR per kind (human self-posts of the control years)", "",
             "| Kind | Texts | n | Flagged | FPR % (95% CI) |", "|---|---|---|---|---|"]
    lines += [f"| {r.kind} | {r.texts} | {r.n:,} | {r.n_flagged:,} | {pct(r.fpr)} [{pct(r.fpr_low)}, {pct(r.fpr_high)}] |"
              for r in fpr_df.itertuples()]
    lines += ["", "## Fully AI-written share of self-posts, % (95% CI)", "",
              "| Kind | Period | n | Flagged share | With holdout FPR (current) | With kind FPR | Change vs control |",
              "|---|---|---|---|---|---|---|"]
    for r in est_df.itertuples():
        change = (f"{pct(r.change_vs_control)} [{pct(r.change_low)}, {pct(r.change_high)}]"
                  if "change_vs_control" in est_df.columns and not pd.isna(getattr(r, "change_vs_control", np.nan))
                  else "")
        lines.append(f"| {r.kind} | {r.period} | {r.n:,} | {pct(r.q_cc)} | "
                     f"{pct(r.p_holdout_fpr)} [{pct(r.p_holdout_fpr_low)}, {pct(r.p_holdout_fpr_high)}] | "
                     f"{pct(r.p_kind_fpr)} [{pct(r.p_kind_fpr_low)}, {pct(r.p_kind_fpr_high)}] | {change} |")
    lines += ["", f"TPR: holdout TPR of fully AI-written texts ({100 * tpr_new:.1f}%) for every kind.",
              f"Check rows: the kind FPR comes from {sets and list(sets)[0]}; the check years were not used to set it, "
              "so their share should be about 0%."]
    (OUT_DIR / f"{args.run}__selfpost_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWritten to {OUT_DIR}")


if __name__ == "__main__":
    main()
