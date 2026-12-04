"""
calibrate.py   (step 7.1)
============
Choose the decision threshold of one detector on the HN test set and measure its error rates there.
The output is the "calibration sheet" that estimate_prevalence.py (7.2) uses to turn the raw monthly
flagged share q into an estimated AI share p = (q - FPR) / (TPR - FPR).

Owner : TV4
Runs on: local (pandas, a few seconds)

Detectors: config.DETECTORS — RoBERTa run B_ratio3_weighted (main) and perplexity (baseline).

Input : outputs/predictions/<run>__hn_testset.parquet   (step 5.5: predict.py / zero_shot_predict.py on the
        HN test set; needs label, score, split, and ideally generator, mode, kind, n_words)
Output: outputs/reports/calibration/<run>__calibration.json   threshold, holdout FPR / TPR with 95 % CIs
                                                               (overall, per mode, generator, generator x mode,
                                                               kind, length), sensitivity at other FPR targets
        outputs/reports/calibration/<run>__holdout_flags.parquet   one row per holdout text: label, mode,
                                                               generator, kind, flag (for the 7.2 bootstrap)
        outputs/reports/calibration/<run>__calibration.md     the same, readable

Steps:
  1. Threshold = the score that only TARGET_FPR (1 %) of the HUMAN texts of the calibration split exceed
     (src.metrics.threshold_at_fpr; flag rule: score > threshold).
  2. Apply it to the holdout split (never used to choose it): FPR on holdout humans, TPR on holdout AI texts —
     overall, for mode new (fully AI-written) and edit (AI-polished), per generator — with bootstrap CIs.
  3. For the prevalence: FPR, TPR(new) (main estimand: fully AI-written text, a lower bound of all AI use)
     and TPR(all modes) (scenario). Warn when TPR - FPR is too small for a stable correction.
  4. Sensitivity: the same at FPR 0.5 %, 2 %, 5 %.

Usage:
  python scripts/analysis/calibrate.py --run B_ratio3_weighted
  python scripts/analysis/calibrate.py --run perplexity
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as C                                              # noqa: E402
from src.estimation import bootstrap_means                      # noqa: E402
from src.metrics import threshold_at_fpr                        # noqa: E402

OUT_DIR = C.REPORTS_DIR / "calibration"
SENSITIVITY_FPRS = [0.005, 0.01, 0.02, 0.05]
MIN_TPR_GAP = 0.10   # TPR - FPR below this makes p = (q - FPR) / (TPR - FPR) very noisy


def parse_args():
    p = argparse.ArgumentParser(description="Step 7.1: threshold + holdout TPR/FPR of a detector on the HN test set.")
    p.add_argument("--run", required=True, help="detector / run name, e.g. B_ratio3_weighted or perplexity")
    p.add_argument("--pred", default=None, help="default: outputs/predictions/<run>__hn_testset.parquet")
    p.add_argument("--target_fpr", type=float, default=C.TARGET_FPR)
    p.add_argument("--rounds", type=int, default=C.BOOTSTRAP_ROUNDS)
    p.add_argument("--seed", type=int, default=C.SEED)
    return p.parse_args()


def rate(flags, rng, rounds) -> dict:
    """Share of flagged rows with a 95 % bootstrap CI."""
    f = np.asarray(flags, dtype=float)
    if len(f) == 0:
        return {"value": None, "ci_low": None, "ci_high": None, "n": 0}
    b = bootstrap_means(f, rounds, rng)
    lo, hi = np.quantile(b, [0.025, 0.975])
    return {"value": round(float(f.mean()), 6), "ci_low": round(float(lo), 6),
            "ci_high": round(float(hi), 6), "n": int(len(f))}


def by_group(df: pd.DataFrame, col: str, rng, rounds) -> dict:
    if col not in df.columns:
        return {}
    return {str(k): rate(g["flag"], rng, rounds) for k, g in df.groupby(col, dropna=False)}


def length_bucket(n_words: pd.Series) -> pd.Series:
    edges = C.HN_LENGTH_STRATA
    labels = [f"{a}-{b}" for a, b in zip(edges[:-1], edges[1:])]
    return pd.cut(n_words, bins=edges, labels=labels, right=False).astype(str)


def pct(x) -> str:
    return "—" if x is None else f"{100 * x:.2f} %"


def ci_text(d: dict) -> str:
    if not d or d.get("value") is None:
        return "—"
    return f"{pct(d['value'])}  [{pct(d['ci_low'])}, {pct(d['ci_high'])}]  (n={d['n']:,})"


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    pred = Path(args.pred) if args.pred else C.PREDICTIONS_DIR / f"{args.run}__hn_testset.parquet"
    if not pred.exists():
        sys.exit(f"ERROR: {pred} not found. Run step 5.5 (predict.py / zero_shot_predict.py on hn_testset.parquet).")
    df = pd.read_parquet(pred)
    for col in ("label", "score", "split"):
        if col not in df.columns:
            sys.exit(f"ERROR: column `{col}` missing in {pred}. Columns: {list(df.columns)}")
    df["score"] = df["score"].astype(float)
    df["label"] = df["label"].astype(int)
    if "n_words" in df.columns:
        df["length"] = length_bucket(df["n_words"])

    cal = df[df["split"] == "calibration"]
    hold = df[df["split"] == "holdout"].copy()
    if (cal["label"] == 0).sum() == 0 or hold.empty:
        sys.exit("ERROR: need human rows in split == 'calibration' and rows in split == 'holdout'.")

    # 1. threshold on calibration humans
    thr = threshold_at_fpr(cal["label"], cal["score"], args.target_fpr)
    cal_flag = cal["score"] > thr
    hold["flag"] = (hold["score"] > thr).astype(int)
    hum, ai = hold[hold["label"] == 0], hold[hold["label"] == 1]

    # 2. holdout rates with CIs
    fpr = rate(hum["flag"], rng, args.rounds)
    tpr_all = rate(ai["flag"], rng, args.rounds)
    tpr_mode = by_group(ai, "mode", rng, args.rounds)
    tpr_new = tpr_mode.get("new") or tpr_all
    gen_mode = {}
    if {"generator", "mode"} <= set(ai.columns):
        gen_mode = {f"{g} | {m}": rate(x["flag"], rng, args.rounds) for (g, m), x in ai.groupby(["generator", "mode"])}

    # 3. numbers for the prevalence
    warnings = []
    if "new" not in tpr_mode:
        warnings.append("no `mode == 'new'` rows: TPR(new) falls back to TPR(all modes)")
    for name, t in (("TPR(new)", tpr_new), ("TPR(all modes)", tpr_all)):
        if t["value"] - fpr["value"] < MIN_TPR_GAP:
            warnings.append(f"{name} - FPR = {t['value'] - fpr['value']:.3f} < {MIN_TPR_GAP}: "
                            f"the corrected share will be very noisy")

    # 4. sensitivity to the FPR target
    sens = []
    for f in SENSITIVITY_FPRS:
        t = threshold_at_fpr(cal["label"], cal["score"], f)
        fl = hold["score"] > t
        row = {"target_fpr": f, "threshold": round(float(t), 6),
               "holdout_fpr": round(float(fl[hold["label"] == 0].mean()), 6),
               "holdout_tpr_all": round(float(fl[hold["label"] == 1].mean()), 6)}
        if "mode" in hold.columns:
            row["holdout_tpr_new"] = round(float(fl[(hold["label"] == 1) & (hold["mode"] == "new")].mean()), 6)
        sens.append(row)

    result = {
        "run": args.run,
        "pred_file": str(pred),
        "target_fpr": args.target_fpr,
        "rule": "flag = score > threshold",
        "threshold": float(thr),
        "calibration": {"n_human": int((cal["label"] == 0).sum()), "n_ai": int((cal["label"] == 1).sum()),
                        "fpr": float(cal_flag[cal["label"] == 0].mean()),
                        "tpr_all": float(cal_flag[cal["label"] == 1].mean())},
        "holdout": {
            "n_human": int(len(hum)), "n_ai": int(len(ai)),
            "fpr": fpr, "tpr_all": tpr_all,
            "tpr_by_mode": tpr_mode,
            "tpr_by_generator": by_group(ai, "generator", rng, args.rounds),
            "tpr_by_generator_mode": gen_mode,
            "fpr_by_kind": by_group(hum, "kind", rng, args.rounds),
            "tpr_by_kind": by_group(ai, "kind", rng, args.rounds),
            "fpr_by_length": by_group(hum, "length", rng, args.rounds),
            "tpr_by_length": by_group(ai, "length", rng, args.rounds),
        },
        "for_estimation": {"fpr": fpr["value"], "tpr_new": tpr_new["value"], "tpr_all": tpr_all["value"],
                           "main": "tpr_new", "scenario": "tpr_all"},
        "sensitivity": sens,
        "warnings": warnings,
        "rounds": args.rounds,
        "seed": args.seed,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_json = OUT_DIR / f"{args.run}__calibration.json"
    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    keep = [c for c in ("id", "label", "generator", "mode", "kind", "length", "flag") if c in hold.columns]
    hold[keep].to_parquet(OUT_DIR / f"{args.run}__holdout_flags.parquet", index=False)

    # readable report
    lines = [f"# Calibration on the HN test set: {args.run}", "",
             f"Predictions: `{pred}`", "",
             f"- Threshold (only {args.target_fpr:.1%} of the {result['calibration']['n_human']:,} calibration "
             f"humans above it): **{thr:.4f}** (flag = score > threshold)",
             f"- Calibration split at that threshold: FPR {pct(result['calibration']['fpr'])}, "
             f"TPR {pct(result['calibration']['tpr_all'])}", "",
             "## Holdout (never used to choose the threshold)", "",
             "| Measure | Value [95 % CI] |", "|---|---|",
             f"| FPR (humans) | {ci_text(fpr)} |",
             f"| TPR all AI texts | {ci_text(tpr_all)} |"]
    lines += [f"| TPR mode = {k} | {ci_text(v)} |" for k, v in tpr_mode.items()]
    lines += [f"| TPR {k} | {ci_text(v)} |" for k, v in result["holdout"]["tpr_by_generator"].items()]
    lines += [f"| TPR {k} | {ci_text(v)} |" for k, v in gen_mode.items()]
    lines += ["", "## Used by estimate_prevalence.py (7.2)", "",
              f"- FPR = {pct(fpr['value'])}",
              f"- TPR(new) = {pct(tpr_new['value'])}  → main estimate: share of fully AI-written texts (lower bound)",
              f"- TPR(all modes) = {pct(tpr_all['value'])}  → scenario: about half of AI texts are AI-polished", "",
              "## FPR / TPR by kind and length (holdout)", "", "| Group | FPR | TPR |", "|---|---|---|"]
    for col in ("kind", "length"):
        fp, tp = result["holdout"][f"fpr_by_{col}"], result["holdout"][f"tpr_by_{col}"]
        for k in sorted(set(fp) | set(tp)):
            lines.append(f"| {col} = {k} | {ci_text(fp.get(k))} | {ci_text(tp.get(k))} |")
    lines += ["", "## Sensitivity to the FPR target", "",
              pd.DataFrame(sens).to_markdown(index=False, floatfmt=".4f")]
    if warnings:
        lines += ["", "## Warnings", ""] + [f"- {w}" for w in warnings]
    out_md = OUT_DIR / f"{args.run}__calibration.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"{args.run}: threshold {thr:.4f}  (calibration humans {result['calibration']['n_human']:,}, "
          f"FPR {pct(result['calibration']['fpr'])})")
    print(f"  holdout FPR      {ci_text(fpr)}")
    print(f"  holdout TPR all  {ci_text(tpr_all)}")
    for k, v in tpr_mode.items():
        print(f"  holdout TPR {k:<5}{ci_text(v)}")
    for w in warnings:
        print(f"  WARNING: {w}")
    print(f"Written: {out_json}\n         {out_md}\n         {OUT_DIR / f'{args.run}__holdout_flags.parquet'}")


if __name__ == "__main__":
    main()
