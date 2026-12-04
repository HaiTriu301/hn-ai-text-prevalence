"""
estimate_prevalence.py
======================
Estimate the monthly share of AI-generated text on HN (comments and self-posts) with confidence intervals.

Owner : TV5
Status: TODO (skeleton — interface and steps are fixed, implementation pending)
Runs on: local (scored data is small after aggregation) or Spark for the aggregation step

Input :
  - data/processed/scored_<run>/ (local copy of config.S3_HN_SCORED/<run>_export/; 1,000 random rows per
    month = config.HN_SCORE_PER_MONTH; <run> = B_ratio3_weighted or perplexity)
  - outputs/reports/<run>__calibration.json
Output:
  - outputs/reports/<run>__prevalence_by_month.csv — month, kind, n, q_cc (raw weighted flagged share),
    p_acc (adjusted with TPR(new), main), p_acc_all (adjusted with TPR(all modes), scenario), ci_low, ci_high
    (input of scripts/analysis/breakpoint_its.py, value column p_acc)
  - outputs/reports/<run>__prevalence_by_length.csv — same, split by length stratum

Steps:
  1. Flag = score > calibrated threshold.
  2. Per month x kind: q = weighted mean(flag) with the sample's `weight` column;
     p_acc = src.estimation.adjusted_count(q_cc, tpr, fpr), clipped to [0, 1].
     Main: tpr = TPR(new) (share of fully AI-written texts, a lower bound); scenario: TPR(all modes).
  3. CI = src.estimation.bootstrap_ci (resamples HN flags AND calibration flags).
  4. With ~1,000 rows per month one month is noisy (about ±6 points): also report quarterly / yearly
     pools; the 2022-12 break test (phase 7.3) runs on the monthly series.
  5. Control check: p_acc for 2019–2021 should be ~0 (if not, report it as detector bias).

Usage:
  python scripts/analysis/estimate_prevalence.py --run B_ratio3_weighted
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as C   # noqa: E402,F401


def parse_args():
    p = argparse.ArgumentParser(description="Monthly AI-text prevalence with bootstrap CI.")
    p.add_argument("--run", required=True)
    p.add_argument("--scored", default=None, help="path to scored parquet (default: S3_HN_SCORED/<run>)")
    p.add_argument("--rounds", type=int, default=C.BOOTSTRAP_ROUNDS)
    return p.parse_args()


def main():
    args = parse_args()
    raise NotImplementedError("estimate_prevalence.py: not implemented yet — see the docstring for the planned steps.")


if __name__ == "__main__":
    main()
