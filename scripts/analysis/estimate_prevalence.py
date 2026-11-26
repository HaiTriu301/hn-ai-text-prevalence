"""
estimate_prevalence.py
======================
Estimate the monthly share of AI-generated text on HN (comments and self-posts) with confidence intervals.

Owner : TV5
Status: TODO (skeleton — interface and steps are fixed, implementation pending)
Runs on: local (scored data is small after aggregation) or Spark for the aggregation step

Input :
  - config.S3_HN_SCORED/<run>/ (or a local copy)
  - outputs/reports/<run>__calibration.json
Output:
  - outputs/reports/<run>__prevalence_by_month.csv — month, kind, n, q (raw flagged share),
  - p_hat (adjusted), ci_low, ci_high
  - outputs/reports/<run>__prevalence_by_length.csv — same, split by length stratum

Steps:
  1. Flag = score >= calibrated threshold.
  2. Per month x kind: q = mean(flag); p_hat = src.estimation.adjusted_count(q, tpr, fpr).
  3. CI = src.estimation.bootstrap_ci (resamples HN flags AND calibration flags).
  4. Weight strata back to population sizes from outputs/reports/hn_sample_sizes.csv.
  5. Control check: p_hat for 2019–2021 should be ~0 (if not, report it as detector bias).

Usage:
  python scripts/analysis/estimate_prevalence.py --run A_ratio1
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
