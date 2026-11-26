"""
04_sample_hn.py
===============
Draw a stratified monthly sample from the cleaned HN texts (used for scoring when full scoring is too slow).

Owner : TV2
Status: TODO (skeleton — interface and steps are fixed, implementation pending)
Runs on: EC2 Spark cluster

Input :
  - config.S3_HN_CLEAN (output of 03_etl_hn.py)
Output:
  - config.S3_HN_SAMPLE — same schema + column `stratum`, partitioned by year/month
  - outputs/reports/hn_sample_sizes.csv — rows per month x kind x stratum

Steps:
  1. Assign length stratum from config.HN_LENGTH_STRATA.
  2. Comments: sample config.HN_SAMPLE_PER_MONTH per month, proportional to strata (sampleBy, seed=config.SEED).
  3. Self-written posts (Ask HN / Show HN): keep all (they are few).
  4. Write sample + a CSV of realised sample sizes (needed to weight estimates back to the population).

Usage:
  spark-submit scripts/hn/04_sample_hn.py
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as C   # noqa: E402,F401


def parse_args():
    p = argparse.ArgumentParser(description="Stratified monthly sample of clean HN texts.")
    p.add_argument("--input", default=C.S3_HN_CLEAN)
    p.add_argument("--output", default=C.S3_HN_SAMPLE)
    p.add_argument("--per_month", type=int, default=C.HN_SAMPLE_PER_MONTH)
    return p.parse_args()


def main():
    args = parse_args()
    raise NotImplementedError("04_sample_hn.py: not implemented yet — see the docstring for the planned steps.")


if __name__ == "__main__":
    main()
