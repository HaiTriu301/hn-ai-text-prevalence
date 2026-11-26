"""
e2_data_scale.py
================
Experiment E2 — data scaling: runtime of ETL + aggregation for 1, 2, 4, 8 years of HN on a fixed cluster.

Owner : TV1
Status: TODO (skeleton — interface and steps are fixed, implementation pending)
Runs on: EC2 Spark cluster

Input :
  - config.S3_HN_RAW
Output:
  - outputs/benchmarks/e2_data_scale.csv — n_years, n_rows, input_bytes, etl_s, agg_s, rows_per_s

Steps:
  1. For each data size run the same pipeline as scripts/hn/03_etl_hn.py (import its functions).
  2. Record wall time per stage from the Spark listener / time.perf_counter.
  3. Repeat 3 times, report median; plot runtime vs data size (expect ~linear).

Usage:
  spark-submit scripts/benchmarks/e2_data_scale.py --sizes 1 2 4 8
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as C   # noqa: E402,F401


def parse_args():
    p = argparse.ArgumentParser(description="E2: data scaling benchmark.")
    p.add_argument("--sizes", nargs="*", type=int, default=[1, 2, 4, 8])
    p.add_argument("--repeats", type=int, default=3)
    return p.parse_args()


def main():
    args = parse_args()
    raise NotImplementedError("e2_data_scale.py: not implemented yet — see the docstring for the planned steps.")


if __name__ == "__main__":
    main()
