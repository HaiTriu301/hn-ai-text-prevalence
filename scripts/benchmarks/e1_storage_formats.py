"""
e1_storage_formats.py
=====================
Experiment E1 — storage format: CSV vs JSON vs Parquet (snappy / zstd) for the same HN subset.

Owner : TV1
Status: TODO (skeleton — interface and steps are fixed, implementation pending)
Runs on: EC2 Spark cluster + S3

Input :
  - config.S3_HN_RAW (one or more years)
Output:
  - outputs/benchmarks/e1_storage_formats.csv — format, size_bytes, write_s, read_full_s, read_2cols_s, filter_s

Steps:
  1. Write the same DataFrame in each format to S3 (tmp prefix).
  2. Measure size on S3, full scan time, projection (2 columns) time, filtered count time.
  3. Repeat 3 times, report median; clear the tmp prefix at the end.

Usage:
  spark-submit scripts/benchmarks/e1_storage_formats.py --years 2023
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as C   # noqa: E402,F401


def parse_args():
    p = argparse.ArgumentParser(description="E1: storage format benchmark.")
    p.add_argument("--years", nargs="*", type=int, default=[2023])
    p.add_argument("--repeats", type=int, default=3)
    return p.parse_args()


def main():
    args = parse_args()
    raise NotImplementedError("e1_storage_formats.py: not implemented yet — see the docstring for the planned steps.")


if __name__ == "__main__":
    main()
