"""
e3_workers.py
=============
Experiment E3 — resource scaling: same job with 1, 2, 3, 4 Spark workers (strong scaling, speedup, efficiency).

Owner : TV1
Status: TODO (skeleton — interface and steps are fixed, implementation pending)
Runs on: EC2 (docker compose up --scale spark-worker=N, restart between runs)

Input :
  - config.S3_HN_RAW (fixed size, e.g. 4 years)
Output:
  - outputs/benchmarks/e3_workers.csv — n_workers, cores, etl_s, agg_s, speedup, efficiency

Steps:
  1. The script is run once per worker count; it reads the live worker count from the Spark master.
  2. Run ETL + aggregation; append timings to the CSV.
  3. speedup = T(1) / T(N); efficiency = speedup / N (computed when all runs are present).

Usage:
  docker compose -f infra/docker-compose.yml up -d --scale spark-worker=3 && spark-submit scripts/benchmarks/e3_workers.py
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as C   # noqa: E402,F401


def parse_args():
    p = argparse.ArgumentParser(description="E3: worker scaling benchmark.")
    p.add_argument("--years", nargs="*", type=int, default=[2020, 2021, 2022, 2023])
    p.add_argument("--repeats", type=int, default=3)
    return p.parse_args()


def main():
    args = parse_args()
    raise NotImplementedError("e3_workers.py: not implemented yet — see the docstring for the planned steps.")


if __name__ == "__main__":
    main()
