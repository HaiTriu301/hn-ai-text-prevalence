"""
e4_scoring_throughput.py
========================
Experiment E4 — detector inference throughput: texts/second vs batch size, max_length, workers, CPU vs GPU.

Owner : TV4
Status: TODO (skeleton — interface and steps are fixed, implementation pending)
Runs on: EC2 (CPU, Spark) and Kaggle (GPU, single process)

Input :
  - a fixed 20k-row slice of config.S3_HN_SAMPLE
  - models/<run>/
Output:
  - outputs/benchmarks/e4_scoring_throughput.csv — device, n_workers, batch_size, max_length, rows, seconds, rows_per_s
  - estimated cost/time to score the full HN 2019–2026 (rows_per_s x number of texts)

Steps:
  1. Grid over batch_size {16, 32, 64} and max_length {128, 256, 512}.
  2. Single-process run with src.inference.score_texts; Spark run with scripts/scoring/score_hn_spark.py logic.
  3. Use the measured throughput to justify full scoring vs sampling in the report.

Usage:
  python scripts/benchmarks/e4_scoring_throughput.py --run A_ratio1 --device cpu
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as C   # noqa: E402,F401


def parse_args():
    p = argparse.ArgumentParser(description="E4: scoring throughput benchmark.")
    p.add_argument("--run", required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--rows", type=int, default=20000)
    return p.parse_args()


def main():
    args = parse_args()
    raise NotImplementedError("e4_scoring_throughput.py: not implemented yet — see the docstring for the planned steps.")


if __name__ == "__main__":
    main()
