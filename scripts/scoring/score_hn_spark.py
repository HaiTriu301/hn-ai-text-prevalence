"""
score_hn_spark.py
=================
Score every sampled (or full) HN text with the trained detector inside Spark.

Owner : TV4
Status: TODO (skeleton — interface and steps are fixed, implementation pending)
Runs on: EC2 Spark cluster (CPU; GPU optional)

Input :
  - config.S3_HN_SAMPLE (or S3_HN_CLEAN)
  - detector folder models/<run>/ (synced from config.S3_MODELS)
Output:
  - config.S3_HN_SCORED/<run>/ — id, kind, year, month, n_words, stratum, score (P(AI))

Steps:
  1. Broadcast-free loading: each executor loads the model once (lazy global inside the pandas_udf).
  2. pandas_udf(text_clean) -> src.inference.score_texts(...) returning float scores.
  3. Repartition by month to balance work; config.MAX_LENGTH truncation (same as training).
  4. Write partitioned by year/month; log rows/sec per worker to outputs/benchmarks/ (used by e4).

Usage:
  spark-submit scripts/scoring/score_hn_spark.py --run A_ratio1 --input s3a://<bucket>/hacker-news/sample
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as C   # noqa: E402,F401


def parse_args():
    p = argparse.ArgumentParser(description="Score HN texts with the detector in Spark.")
    p.add_argument("--run", required=True, help="model run name under models/")
    p.add_argument("--input", default=C.S3_HN_SAMPLE)
    p.add_argument("--output", default=C.S3_HN_SCORED)
    p.add_argument("--batch_size", type=int, default=C.EVAL_BATCH_SIZE)
    return p.parse_args()


def main():
    args = parse_args()
    raise NotImplementedError("score_hn_spark.py: not implemented yet — see the docstring for the planned steps.")


if __name__ == "__main__":
    main()
