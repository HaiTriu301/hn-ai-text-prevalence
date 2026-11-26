"""
03_build_hn_testset.py
======================
Merge human seeds and AI versions into the final HN test set and split it into calibration / holdout.

Owner : TV3
Status: TODO (skeleton — interface and steps are fixed, implementation pending)
Runs on: local

Input :
  - data/interim/hn_human_seed.parquet
  - data/interim/hn_ai_generated.parquet
Output:
  - config.HN_TESTSET_PARQUET — text, label, kind, generator, mode, n_words, split (calibration | holdout)
  - outputs/reports/hn_testset_summary.md — counts per label / generator / mode / split

Steps:
  1. Concatenate human (label 0) and AI (label 1) rows; dedupe on text.
  2. Split by seed_id hash so a human text and its AI version always land in the same split.
  3. calibration share = config.TESTSET_CALIBRATION_SHARE; rest = holdout (never used for choosing thresholds).
  4. Write parquet + summary table.

Usage:
  python scripts/testset/03_build_hn_testset.py
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as C   # noqa: E402,F401


def parse_args():
    p = argparse.ArgumentParser(description="Build HN test set with calibration/holdout split.")
    p.add_argument("--human", default=str(C.INTERIM_DIR / "hn_human_seed.parquet"))
    p.add_argument("--ai", default=str(C.INTERIM_DIR / "hn_ai_generated.parquet"))
    p.add_argument("--out", default=str(C.HN_TESTSET_PARQUET))
    return p.parse_args()


def main():
    args = parse_args()
    raise NotImplementedError("03_build_hn_testset.py: not implemented yet — see the docstring for the planned steps.")


if __name__ == "__main__":
    main()
