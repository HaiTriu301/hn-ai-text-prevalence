"""
calibrate.py
============
Choose the decision threshold on HN data and measure the detector's TPR/FPR there.

Owner : TV4
Status: TODO (skeleton — interface and steps are fixed, implementation pending)
Runs on: local

Input :
  - outputs/predictions/<run>__hn_testset.parquet (scores from scripts/detector/predict.py on config.HN_TESTSET_PARQUET)
  - optionally: scores of real HN control-year texts (2019–2021) — all assumed human
Output:
  - outputs/reports/<run>__calibration.json — threshold, tpr, fpr (calibration split),
  - tpr/fpr on holdout, per-generator and per-mode TPR, FPR per kind (comment vs post)

Steps:
  1. Threshold = src.metrics.threshold_at_fpr(human scores of calibration split, config.TARGET_FPR).
  2. Report TPR/FPR at that threshold on calibration and on holdout (src.metrics.rates_at_threshold).
  3. Sanity check: FPR on real 2019–2021 HN texts should be close to config.TARGET_FPR.
  4. Save the calibration flags too (needed by the bootstrap in estimate_prevalence.py).

Usage:
  python scripts/analysis/calibrate.py --run A_ratio1
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as C   # noqa: E402,F401


def parse_args():
    p = argparse.ArgumentParser(description="Calibrate threshold on HN test set.")
    p.add_argument("--run", required=True)
    p.add_argument("--target_fpr", type=float, default=C.TARGET_FPR)
    return p.parse_args()


def main():
    args = parse_args()
    raise NotImplementedError("calibrate.py: not implemented yet — see the docstring for the planned steps.")


if __name__ == "__main__":
    main()
