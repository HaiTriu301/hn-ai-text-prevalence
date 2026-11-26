"""
plots.py
========
Make all figures for the report and slides from the CSV outputs (no heavy computation here).

Owner : TV5
Status: TODO (skeleton — interface and steps are fixed, implementation pending)
Runs on: local

Input :
  - outputs/reports/*.csv, *.json
  - outputs/benchmarks/*.csv
Output:
  - outputs/figures/*.png — prevalence over time (comments vs posts, ChatGPT release marked),
  - ROC curves of runs A/B/C, TPR by generator, benchmark charts (E1–E4)

Steps:
  1. One function per figure; each reads one CSV/JSON and writes one PNG (dpi 200).
  2. Mark 2022-11-30 (ChatGPT release) as a vertical line on time-series plots.
  3. Copy final figures to report/figures/.

Usage:
  python scripts/analysis/plots.py --run A_ratio1
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as C   # noqa: E402,F401


def parse_args():
    p = argparse.ArgumentParser(description="Generate report figures.")
    p.add_argument("--run", required=True)
    p.add_argument("--which", nargs="*", default=["all"])
    return p.parse_args()


def main():
    args = parse_args()
    raise NotImplementedError("plots.py: not implemented yet — see the docstring for the planned steps.")


if __name__ == "__main__":
    main()
