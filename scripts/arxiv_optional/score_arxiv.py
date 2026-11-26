"""
score_arxiv.py
==============
OPTIONAL EXTENSION — apply the same detector + calibration to arXiv abstracts as an external sanity check
(compare with the published arXiv estimates of Liang et al.). Only start after the HN pipeline is finished.

Owner : TV5 (optional)
Status: TODO (skeleton — interface and steps are fixed, implementation pending)
Runs on: local / Kaggle

Input :
  - arXiv metadata snapshot (Kaggle 'Cornell-University/arxiv'), abstracts 2019–2026, cs.* categories
Output:
  - outputs/reports/<run>__arxiv_prevalence_by_month.csv

Steps:
  1. Filter abstracts by category and date; clean with src.text_utils.clean_text.
  2. Score with src.inference.score_texts; apply HN-calibrated threshold AND an arXiv-specific check on 2019–2021.
  3. Estimate monthly prevalence with src.estimation; compare trend shape with the literature.

Usage:
  python scripts/arxiv_optional/score_arxiv.py --run A_ratio1 --input data/raw/arxiv/arxiv-metadata-oai-snapshot.json
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as C   # noqa: E402,F401


def parse_args():
    p = argparse.ArgumentParser(description="Optional: arXiv abstracts prevalence.")
    p.add_argument("--run", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--categories", nargs="*", default=["cs.CL", "cs.LG", "cs.AI"])
    return p.parse_args()


def main():
    args = parse_args()
    raise NotImplementedError("score_arxiv.py: not implemented yet — see the docstring for the planned steps.")


if __name__ == "__main__":
    main()
