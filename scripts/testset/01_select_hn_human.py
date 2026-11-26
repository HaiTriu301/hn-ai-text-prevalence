"""
01_select_hn_human.py
=====================
Select guaranteed-human HN texts from the pre-ChatGPT control years (2019–2021) for the self-made test set.

Owner : TV3
Status: TODO (skeleton — interface and steps are fixed, implementation pending)
Runs on: local or EC2 (pandas is enough on the clean sample)

Input :
  - cleaned HN texts for config.HN_CONTROL_YEARS (S3_HN_CLEAN or a local copy in data/interim/)
Output:
  - data/interim/hn_human_seed.parquet — id, kind, time, text_clean, n_words, story_title, parent_text

Steps:
  1. Load control-year texts; keep n_words in [config.HN_MIN_WORDS, config.MAX_WORDS].
  2. Stratify by year x kind x length bucket; draw config.TESTSET_N_HUMAN rows (seed = config.SEED).
  3. Attach context needed for generation: story title and parent comment text.
  4. Save; these rows are label 0 (human) and also the seeds for 02_generate_ai_versions.py.

Usage:
  python scripts/testset/01_select_hn_human.py
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as C   # noqa: E402,F401


def parse_args():
    p = argparse.ArgumentParser(description="Select human seed texts from HN 2019-2021.")
    p.add_argument("--input", default=str(C.INTERIM_DIR / "hn_clean_control.parquet"))
    p.add_argument("--out", default=str(C.INTERIM_DIR / "hn_human_seed.parquet"))
    p.add_argument("--n", type=int, default=C.TESTSET_N_HUMAN)
    return p.parse_args()


def main():
    args = parse_args()
    raise NotImplementedError("01_select_hn_human.py: not implemented yet — see the docstring for the planned steps.")


if __name__ == "__main__":
    main()
