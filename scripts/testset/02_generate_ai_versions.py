"""
02_generate_ai_versions.py
==========================
Create AI-written counterparts of the human seeds with 2–3 open instruct LLMs (label 1).

Owner : TV3
Status: TODO (skeleton — interface and steps are fixed, implementation pending)
Runs on: Kaggle / Colab GPU

Input :
  - data/interim/hn_human_seed.parquet
  - config.TESTSET_GENERATORS (Hugging Face model ids)
Output:
  - data/interim/hn_ai_generated.parquet — seed_id, generator, mode, prompt, text_clean, n_words

Steps:
  1. For each seed pick a generator (rotation by src.text_utils.stable_hash) and a mode from config.TESTSET_MODES.
  2. mode=new : 'Write a Hacker News comment replying to <parent> under story <title>' (target similar length).
  3. mode=edit: 'Polish the grammar and clarity of this comment, keep meaning' (simulates AI-assisted writing).
  4. Generate with sampling (temperature 0.7, top_p 0.95), max_new_tokens ~ 1.5 x seed length.
  5. Clean output with src.text_utils.clean_text; drop refusals / outputs outside length limits.
  6. Checkpoint every N rows so a Kaggle session timeout does not lose work.

Usage:
  python scripts/testset/02_generate_ai_versions.py --generator <hf_model_id> --mode new
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as C   # noqa: E402,F401


def parse_args():
    p = argparse.ArgumentParser(description="Generate AI versions of HN human seeds.")
    p.add_argument("--seeds", default=str(C.INTERIM_DIR / "hn_human_seed.parquet"))
    p.add_argument("--out", default=str(C.INTERIM_DIR / "hn_ai_generated.parquet"))
    p.add_argument("--generator", default=None, help="override config.TESTSET_GENERATORS")
    p.add_argument("--mode", choices=C.TESTSET_MODES, default=None)
    p.add_argument("--batch_size", type=int, default=16)
    return p.parse_args()


def main():
    args = parse_args()
    raise NotImplementedError("02_generate_ai_versions.py: not implemented yet — see the docstring for the planned steps.")


if __name__ == "__main__":
    main()
