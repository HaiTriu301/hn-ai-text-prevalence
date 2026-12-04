"""
zero_shot_predict.py
====================
INFERENCE ONLY: score a dataset with a zero-shot detector (perplexity GPT-2 or Binoculars).
Same input/output format as predict.py, so evaluate.py / compare_runs.py / calibrate.py
work for every detector. Score orientation: HIGHER = MORE LIKELY AI.
Binoculars is used only for the phase 2 comparison on RAID (and was checked on the HN test set);
the HN prevalence (phases 6-7) uses RoBERTa run B + perplexity (see config.DETECTORS).

Owner : TV3
Runs on: perplexity -> CPU is fine for a few thousand texts; binoculars -> local NVIDIA GPU

Input : parquet with a `text` column (other columns are kept)
Output: same rows + `score` (+ `detector` column)

Usage (paths relative to STORAGE_ROOT, see README):
  python scripts/detector/zero_shot_predict.py --detector perplexity \
      --input data/processed/raid_ratio1to3.parquet --split val \
      --output outputs/predictions/perplexity__raid13_val.parquet
  python scripts/detector/zero_shot_predict.py --detector perplexity \
      --input data/processed/hn_testset.parquet \
      --output outputs/predictions/perplexity__hn_testset.parquet
  python scripts/detector/zero_shot_predict.py --detector binoculars \
      --input data/processed/raid_ratio1to3.parquet --split val \
      --output outputs/predictions/binoculars__raid13_val.parquet      # phase 2 only
  # quick test on a subset
  python scripts/detector/zero_shot_predict.py --detector perplexity --input ... --output ... --limit 200
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as C                                  # noqa: E402
from src.text_utils import clean_text, word_count   # noqa: E402
from src.zero_shot import build_detector            # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="Score texts with a zero-shot detector.")
    p.add_argument("--detector", choices=["perplexity", "binoculars"], required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--text_col", default="text")
    p.add_argument("--split", default=None, help="keep only rows with this `split` value (e.g. val)")
    p.add_argument("--limit", type=int, default=None, help="score only the first N rows (testing)")
    p.add_argument("--clean", action="store_true", help="apply clean_text() before scoring")
    p.add_argument("--max_length", type=int, default=C.ZERO_SHOT_MAX_LENGTH)
    p.add_argument("--batch_size", type=int, default=None, help="default: 16 perplexity, 4 binoculars (halved automatically on GPU out-of-memory)")
    p.add_argument("--perplexity_model", default=C.PERPLEXITY_MODEL)
    p.add_argument("--observer", default=C.BINOCULARS_OBSERVER)
    p.add_argument("--performer", default=C.BINOCULARS_PERFORMER)
    return p.parse_args()


def main():
    args = parse_args()
    df = pd.read_parquet(args.input)
    if args.split:
        if "split" not in df.columns:
            sys.exit("ERROR: --split given but the input has no `split` column.")
        df = df[df["split"] == args.split]
    if args.limit:
        df = df.head(args.limit)
    df = df.reset_index(drop=True)
    if args.text_col not in df.columns:
        sys.exit(f"ERROR: column '{args.text_col}' not found. Columns: {list(df.columns)}")
    if args.clean:
        df[args.text_col] = df[args.text_col].map(clean_text)
    if "n_words" not in df.columns:
        df["n_words"] = df[args.text_col].map(word_count)

    detector = build_detector(args.detector, args.max_length, perplexity_model=args.perplexity_model,
                              observer=args.observer, performer=args.performer)
    batch_size = args.batch_size or (16 if args.detector == "perplexity" else 4)
    print(f"Scoring {len(df):,} texts with {args.detector} on {detector.device} ...")
    df["score"] = detector.score(df[args.text_col].tolist(), batch_size=batch_size)
    df["detector"] = args.detector

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"Predictions written: {out}")


if __name__ == "__main__":
    main()