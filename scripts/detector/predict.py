"""
predict.py
=============
INFERENCE ONLY: score any dataset with a trained detector.
Use it for the RAID val set of another run, the self-made Hacker News test set,
or a sample of Hacker News comments (single machine; the Spark version comes later).

Input : a parquet file with a `text` column (and optionally `label`, `id`, ... — all kept)
Output: the same rows + `score` (log-odds of AI: higher = more AI, used for every metric)
        + `prob` (probability of AI, 0..1, = sigmoid(score), for reading only)

Usage:
  # score the SAME evaluation set with every model, so runs are compared fairly
  python scripts/detector/predict.py --model_dir models/A_ratio1 \
      --input data/processed/raid_ratio1to3.parquet --split val \
      --output outputs/predictions/A_ratio1__raid_val_common.parquet

  # later: the self-made Hacker News test set
  python scripts/detector/predict.py --model_dir models/A_ratio1 \
      --input data/processed/hn_testset.parquet \
      --output outputs/predictions/A_ratio1__hn_testset.parquet
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as C                                         # noqa: E402
from src.inference import load_detector, score_texts, to_prob   # noqa: E402
from src.text_utils import clean_text, word_count           # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="Score texts with a trained detector.")
    p.add_argument("--model_dir", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--text_col", default="text")
    p.add_argument("--split", default=None, help="keep only rows with this value in the `split` column (e.g. val)")
    p.add_argument("--clean", action="store_true", help="apply clean_text() before scoring (for raw text)")
    p.add_argument("--max_length", type=int, default=C.MAX_LENGTH)
    p.add_argument("--batch_size", type=int, default=C.EVAL_BATCH_SIZE)
    return p.parse_args()


def main():
    args = parse_args()
    df = pd.read_parquet(args.input)
    if args.split:
        if "split" not in df.columns:
            sys.exit("ERROR: --split given but the input has no `split` column.")
        df = df[df["split"] == args.split].reset_index(drop=True)
    if args.text_col not in df.columns:
        sys.exit(f"ERROR: column '{args.text_col}' not found. Columns: {list(df.columns)}")
    if args.clean:
        df[args.text_col] = df[args.text_col].map(clean_text)
    if "n_words" not in df.columns:
        df["n_words"] = df[args.text_col].map(word_count)

    tokenizer, model, device = load_detector(args.model_dir)
    print(f"Scoring {len(df):,} texts on {device} ...")
    df["score"] = score_texts(df[args.text_col].tolist(), tokenizer, model, device,
                              batch_size=args.batch_size, max_length=args.max_length)
    df["prob"] = to_prob(df["score"])

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"Predictions written: {out}")


if __name__ == "__main__":
    main()
