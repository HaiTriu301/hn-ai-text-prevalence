"""
03_build_attacked_eval.py
=========================
PROCESSING ONLY: build the adversarial evaluation set for experiment E5.

In RAID every text (human and AI) also exists in 11 attacked versions; an attacked row points
to its original through `adv_source_id`. We take the VALIDATION texts of raid_ratio1to3.parquet
(never seen in training) and collect their attacked copies, so robustness is measured
without leakage.

Owner : TV3
Input : RAID train.parquet (config.RAID_TRAIN_PARQUET) + raid_ratio1to3.parquet (from 01_prepare_raid.py)
Output: config.RAID_ATTACKED_VAL_PARQUET with columns
        id, adv_source_id, source_id, text, label, model, domain, attack, n_words, split
        (rows with attack = "none" are the original val texts, so one file covers clean + attacked)

Evaluate with:
  python scripts/detector/predict.py --model_dir <STORAGE_ROOT>/models/<run> \
      --input <STORAGE_ROOT>/data/processed/raid_attacked_val.parquet \
      --output <STORAGE_ROOT>/outputs/predictions/<run>__raid_attacked_val.parquet
  python scripts/detector/evaluate.py --pred <that file> --threshold_rows "attack == 'none'"
  (threshold chosen on clean human texts, then TPR/FPR reported per attack)

Usage:
  python scripts/raid/03_build_attacked_eval.py
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
import pyarrow.dataset as ds

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as C                                  # noqa: E402
from src.text_utils import clean_text, word_count   # noqa: E402

OUT_COLUMNS = ["id", "adv_source_id", "source_id", "text", "label", "model", "domain",
               "attack", "n_words", "split"]


def parse_args():
    p = argparse.ArgumentParser(description="Build the attacked RAID validation set (E5).")
    p.add_argument("--input", default=str(C.RAID_TRAIN_PARQUET))
    p.add_argument("--ratio_file", default=str(C.raid_ratio_path(max(C.RAID_RATIOS))))
    p.add_argument("--out", default=str(C.RAID_ATTACKED_VAL_PARQUET))
    return p.parse_args()


def attacked_filter(dataset):
    """Rows that ARE attacked. 'none' may be stored as the string or as null after conversion."""
    attack = dataset.to_table(columns=["attack"]).to_pandas()["attack"]
    none_values = [v for v in attack.dropna().unique() if str(v).strip().lower() == "none"]
    if none_values:
        return ~ds.field("attack").isin(none_values) & ds.field("attack").is_valid()
    return ds.field("attack").is_valid()


def main():
    args = parse_args()
    val = pd.read_parquet(args.ratio_file)
    val = val[val["split"] == "val"].copy()
    if val.empty:
        sys.exit("ERROR: no val rows in the ratio file — run 01_prepare_raid.py first.")
    val_ids = val["id"].astype(str).tolist()
    print(f"[step 1] val texts (clean originals): {len(val):,}")

    dataset = ds.dataset(args.input, format="parquet")
    cols = ["id", "adv_source_id", "model", "attack", "domain", "generation"]
    row_filter = attacked_filter(dataset) & ds.field("adv_source_id").isin(val_ids)
    att = dataset.to_table(columns=cols, filter=row_filter).to_pandas()
    print(f"[step 2] attacked copies found: {len(att):,}")
    if att.empty:
        sys.exit("ERROR: no attacked rows point to the val ids — check `adv_source_id` in the RAID file.")

    # source_id / label of the original text (more reliable than the attacked row's own fields)
    origin = val.set_index(val["id"].astype(str))[["source_id", "label"]]
    att["adv_source_id"] = att["adv_source_id"].astype(str)
    att = att.join(origin, on="adv_source_id")
    att["id"] = att["id"].astype(str)
    att["text"] = att["generation"].map(clean_text)
    att["n_words"] = att["text"].map(word_count)
    att = att[att["n_words"] > 0].copy()
    att["split"] = "val"

    clean_rows = val.assign(adv_source_id=val["id"].astype(str), attack="none")
    out = pd.concat([clean_rows[OUT_COLUMNS], att[OUT_COLUMNS]], ignore_index=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.out, index=False)
    print("[step 3] rows per attack:")
    print(out.groupby(["attack", "label"]).size().unstack(fill_value=0).to_string())
    print(f"Written: {args.out}  ({len(out):,} rows)")


if __name__ == "__main__":
    main()
