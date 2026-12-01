"""
01_prepare_raid.py
==================
PROCESSING ONLY: build detector training datasets from RAID train.parquet.
(Checks and statistics are in 02_check_datasets.py.)

Requirements implemented here:
  [R1] Keep only the domains in config.RAID_DOMAINS.
  [R2] Keep only rows with attack = none.
  [R3] Clean texts with src.text_utils.clean_text (same function used for Hacker News);
       keep MIN_WORDS..MAX_WORDS words; drop duplicates and label conflicts.
  [R4] Human texts: keep all, one row per source_id.
  [R5] AI texts: only from sources whose human text was kept.
  [R6] Each source gets k AI texts from k different models; models rotate across sources.
  [R7] One dataset per ratio in config.RAID_RATIOS; the 1:1 set is a subset of the 1:3 set.
  [R8] Train/val split by source_id, shared by all ratio datasets.

Outputs (in data/processed/):
  raid_noattack_6dom_clean.parquet   all filtered + cleaned rows (not balanced)
  raid_ratio1to{k}.parquet           one file per ratio, columns include `label` and `split`

Usage:
  python scripts/raid/01_prepare_raid.py
  python scripts/raid/01_prepare_raid.py --input path/to/train.parquet
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
import pyarrow.dataset as ds

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as C                                              # noqa: E402
from src.text_utils import clean_text, stable_hash, word_count  # noqa: E402

OUT_COLUMNS = ["id", "source_id", "text", "label", "model", "domain",
               "decoding", "repetition_penalty", "n_words", "split"]


def parse_args():
    p = argparse.ArgumentParser(description="Build RAID detector datasets.")
    p.add_argument("--input", default=str(C.RAID_TRAIN_PARQUET), help="RAID train.parquet")
    p.add_argument("--out_dir", default=str(C.PROCESSED_DIR))
    return p.parse_args()


# -----------------------------------------------------------------------------
# Step 1. Detect how "no attack" is stored ([R2]).
#   If CSV -> Parquet was done with pandas, "none" may have become null.
# -----------------------------------------------------------------------------
def build_attack_filter(dataset):
    attack = dataset.to_table(columns=["attack"]).to_pandas()["attack"]
    none_values = [v for v in attack.dropna().unique() if str(v).strip().lower() == "none"]
    if none_values:
        print(f"[step 1] attack values treated as 'not attacked': {none_values}")
        return ds.field("attack").isin(none_values)
    if attack.isna().any():
        print("[step 1] no 'none' string found; treating null attack as 'not attacked'")
        return ds.field("attack").is_null()
    sys.exit(f"ERROR: no 'none' attack value. Values found: {attack.value_counts().head(15).to_dict()}")


# -----------------------------------------------------------------------------
# Step 2. Filter domains [R1] + no attack [R2]. Only matching rows are loaded.
# -----------------------------------------------------------------------------
def load_filtered(path: str) -> pd.DataFrame:
    dataset = ds.dataset(path, format="parquet")
    missing = [c for c in C.RAID_COLUMNS if c not in dataset.schema.names]
    if missing:
        sys.exit(f"ERROR: missing columns {missing}. Available: {dataset.schema.names}")
    row_filter = ds.field("domain").isin(C.RAID_DOMAINS) & build_attack_filter(dataset)
    df = dataset.to_table(columns=C.RAID_COLUMNS, filter=row_filter).to_pandas()
    print(f"[step 2] rows after domain + attack filter: {len(df):,}")
    return df


# -----------------------------------------------------------------------------
# Step 3. Clean [R3].
# -----------------------------------------------------------------------------
def clean(df: pd.DataFrame) -> pd.DataFrame:
    df["id"] = df["id"].astype("string")
    # a human text may have an empty source_id -> use its own id
    df["source_id"] = df["source_id"].astype("string").replace("", pd.NA).fillna(df["id"])
    df["text"] = df["generation"].map(clean_text)
    df["n_words"] = df["text"].map(word_count)
    df = df[(df["n_words"] >= C.MIN_WORDS) & (df["n_words"] <= C.MAX_WORDS)].copy()

    # same text labeled both human and AI -> drop all copies; then drop duplicates
    df["label"] = (df["model"] != "human").astype(int)
    n_labels = df.groupby("text")["label"].nunique()
    conflicts = set(n_labels[n_labels > 1].index)
    df = df[~df["text"].isin(conflicts)].drop_duplicates("text")
    print(f"[step 3] rows after cleaning: {len(df):,}")
    return df.drop(columns=["generation"])


# -----------------------------------------------------------------------------
# Step 4-6. Select human texts [R4], AI texts of the same sources [R5],
#           rank AI texts per source with model rotation [R6].
# -----------------------------------------------------------------------------
def select_and_rank(df: pd.DataFrame):
    human = df[df["label"] == 0].drop_duplicates("source_id").copy()
    kept_sources = set(human["source_id"])

    ai = df[(df["label"] == 1) & df["source_id"].isin(kept_sources)].copy()
    if ai.empty:
        sys.exit("ERROR: no AI text shares a source_id with a human text -> check source_id.")
    # one random text per (source, model): a model may have greedy/sampling/penalty variants
    ai = ai.sample(frac=1, random_state=C.SEED).drop_duplicates(["source_id", "model"])

    # rotation: each source starts at a different model, so models are evenly used overall
    models = sorted(ai["model"].unique())
    model_index = {m: i for i, m in enumerate(models)}
    # .astype("int64"): with pandas >= 3, map() on a pyarrow string column returns int64[pyarrow],
    # which does not support % -> force a plain numpy int column
    offset = ai["source_id"].map(lambda s: stable_hash(s) % len(models)).astype("int64")
    ai["prio"] = (ai["model"].map(model_index) - offset) % len(models)
    ai = ai.sort_values(["source_id", "prio"])
    ai["rank"] = ai.groupby("source_id").cumcount()      # 0 = first AI text of the source

    print(f"[step 4] human texts (= sources): {len(human):,}")
    print(f"[step 5] AI candidates (1 per source x model): {len(ai):,} from {len(models)} models")
    return human, ai, kept_sources


# -----------------------------------------------------------------------------
# Step 7. Train/val split by source [R8] — one table shared by all ratios.
# -----------------------------------------------------------------------------
def split_table(sources) -> dict:
    return {s: ("val" if stable_hash(s) % 100 < C.VAL_PERCENT else "train") for s in sources}


# -----------------------------------------------------------------------------
# Step 8. Build one dataset per ratio [R7]: AI rows with rank < k.
# -----------------------------------------------------------------------------
def build_ratio(human, ai, split_of, k: int) -> pd.DataFrame:
    data = pd.concat([human, ai[ai["rank"] < k]], ignore_index=True)
    data["split"] = data["source_id"].map(split_of)
    return data.sample(frac=1, random_state=C.SEED)[OUT_COLUMNS].reset_index(drop=True)


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = clean(load_filtered(args.input))
    df.to_parquet(out_dir / C.RAID_CLEAN_PARQUET.name, index=False)

    human, ai, kept_sources = select_and_rank(df)
    split_of = split_table(kept_sources)

    for k in C.RAID_RATIOS:
        data = build_ratio(human, ai, split_of, k)
        path = out_dir / C.raid_ratio_path(k).name
        data.to_parquet(path, index=False)
        print(f"[step 8] 1:{k} -> {path}  ({len(data):,} rows)")

    print("Done. Next: python scripts/raid/02_check_datasets.py")


if __name__ == "__main__":
    main()
