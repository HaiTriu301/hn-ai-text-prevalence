"""
01_select_hn_human.py   (step 5.2)
=====================
Pick the HN texts of the test set from the control-year export (all written by humans, 2019–2021):
  role = "human" : TESTSET_N_HUMAN texts kept as they are            -> label 0 in the test set
  role = "seed"  : TESTSET_N_AI texts used as sources for 5.3 (AI versions) -> never label 0
The two groups are disjoint. Sampling is stratified by year x kind x length stratum, proportional
to the export, so the test set has the same mix as the control years.

Owner : TV4
Runs on: local (pandas). Run ONCE for the whole team, then share the output on Drive.

Input : data/interim/hn_clean_control/   (folder or file copied from S3 after 5.1)
Output: data/interim/hn_human_seed.parquet   id, role, kind, year, text_clean, n_words, length_stratum,
                                            story_title, parent_id, parent_text
        data/interim/hn_testset_source_ids.csv   every id used (exclude them from the 2019–2021 check in phase 7)

Usage:
  python scripts/testset/01_select_hn_human.py
  python scripts/testset/01_select_hn_human.py --n_human 3000 --n_seed 3000     # smaller test set
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as C   # noqa: E402

COLUMNS = ["id", "role", "kind", "year", "text_clean", "n_words", "length_stratum",
           "story_title", "parent_id", "parent_text"]


def parse_args():
    p = argparse.ArgumentParser(description="Step 5.2: select human texts and seeds for the HN test set.")
    p.add_argument("--input", default=str(C.INTERIM_DIR / "hn_clean_control"))
    p.add_argument("--out", default=str(C.INTERIM_DIR / "hn_human_seed.parquet"))
    p.add_argument("--n_human", type=int, default=C.TESTSET_N_HUMAN)
    p.add_argument("--n_seed", type=int, default=C.TESTSET_N_AI)
    p.add_argument("--min_words", type=int, default=C.HN_MIN_WORDS)
    p.add_argument("--max_words", type=int, default=C.MAX_WORDS)
    return p.parse_args()


def length_stratum(n: pd.Series) -> pd.Series:
    edges = C.HN_LENGTH_STRATA
    labels = [f"{a}-{b}" for a, b in zip(edges[:-1], edges[1:])]
    return pd.cut(n, bins=edges, labels=labels, right=False).astype(str)


def main():
    args = parse_args()
    src = Path(args.input)
    if not src.exists() and Path(str(src) + ".parquet").exists():
        src = Path(str(src) + ".parquet")
    df = pd.read_parquet(src)
    print(f"[step 1] rows in export: {len(df):,}")

    df = df[df["n_words"].between(args.min_words, args.max_words)]
    df = df[df["text_clean"].fillna("").str.len() > 0]
    if "parent_text" in df.columns:   # a comment without context cannot get a mode=new version
        df = df[~((df["kind"] == "comment") & (df["parent_text"].fillna("").str.len() == 0))]
    df = df.drop_duplicates(subset="text_clean").drop_duplicates(subset="id")
    df["length_stratum"] = length_stratum(df["n_words"])
    print(f"[step 2] usable rows after filters / dedup: {len(df):,}")

    need = args.n_human + args.n_seed
    if len(df) < need:
        print(f"WARNING: only {len(df):,} usable rows for {need:,} requested; splitting what is available.")
        need = len(df)
    frac = need / len(df)
    strata = ["year", "kind", "length_stratum"]
    picked = df.groupby(strata, group_keys=False).sample(frac=min(1.0, frac * 1.02), random_state=C.SEED)
    picked = picked.sample(n=min(need, len(picked)), random_state=C.SEED).reset_index(drop=True)

    rng = np.random.default_rng(C.SEED)
    order = rng.permutation(len(picked))
    n_h = round(len(picked) * args.n_human / (args.n_human + args.n_seed))
    picked["role"] = "seed"
    picked.loc[order[:n_h], "role"] = "human"
    print(f"[step 3] picked {len(picked):,}: human {int((picked.role == 'human').sum()):,} / "
          f"seed {int((picked.role == 'seed').sum()):,}")

    for c in COLUMNS:
        if c not in picked.columns:
            picked[c] = None
    picked["id"] = picked["id"].astype(str)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    picked[COLUMNS].to_parquet(out, index=False)
    picked[["id", "role"]].to_csv(out.parent / "hn_testset_source_ids.csv", index=False)

    print("[step 4] mix (rows per role x kind x length stratum):")
    print(picked.groupby(["role", "kind", "length_stratum"]).size().unstack(fill_value=0).to_string())
    print(f"Written: {out}\n         {out.parent / 'hn_testset_source_ids.csv'}")


if __name__ == "__main__":
    main()
