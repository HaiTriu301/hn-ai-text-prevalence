"""
03_build_hn_testset.py   (step 5.4)
======================
Merge the human texts (role == "human" from 5.2) and the AI versions of every generator (5.3) into the
HN test set, and split it into calibration (choose thresholds) / holdout (report TPR and FPR).

Owner : TV4
Runs on: local

Input : data/interim/hn_human_seed.parquet
        data/interim/hn_ai_generated__*.parquet   (one file per generator; only rows with ok == True)
Output: config.HN_TESTSET_PARQUET  (data/processed/hn_testset.parquet)
          id, text, label (0 human / 1 AI), kind, generator, mode (human | new | edit), n_words, seed_id, split
        outputs/reports/hn_testset_summary.md   counts per label / generator / mode / split + missing seeds

Usage:
  python scripts/testset/03_build_hn_testset.py
"""

import argparse
import glob
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as C                                                  # noqa: E402
from src.generation import assign_generator, slug                   # noqa: E402
from src.text_utils import stable_hash                              # noqa: E402

COLUMNS = ["id", "text", "label", "kind", "generator", "mode", "n_words", "seed_id", "split"]


def parse_args():
    p = argparse.ArgumentParser(description="Step 5.4: build the HN test set.")
    p.add_argument("--human", default=str(C.INTERIM_DIR / "hn_human_seed.parquet"))
    p.add_argument("--ai", nargs="*", default=[str(C.INTERIM_DIR / "hn_ai_generated__*.parquet")])
    p.add_argument("--out", default=str(C.HN_TESTSET_PARQUET))
    p.add_argument("--calibration_share", type=float, default=C.TESTSET_CALIBRATION_SHARE)
    return p.parse_args()


def split_of(key, share: float) -> str:
    return "calibration" if stable_hash(f"split:{key}") % 1000 < 1000 * share else "holdout"


def main():
    args = parse_args()
    seeds = pd.read_parquet(args.human)
    seeds["id"] = seeds["id"].astype(str)

    human = seeds[seeds["role"] == "human"]
    h = pd.DataFrame({"id": human["id"], "text": human["text_clean"], "label": 0, "kind": human["kind"],
                      "generator": "human", "mode": "human", "n_words": human["n_words"], "seed_id": human["id"]})

    files = sorted({f for pat in args.ai for f in glob.glob(pat)})
    if not files:
        sys.exit(f"ERROR: no AI files match {args.ai}")
    ai = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    print("AI files:", *files, sep="\n  ")
    n_all = len(ai)
    ai = ai[ai["ok"]].drop_duplicates(subset="seed_id").drop_duplicates(subset="text_clean")
    a = pd.DataFrame({"id": ai["seed_id"].astype(str) + "__" + ai["generator"].map(slug),
                      "text": ai["text_clean"], "label": 1, "kind": ai["kind"], "generator": ai["generator"],
                      "mode": ai["mode"], "n_words": ai["n_words"], "seed_id": ai["seed_id"].astype(str)})

    test = pd.concat([h, a], ignore_index=True)
    test = test[~test.duplicated(subset="text", keep="first")]      # a human text identical to an AI one
    test["split"] = test["seed_id"].map(lambda k: split_of(k, args.calibration_share))                    # same key -> same side, reproducible
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    test[COLUMNS].to_parquet(args.out, index=False)

    # coverage check: seeds assigned to each generator vs usable AI texts
    s = seeds[seeds["role"] == "seed"]
    expected = s["id"].map(lambda i: assign_generator(i, list(C.TESTSET_GENERATORS))).value_counts() \
        if C.TESTSET_GENERATORS else pd.Series(dtype=int)
    got = a["generator"].value_counts()
    cover = pd.DataFrame({"seeds_assigned": expected, "ai_texts_ok": got}).fillna(0).astype(int)

    table = test.groupby(["split", "label", "generator", "mode"]).size().rename("rows").reset_index()
    lines = ["# HN test set", "", f"- Rows: {len(test):,} (human {int((test.label == 0).sum()):,} / "
             f"AI {int((test.label == 1).sum()):,})", f"- AI rows generated: {n_all:,}, usable (ok): {len(ai):,}",
             f"- Calibration share: {args.calibration_share}", "", "## Rows", "",
             table.to_markdown(index=False), "", "## Coverage per generator", "", cover.to_markdown(), ""]
    rep = C.REPORTS_DIR / "hn_testset_summary.md"
    rep.parent.mkdir(parents=True, exist_ok=True)
    rep.write_text("\n".join(lines), encoding="utf-8")
    print(table.to_string(index=False))
    print("\nCoverage per generator:\n" + cover.to_string())
    if (cover["ai_texts_ok"] < 0.8 * cover["seeds_assigned"]).any():
        print("WARNING: a generator produced < 80 % of its seeds — finish or rerun its 5.3 command.")
    print(f"Written: {args.out}\n         {rep}")


if __name__ == "__main__":
    main()
