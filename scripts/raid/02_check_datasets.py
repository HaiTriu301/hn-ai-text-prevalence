"""
02_check_datasets.py
====================
CHECKS + STATISTICS for the datasets built by 01_prepare_raid.py.
Does not modify any data.

Checks (the script exits with an error if one fails):
  [R4] one human text per source
  [R5] every AI text belongs to a source that has a human text
  [R6] within a source, AI texts come from different models
  [R7] same human texts in every ratio; AI texts of 1:1 are a subset of the larger ratios;
       human:AI ratio is about 1:k
  [R8] each source is on one side only (train or val), identically across ratios

Statistics (written to outputs/reports/datasets/):
  - rows by split x label, AI texts by model, rows by domain x label
  - word-count summary by label (length bias check: if AI texts are much longer,
    the detector could learn "long = AI")

Usage:
  python scripts/raid/02_check_datasets.py
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as C   # noqa: E402

OUT_DIR = C.REPORTS_DIR / "datasets"


def check(condition: bool, message: str, failures: list):
    status = "PASS" if condition else "FAIL"
    print(f"  [{status}] {message}")
    if not condition:
        failures.append(message)


def check_dataset(k: int, data: pd.DataFrame, failures: list):
    human = data[data["label"] == 0]
    ai = data[data["label"] == 1]
    print(f"\n=== Dataset 1:{k} ({len(data):,} rows) ===")
    check(human["source_id"].is_unique, "[R4] one human text per source", failures)
    check(ai["source_id"].isin(set(human["source_id"])).all(), "[R5] no orphan AI texts", failures)
    per_src = ai.groupby("source_id")["model"]
    check((per_src.nunique() == per_src.size()).all(), "[R6] different models within each source", failures)
    check((per_src.size() <= k).all(), f"[R6] at most {k} AI texts per source", failures)
    check((data.groupby("source_id")["split"].nunique() == 1).all(), "[R8] each source on one side only", failures)
    check(data["split"].isin(["train", "val"]).all(), "[R8] every row has a split", failures)
    ratio = len(ai) / max(len(human), 1)
    check(0.8 * k <= ratio <= k, f"[R7] human:AI ratio = 1:{ratio:.2f} (target 1:{k})", failures)


def stats_tables(k: int, data: pd.DataFrame) -> dict:
    return {
        "split_x_label": data.groupby(["split", "label"]).size().unstack(fill_value=0),
        "ai_by_model": data[data["label"] == 1]["model"].value_counts().rename("n").to_frame(),
        "domain_x_label": data.groupby(["domain", "label"]).size().unstack(fill_value=0),
        "words_by_label": data.groupby("label")["n_words"].describe()[["mean", "25%", "50%", "75%", "max"]].round(1),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    failures = []
    datasets = {}
    for k in C.RAID_RATIOS:
        path = C.raid_ratio_path(k)
        if not path.exists():
            sys.exit(f"ERROR: {path} not found. Run scripts/raid/01_prepare_raid.py first.")
        datasets[k] = pd.read_parquet(path)
        check_dataset(k, datasets[k], failures)

    # cross-dataset checks [R7] [R8]
    ks = sorted(datasets)
    if len(ks) > 1:
        print("\n=== Across datasets ===")
        base = datasets[ks[0]]
        base_h = set(base.loc[base["label"] == 0, "id"])
        base_ai = set(base.loc[base["label"] == 1, "id"])
        base_split = base.drop_duplicates("source_id").set_index("source_id")["split"]
        for k in ks[1:]:
            d = datasets[k]
            check(set(d.loc[d["label"] == 0, "id"]) == base_h, f"[R7] same human texts in 1:{ks[0]} and 1:{k}", failures)
            check(base_ai.issubset(set(d.loc[d["label"] == 1, "id"])), f"[R7] AI texts of 1:{ks[0]} are a subset of 1:{k}", failures)
            other_split = d.drop_duplicates("source_id").set_index("source_id")["split"]
            same = other_split.reindex(base_split.index).eq(base_split).all()
            check(bool(same), f"[R8] same train/val split in 1:{ks[0]} and 1:{k}", failures)

    # statistics report
    lines = ["# RAID dataset report", ""]
    for k, data in datasets.items():
        lines += [f"## Ratio 1:{k}  ({len(data):,} rows)", ""]
        for name, table in stats_tables(k, data).items():
            table.to_csv(OUT_DIR / f"ratio1to{k}_{name}.csv")
            lines += [f"### {name}", "", table.to_markdown(), ""]
    lines += ["## Checks", "", "All checks passed." if not failures else
              "FAILED:\n" + "\n".join(f"- {f}" for f in failures)]
    report = OUT_DIR / "dataset_report.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nReport written: {report}")

    if failures:
        sys.exit(f"{len(failures)} check(s) failed.")
    print("All checks passed.")


if __name__ == "__main__":
    main()
