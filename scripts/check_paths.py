"""
check_paths.py
==============
Print the paths resolved by config.py (local disk, Google Drive for desktop, or Colab)
and check that the input datasets are where the scripts expect them.

Run this first on every new machine:
  python scripts/check_paths.py
  python scripts/check_paths.py --create     # also create the empty output folders
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C   # noqa: E402


def source_of(name: str) -> str:
    if os.environ.get(f"HNAI_{name}"):
        return f"env HNAI_{name}"
    if C._LOCAL is not None and getattr(C._LOCAL, name, None):
        return "local_settings.py"
    return "default"


def status(path: Path) -> str:
    return "OK" if path.exists() else "MISSING"


def main():
    p = argparse.ArgumentParser(description="Show resolved paths and check inputs.")
    p.add_argument("--create", action="store_true", help="create missing output folders")
    args = p.parse_args()

    print(f"Repo (code)    : {C.ROOT}")
    print(f"STORAGE_ROOT   : {C.STORAGE_ROOT}   [{source_of('STORAGE_ROOT')}]  {status(C.STORAGE_ROOT)}")
    print()

    print("Inputs")
    hn_files = sorted(C.HN_RAW_DIR.glob("data/*/*.parquet")) if C.HN_RAW_DIR.exists() else []
    print(f"  HN_RAW_DIR         {C.HN_RAW_DIR}   [{source_of('HN_RAW_DIR')}]  {status(C.HN_RAW_DIR)}")
    if hn_files:
        size_gb = sum(f.stat().st_size for f in hn_files) / 1e9
        print(f"    {len(hn_files)} monthly files, {size_gb:.2f} GB, {hn_files[0].stem} .. {hn_files[-1].stem}")
    elif C.HN_RAW_DIR.exists():
        print("    no data/YYYY/YYYY-MM.parquet files found — check the folder layout")
    print(f"  RAID_TRAIN_PARQUET {C.RAID_TRAIN_PARQUET}   [{source_of('RAID_TRAIN_PARQUET')}]  "
          f"{status(C.RAID_TRAIN_PARQUET)}")
    print()

    print("Generated (created by the scripts)")
    out_dirs = [C.INTERIM_DIR, C.PROCESSED_DIR, C.MODELS_DIR,
                C.PREDICTIONS_DIR, C.REPORTS_DIR, C.FIGURES_DIR, C.BENCHMARKS_DIR]
    for d in out_dirs:
        if args.create and not d.exists():
            d.mkdir(parents=True, exist_ok=True)
        print(f"  {status(d):7s} {d}")
    for k in C.RAID_RATIOS:
        print(f"  {status(C.raid_ratio_path(k)):7s} {C.raid_ratio_path(k)}")
    print()
    print(f"S3_BUCKET (EC2 only): {C.S3_BUCKET}   [{source_of('S3_BUCKET')}]")

    if "drive" in str(C.STORAGE_ROOT).lower():
        print("\nGoogle Drive tip: mark the data/raw folder 'Available offline' (or use Mirror mode);"
              "\nstreamed files are downloaded on first read, which makes the first run slow.")


if __name__ == "__main__":
    main()
