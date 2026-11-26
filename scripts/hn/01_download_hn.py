"""
01_download_hn.py
=================
Download Hacker News monthly parquet files from Hugging Face (open-index/hacker-news)
into data/raw/hn/, then (optionally) sync them to S3.

Owner : TV2
Input : Hugging Face dataset `config.HN_REPO_ID`
Output: data/raw/hn/data/YYYY/YYYY-MM.parquet  (+ stats.csv)

Usage:
  python scripts/hn/01_download_hn.py --test                 # one month only (2024-01) to try things out
  python scripts/hn/01_download_hn.py                        # all years in config.HN_YEARS
  python scripts/hn/01_download_hn.py --sync_s3              # then: aws s3 sync to config.S3_HN_RAW
"""

import argparse
import subprocess
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as C   # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="Download Hacker News parquet files.")
    p.add_argument("--test", action="store_true", help="download only data/2024/2024-01.parquet")
    p.add_argument("--years", nargs="*", type=int, default=C.HN_YEARS)
    p.add_argument("--out_dir", default=str(C.HN_RAW_DIR))
    p.add_argument("--sync_s3", action="store_true", help="aws s3 sync the folder to config.S3_HN_RAW")
    return p.parse_args()


def main():
    args = parse_args()
    patterns = (["data/2024/2024-01.parquet"] if args.test
                else [f"data/{y}/*" for y in args.years]) + ["stats.csv"]
    print(f"Downloading {patterns} -> {args.out_dir}")
    snapshot_download(repo_id=C.HN_REPO_ID, repo_type="dataset",
                      allow_patterns=patterns, local_dir=args.out_dir, max_workers=8)
    print("Download finished.")

    if args.sync_s3:
        s3 = C.S3_HN_RAW.replace("s3a://", "s3://")
        print(f"Syncing to {s3} ...")
        subprocess.run(["aws", "s3", "sync", args.out_dir, s3], check=True)
        print("Sync finished.")


if __name__ == "__main__":
    main()
