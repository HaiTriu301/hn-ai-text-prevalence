"""
03_etl_hn.py
============
Clean the raw Hacker News dump into one row per scorable text (comment or self-written post).

Owner : TV2
Status: TODO (skeleton — interface and steps are fixed, implementation pending)
Runs on: EC2 Spark cluster (infra/docker-compose.yml), data on S3

Input :
  - config.S3_HN_RAW — monthly parquet files (id, type, by, time, text, parent, deleted, dead, title, ...)
Output:
  - config.S3_HN_CLEAN — parquet partitioned by year/month with columns:
  - id, kind (comment | ask_hn | show_hn | other_self_post), time, year, month, root_story_id,
  - depth, text_clean, n_words, story_title (for comments: title of the root story)

Steps:
  1. Read raw parquet, keep time >= 2019-01-01, drop deleted/dead and empty text.
  2. Clean HTML with src.hn_cleaning.clean_hn_html via a pandas_udf (drops quotes '>', code <pre>, URLs).
  3. Compute n_words with src.text_utils.word_count; keep n_words >= config.HN_MIN_WORDS.
  4. Label self-posts: type == 1 with text; title starts with 'Ask HN' / 'Show HN'.
  5. Resolve root_story_id + depth for comments by iterative parent joins (stop when parent is a story).
  6. Join root story title; write partitioned by year, month (overwrite).

Usage:
  spark-submit scripts/hn/03_etl_hn.py --input s3a://<bucket>/hacker-news/raw/data --output s3a://<bucket>/hacker-news/clean
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as C   # noqa: E402,F401


def parse_args():
    p = argparse.ArgumentParser(description="ETL: raw HN -> clean scorable texts.")
    p.add_argument("--input", default=C.S3_HN_RAW + "/data")
    p.add_argument("--output", default=C.S3_HN_CLEAN)
    p.add_argument("--max_depth_iter", type=int, default=30, help="max parent-join iterations")
    return p.parse_args()


def main():
    args = parse_args()
    raise NotImplementedError("03_etl_hn.py: not implemented yet — see the docstring for the planned steps.")


if __name__ == "__main__":
    main()
