"""
04_export_selfposts.py   (step 5.4, optional)
======================
Export EVERY human self-post (Ask HN, Show HN, other text posts) of the control years 2019-2021 from the
clean table, so that the false positive rate of the detector can be measured per kind of post
(scripts/analysis/selfpost_calibration.py). The HN test set holds only 35 human self-posts, too few to
calibrate self-posts on their own; 2019-2021 has about 31,000 of them (>= 50 words), all written before
ChatGPT. Output is ONE small parquet file to copy to Google Drive.

Owner : TV4 (Spark)
Runs on: EC2 Spark cluster (reads S3)
Input : config.S3_HN_CLEAN   (id, kind, text_clean, n_words, year, month)
Output: s3://<bucket>/hacker-news/testset/hn_selfposts_control/part-*.parquet   (single file)
        columns: id, kind, year, month, n_words, text_clean
Usage (inside the master container):
  spark-submit --master spark://spark-master:7077 scripts/testset/04_export_selfposts.py
  # then, from a machine with the AWS CLI:
  aws s3 cp s3://<bucket>/hacker-news/testset/hn_selfposts_control/ <STORAGE_ROOT>/data/interim/hn_selfposts_control/ --recursive
"""

import argparse
import sys
from pathlib import Path

from pyspark.sql import functions as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as C                          # noqa: E402
from src.spark_utils import get_spark       # noqa: E402

TEXT_CANDIDATES = ["text_clean", "clean_text", "text"]


def parse_args():
    p = argparse.ArgumentParser(description="Export all human self-posts of the control years.")
    p.add_argument("--clean", default=C.S3_HN_CLEAN)
    p.add_argument("--output", default=f"{C.S3_BUCKET}/hacker-news/testset/hn_selfposts_control")
    p.add_argument("--years", nargs="*", type=int, default=C.HN_CONTROL_YEARS)
    p.add_argument("--min_words", type=int, default=C.HN_MIN_WORDS)
    p.add_argument("--local", action="store_true", help="local paths, no S3A (testing)")
    return p.parse_args()


def main():
    args = parse_args()
    spark = get_spark("hn-export-selfposts", use_s3=not args.local)
    df = spark.read.parquet(args.clean)
    text_col = next((c for c in TEXT_CANDIDATES if c in df.columns), None)
    if text_col is None or "kind" not in df.columns:
        sys.exit(f"ERROR: need `kind` and one of {TEXT_CANDIDATES}; columns: {df.columns}")

    posts = (df.filter(F.col("year").cast("int").isin(args.years)
                       & (F.col("kind") != "comment")
                       & (F.col("n_words") >= args.min_words))
               .select("id", "kind", F.col("year").cast("int").alias("year"),
                       F.col("month").cast("int").alias("month"), "n_words",
                       F.col(text_col).alias("text_clean")))
    posts = posts.cache()
    counts = posts.groupBy("kind", "year").count().orderBy("kind", "year").toPandas()
    print(counts.to_string(index=False))
    print(f"total self-posts: {int(counts['count'].sum()):,}")
    posts.coalesce(1).write.mode("overwrite").parquet(args.output)
    print(f"Written: {args.output}")
    spark.stop()


if __name__ == "__main__":
    main()
