"""
02_eda_hn.py
============
Exploratory statistics of Hacker News per month (Spark). Does not modify data.

Owner : TV2
Input : raw HN parquet (local folder or S3), e.g. data/raw/hn/data  or  s3a://<bucket>/hacker-news/raw/data
Output: outputs/reports/hn_eda/by_month.csv  — per month:
        comments, comments with >= HN_MIN_WORDS words, average words per comment,
        self-written posts (stories with text), deleted/dead items

Usage:
  spark-submit scripts/hn/02_eda_hn.py --input data/raw/hn/data
  spark-submit scripts/hn/02_eda_hn.py --input s3a://<bucket>/hacker-news/raw/data --s3
"""

import argparse
import sys
from pathlib import Path

from pyspark.sql import functions as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as C                       # noqa: E402
from src.spark_utils import get_spark    # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="Monthly EDA of Hacker News.")
    p.add_argument("--input", default=str(C.HN_RAW_DIR / "data"))
    p.add_argument("--start", default=f"{min(C.HN_YEARS)}-01-01")
    p.add_argument("--s3", action="store_true", help="enable S3A (input/output on S3)")
    p.add_argument("--out", default=str(C.REPORTS_DIR / "hn_eda"))
    return p.parse_args()


def main():
    args = parse_args()
    spark = get_spark("hn-eda", use_s3=args.s3)

    hn = (spark.read.option("recursiveFileLookup", "true").parquet(args.input)
          .filter(F.col("time") >= args.start))

    # rough word count from HTML text (tags removed); exact cleaning happens in 03_etl_hn.py
    plain = F.trim(F.regexp_replace(F.coalesce(F.col("text"), F.lit("")), "<[^>]+>", " "))
    df = (hn.withColumn("month", F.date_format("time", "yyyy-MM"))
            .withColumn("n_words", F.when(plain == "", 0).otherwise(F.size(F.split(plain, r"\s+"))))
            .withColumn("removed", (F.coalesce(F.col("deleted"), F.lit(0)) == 1) |
                                   (F.coalesce(F.col("dead"), F.lit(0)) == 1)))

    is_comment = (F.col("type") == 2) & ~F.col("removed")
    is_self_post = (F.col("type") == 1) & ~F.col("removed") & (F.col("n_words") > 0)

    summary = (df.groupBy("month").agg(
            F.sum(is_comment.cast("int")).alias("comments"),
            F.sum((is_comment & (F.col("n_words") >= C.HN_MIN_WORDS)).cast("int")).alias(f"comments_{C.HN_MIN_WORDS}plus"),
            F.round(F.avg(F.when(is_comment, F.col("n_words"))), 1).alias("avg_comment_words"),
            F.sum(is_self_post.cast("int")).alias("self_posts"),
            F.sum(F.col("removed").cast("int")).alias("deleted_or_dead"))
        .orderBy("month"))

    summary.show(200, truncate=False)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary.toPandas().to_csv(out / "by_month.csv", index=False)
    print(f"Written: {out / 'by_month.csv'}")
    spark.stop()


if __name__ == "__main__":
    main()
