"""
00_export_control.py   (step 5.1)
====================
Export a random sample of human-written HN texts from the pre-ChatGPT control years (2019–2021),
with the context needed to generate AI versions: the parent text (what a comment replies to)
and the story title. Output is ONE small parquet file to copy to Google Drive.

Owner : TV2 / AWS person
Runs on: EC2 Spark cluster (reads S3)

Input : config.S3_HN_CLEAN   (output of phase 4; any layout with an id, a text column and n_words/year)
        config.S3_HN_RAW     (raw dump: used for parent ids, parent texts and titles)
Output: s3://<bucket>/hacker-news/testset/hn_clean_control/part-*.parquet  (single file)
        columns: id, kind, year, text_clean, n_words, story_title, parent_id, parent_text

The script adapts to the clean table's column names: text column = text_clean | clean_text | text,
year = year | from time, kind = kind | from the raw `type`. Parent and titles always come from raw.

Usage (inside the master container):
  spark-submit --master spark://spark-master:7077 scripts/testset/00_export_control.py
  # then, from a machine with AWS CLI, copy to Drive:
  aws s3 cp s3://<bucket>/hacker-news/testset/hn_clean_control/ <STORAGE_ROOT>/data/interim/hn_clean_control/ --recursive
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
from pyspark.sql import functions as F
from pyspark.sql.functions import pandas_udf
from pyspark.sql.types import StringType

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as C                          # noqa: E402
from src.spark_utils import get_spark       # noqa: E402

TEXT_CANDIDATES = ["text_clean", "clean_text", "text"]


def parse_args():
    p = argparse.ArgumentParser(description="Step 5.1: export control-year HN texts with parent context.")
    p.add_argument("--clean", default=C.S3_HN_CLEAN)
    p.add_argument("--raw", default=C.S3_HN_RAW + "/data")
    p.add_argument("--output", default=f"{C.S3_BUCKET}/hacker-news/testset/hn_clean_control")
    p.add_argument("--years", nargs="*", type=int, default=C.HN_CONTROL_YEARS)
    p.add_argument("--n_rows", type=int, default=150_000, help="rows to export (5.2 picks 10,000 of them)")
    p.add_argument("--min_words", type=int, default=C.HN_MIN_WORDS)
    p.add_argument("--max_words", type=int, default=C.MAX_WORDS)
    p.add_argument("--local", action="store_true", help="local paths, no S3A (testing)")
    p.add_argument("--plain_udf", action="store_true",
                   help="use a plain Python UDF instead of pandas_udf (when Arrow is unavailable, e.g. Java 21)")
    return p.parse_args()


@pandas_udf(StringType())
def clean_html_udf(s: pd.Series) -> pd.Series:
    from src.hn_cleaning import clean_hn_html        # imported on the executor
    return s.map(clean_hn_html)


def _clean_one(x):
    from src.hn_cleaning import clean_hn_html
    return clean_hn_html(x)


clean_html_plain = F.udf(_clean_one, StringType())


def main():
    args = parse_args()
    spark = get_spark("hn-export-control", use_s3=not args.local)

    clean = spark.read.option("recursiveFileLookup", "true").parquet(args.clean)
    cols = set(clean.columns)
    text_col = next((c for c in TEXT_CANDIDATES if c in cols), None)
    if "id" not in cols or text_col is None:
        sys.exit(f"ERROR: clean table needs `id` and one of {TEXT_CANDIDATES}. Columns: {sorted(cols)}")
    print(f"clean table columns: {sorted(cols)}  -> text column = {text_col}")

    df = clean.select(*[c for c in ["id", text_col, "n_words", "year", "time", "kind", "story_title",
                                    "root_story_id"] if c in cols])
    df = df.withColumnRenamed(text_col, "text_clean")
    if "year" not in cols:
        if "time" not in cols:
            sys.exit("ERROR: clean table needs `year` or `time`.")
        df = df.withColumn("year", F.year("time"))
    if "n_words" not in cols:
        df = df.withColumn("n_words", F.size(F.split(F.trim("text_clean"), r"\s+")))
    df = df.filter(F.col("year").isin(args.years)
                   & F.col("n_words").between(args.min_words, args.max_words)
                   & (F.length("text_clean") > 0))

    total = df.count()
    if total == 0:
        sys.exit(f"ERROR: no rows for years {args.years} in {args.clean}")
    frac = min(1.0, 1.3 * args.n_rows / total)
    sample = df.sample(withReplacement=False, fraction=frac, seed=C.SEED).limit(args.n_rows).cache()
    print(f"control-year rows: {total:,}  -> sampled {sample.count():,}")

    raw = (spark.read.option("recursiveFileLookup", "true").parquet(args.raw)
           .select("id", "parent", "type", "title", "text"))
    me = raw.select("id", F.col("parent").alias("parent_id"), F.col("type").alias("own_type"))
    par = raw.select(F.col("id").alias("parent_id"), F.col("type").alias("parent_type"),
                     F.col("title").alias("parent_title"), F.col("text").alias("parent_html"))

    out = (sample.join(me, "id", "left")
                 .join(par, "parent_id", "left")
                 .withColumn("parent_text", (clean_html_plain if args.plain_udf else clean_html_udf)(F.col("parent_html"))))
    # a story parent with no body -> use its title as the context
    out = out.withColumn("parent_text", F.when((F.coalesce(F.length("parent_text"), F.lit(0)) == 0)
                                               & (F.col("parent_type") == 1), F.col("parent_title"))
                                         .otherwise(F.col("parent_text")))
    if "kind" not in cols:
        out = out.withColumn("kind", F.when(F.col("own_type") == 2, "comment").otherwise("self_post"))
    if "story_title" not in cols and "root_story_id" in cols:      # title of the root story
        roots = raw.select(F.col("id").alias("root_story_id"), F.col("title").alias("story_title"))
        out = out.join(roots, "root_story_id", "left")
    elif "story_title" not in cols:   # best effort: the parent's title when the parent is the story
        out = out.withColumn("story_title", F.when(F.col("parent_type") == 1, F.col("parent_title")))

    final = out.select("id", "kind", "year", "text_clean", "n_words", "story_title",
                       "parent_id", F.coalesce("parent_text", F.lit("")).alias("parent_text"))
    final.coalesce(1).write.mode("overwrite").parquet(args.output)

    stats = final.groupBy("year", "kind").count().orderBy("year", "kind").toPandas()
    print(stats.to_string(index=False))
    empty = final.filter((F.col("kind") == "comment") & (F.length("parent_text") == 0)).count()
    print(f"comments without parent text: {empty:,}")
    print(f"Written: {args.output}")
    spark.stop()


if __name__ == "__main__":
    main()
