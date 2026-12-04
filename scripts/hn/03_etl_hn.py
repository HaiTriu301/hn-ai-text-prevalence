"""
03_etl_hn.py
============
Clean the raw Hacker News dump into one row per scorable text (comment or self-written post).

Owner : TV2
Status: implemented
Runs on: EC2 Spark cluster (infra/docker-compose.yml), data on S3

Input :
  - config.S3_HN_RAW — monthly parquet files data/YYYY/YYYY-MM.parquet (open-index/hacker-news):
    id uint32, deleted uint8 (0/1), type int8 (1 story, 2 comment, 3 poll, 4 pollopt, 5 job),
    by, time timestamp UTC, text (HTML, "" when empty — never null), parent uint32 (0 for stories),
    title ("" for comments), kids, url, score, parts, descendants, words
Output:
  - config.S3_HN_CLEAN — parquet partitioned by year/month with columns:
  - id, kind (comment | ask_hn | show_hn | other_self_post), time, year, month, root_story_id,
  - depth, text_clean, n_words, story_title (for comments: title of the root story),
  - root_kind (ask_hn | show_hn | other: kind of the root story, see config.HN_ROOT_KINDS)
  - outputs/reports/hn_etl_counts.csv — rows per year x kind (written by the driver)

Steps:
  1. Read raw parquet (all years present: older stories are needed as roots), keep time >= --start,
     drop deleted/dead and empty text ("" — the dump has no nulls).
  2. Clean HTML with src.hn_cleaning.clean_hn_html via a pandas_udf (drops quotes '>', code <pre>, URLs).
  3. Compute n_words with src.text_utils.word_count; keep n_words >= config.HN_MIN_WORDS.
  4. Label self-posts: type == 1 with text; title starts with 'Ask HN' / 'Show HN'.
  5. Resolve root_story_id + depth for comments by iterative parent joins (stop when the ancestor is a
     story / poll / job). The parent table is built from the UNFILTERED dump, so a dead or pre-start
     ancestor does not break the chain. Comments whose chain cannot be resolved (ancestor missing from
     the dump, or deeper than --max_depth_iter) are kept with root_story_id = NULL and counted.
  6. Join root story title; write partitioned by year, month (overwrite).

Usage (inside the master container, see infra/README.md):
  # try one month first
  spark-submit --master spark://spark-master:7077 scripts/hn/03_etl_hn.py \
      --input s3a://<bucket>/hacker-news/raw/data --start 2024-01-01 --end 2024-02-01 \
      --output s3a://<bucket>/hacker-news/clean_test
  # full run (defaults: config.S3_HN_RAW/data -> config.S3_HN_CLEAN, from 2019-01-01)
  spark-submit --master spark://spark-master:7077 scripts/hn/03_etl_hn.py
  # local test without S3
  spark-submit scripts/hn/03_etl_hn.py --local --input data/raw/hn/data --output data/interim/hn_clean
"""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
from pyspark import StorageLevel
from pyspark.sql import functions as F
from pyspark.sql.functions import pandas_udf
from pyspark.sql.types import IntegerType, StringType, StructField, StructType

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as C                          # noqa: E402
from src.spark_utils import get_spark       # noqa: E402

COMMENT = 2
ROOT_TYPES = [1, 3, 5]                      # story, poll, job: a comment thread starts at one of these
CLEAN_SCHEMA = StructType([StructField("text_clean", StringType()), StructField("n_words", IntegerType())])


def parse_args():
    p = argparse.ArgumentParser(description="ETL: raw HN -> clean scorable texts.")
    p.add_argument("--input", default=C.S3_HN_RAW + "/data")
    p.add_argument("--output", default=C.S3_HN_CLEAN)
    p.add_argument("--start", default=f"{min(C.HN_YEARS)}-01-01", help="keep texts with time >= start (UTC)")
    p.add_argument("--end", default=None, help="optional: keep texts with time < end (UTC), e.g. for a test month")
    p.add_argument("--min_words", type=int, default=C.HN_MIN_WORDS)
    p.add_argument("--max_depth_iter", type=int, default=30, help="max parent-join iterations")
    p.add_argument("--partitions", type=int, default=200, help="partitions of the parent lookup table")
    p.add_argument("--local", action="store_true", help="local paths, no S3A (testing)")
    p.add_argument("--plain_udf", action="store_true",
                   help="use a plain Python UDF instead of pandas_udf (when Arrow is unavailable)")
    p.add_argument("--counts_csv", default=str(C.REPORTS_DIR / "hn_etl_counts.csv"))
    return p.parse_args()


@pandas_udf(CLEAN_SCHEMA)
def clean_udf(s: pd.Series) -> pd.DataFrame:
    from src.hn_cleaning import clean_hn_html        # imported on the executor
    from src.text_utils import word_count
    t = s.map(clean_hn_html)
    return pd.DataFrame({"text_clean": t, "n_words": t.map(word_count).astype("int32")})


def _clean_one(x):
    from src.hn_cleaning import clean_hn_html
    from src.text_utils import word_count
    t = clean_hn_html(x)
    return t, word_count(t)


clean_plain = F.udf(_clean_one, CLEAN_SCHEMA)


def title_kind(col, other: str):
    """'Ask HN: ...' -> ask_hn, 'Show HN: ...' -> show_hn, anything else -> `other`."""
    t = F.lower(F.ltrim(F.coalesce(col, F.lit(""))))
    return F.when(t.startswith("ask hn"), "ask_hn").when(t.startswith("show hn"), "show_hn").otherwise(other)


def read_raw(spark, path):
    """All monthly files under `path`; only the needed columns, unsigned ints cast to plain types.
    Some months store `time` as ms, newer ones as us — both are read as Spark timestamps."""
    raw = (spark.read.option("recursiveFileLookup", "true")
           .option("pathGlobFilter", "*.parquet")              # skip desktop.ini, stats.csv, ...
           .parquet(path))
    missing = {"id", "type", "time", "text", "parent", "deleted", "dead", "title"} - set(raw.columns)
    if missing:
        sys.exit(f"ERROR: raw HN data lacks columns {sorted(missing)}. Columns: {raw.columns}")
    return raw.select(F.col("id").cast("long").alias("id"),
                      F.col("type").cast("int").alias("type"),
                      F.col("time").cast("timestamp").alias("time"),
                      F.coalesce(F.col("deleted").cast("int"), F.lit(0)).alias("deleted"),
                      F.coalesce(F.col("dead").cast("int"), F.lit(0)).alias("dead"),
                      F.coalesce(F.col("parent").cast("long"), F.lit(0)).alias("parent"),
                      F.coalesce(F.col("title"), F.lit("")).alias("title"),
                      F.coalesce(F.col("text"), F.lit("")).alias("text"))


def resolve_roots(comments, nodes, max_iter: int):
    """comments: (id, parent). nodes: (nid, nparent, ntype) of the WHOLE dump, partitioned by nid.
    Walk up one level per iteration; only rows still pointing at a comment stay in `pending`.
    Returns (id, root_story_id, depth); root_story_id is NULL when the chain cannot be resolved."""
    pending = comments.select("id", F.col("parent").alias("anc"), F.lit(1).alias("depth"))
    done = []
    n_left = 0
    for i in range(1, max_iter + 1):
        # one level up; checkpoint = computed once and lineage cut (no plan growth over 30 rounds)
        j = (pending.join(nodes, pending["anc"] == nodes["nid"], "left")
             .select("id", "anc", "depth", "nparent", "ntype").localCheckpoint())
        is_root = F.col("ntype").isin(ROOT_TYPES)
        go_up = (F.col("ntype") == COMMENT) & (F.col("nparent") > 0)
        done.append(j.filter(is_root).select("id", F.col("anc").alias("root_story_id"), "depth"))
        # ancestor missing from the dump, a pollopt, or a comment without parent -> unresolved
        done.append(j.filter(F.col("ntype").isNull() | ~(is_root | go_up)).select(
            "id", F.lit(None).cast("long").alias("root_story_id"), F.lit(None).cast("int").alias("depth")))
        pending = j.filter(go_up).select("id", F.col("nparent").alias("anc"), (F.col("depth") + 1).alias("depth"))
        n_left = pending.count()
        print(f"  root resolution round {i:>2}: {n_left:,} comments still below another comment", flush=True)
        if n_left == 0:
            break
    if n_left > 0:
        print(f"  WARNING: {n_left:,} comments deeper than --max_depth_iter={max_iter}: root left NULL")
        done.append(pending.select("id", F.lit(None).cast("long").alias("root_story_id"),
                                   F.lit(None).cast("int").alias("depth")))
    out = done[0]
    for d in done[1:]:
        out = out.unionByName(d)
    return out


def main():
    args = parse_args()
    t0 = time.time()
    spark = get_spark("hn-etl", use_s3=not args.local,
                      extra_conf={"spark.sql.session.timeZone": "UTC",    # year/month in UTC
                                  "spark.sql.parquet.outputTimestampType": "TIMESTAMP_MICROS"})  # not legacy INT96
    raw = read_raw(spark, args.input)

    # parent lookup over the UNFILTERED dump (dead / older ancestors still link the thread)
    nodes = (raw.select(F.col("id").alias("nid"), F.col("parent").alias("nparent"), F.col("type").alias("ntype"))
             .repartition(args.partitions, "nid").persist(StorageLevel.MEMORY_AND_DISK))
    print(f"items in the dump: {nodes.count():,}")
    roots = (raw.filter(F.col("type").isin(ROOT_TYPES))
             .select(F.col("id").alias("root_story_id"), F.col("title").alias("story_title")))

    # 1) time window, not deleted / dead, non-empty text, comments and stories only
    keep = ((F.col("time") >= F.to_timestamp(F.lit(args.start))) & (F.col("deleted") == 0) & (F.col("dead") == 0)
            & (F.length(F.trim("text")) > 0) & F.col("type").isin(1, COMMENT))
    if args.end:
        keep &= F.col("time") < F.to_timestamp(F.lit(args.end))
    items = raw.filter(keep)

    # 2) + 3) clean HTML, count words, keep >= min_words  (materialised once: the UDF is the costly part)
    udf = clean_plain if args.plain_udf else clean_udf
    texts = (items.withColumn("c", udf(F.col("text")))
             .select("id", "type", "time", "parent", "title",
                     F.col("c.text_clean").alias("text_clean"), F.col("c.n_words").alias("n_words"))
             .filter(F.col("n_words") >= args.min_words)
             .persist(StorageLevel.MEMORY_AND_DISK))
    n_texts = texts.count()
    print(f"texts with >= {args.min_words} words since {args.start}: {n_texts:,}")
    if n_texts == 0:
        sys.exit("ERROR: nothing left after filtering — check --input / --start / --end.")

    # 4) kind
    texts = texts.withColumn("kind", F.when(F.col("type") == COMMENT, "comment")
                             .otherwise(title_kind(F.col("title"), "other_self_post")))

    # 5) root story + depth: self-posts are their own root (depth 0), comments walk up the tree
    posts = texts.filter(F.col("kind") != "comment").select(
        "id", F.col("id").alias("root_story_id"), F.lit(0).alias("depth"))
    comment_roots = resolve_roots(texts.filter(F.col("kind") == "comment").select("id", "parent"),
                                  nodes, args.max_depth_iter)
    links = posts.unionByName(comment_roots)

    # 6) root title, root kind, partition columns; one write
    out = (texts.join(links, "id", "left")
           .join(roots, "root_story_id", "left")
           .withColumn("root_kind", F.when(F.col("root_story_id").isNotNull(),
                                           title_kind(F.col("story_title"), "other")))
           .withColumn("year", F.year("time"))
           .withColumn("month", F.month("time"))
           .select("id", "kind", "time", "year", "month", "root_story_id", "depth",
                   "text_clean", "n_words", "story_title", "root_kind"))
    (out.repartition("year", "month")                      # ~1 file per month instead of 1 per task
        .write.mode("overwrite").partitionBy("year", "month").parquet(args.output))
    print(f"Written: {args.output}  ({(time.time() - t0) / 60:.1f} min)")

    # summary, read back from the written data (cheap)
    res = spark.read.parquet(args.output)
    counts = res.groupBy("year", "kind").count().orderBy("year", "kind").toPandas()
    print(counts.pivot(index="year", columns="kind", values="count").fillna(0).astype(int).to_string())
    unresolved = res.filter((F.col("kind") == "comment") & F.col("root_story_id").isNull()).count()
    n_out = res.count()
    print(f"rows: {n_out:,} | comments without a root story: {unresolved:,}")
    if n_out != n_texts:
        print(f"WARNING: {n_texts:,} texts in, {n_out:,} rows out — duplicated ids in the dump?")
    Path(args.counts_csv).parent.mkdir(parents=True, exist_ok=True)
    counts.to_csv(args.counts_csv, index=False)
    print(f"Counts: {args.counts_csv}")
    spark.stop()


if __name__ == "__main__":
    main()
