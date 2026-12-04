"""
04_sample_hn.py
===============
Draw a stratified monthly sample from the cleaned HN texts (used for scoring when full scoring is too slow).

Owner : TV2
Status: implemented
Runs on: EC2 Spark cluster

Input :
  - config.S3_HN_CLEAN (output of 03_etl_hn.py: id, kind, time, root_story_id, depth, text_clean, n_words,
    story_title, root_kind; partitioned by year=/month=)
Output:
  - config.S3_HN_SAMPLE — same schema + columns `stratum` and `weight`, partitioned by year/month
      stratum : length stratum from config.HN_LENGTH_STRATA, labels "50-100", "100-200", "200-10000"
                (texts longer than the last edge go to the last stratum)
      weight  : population rows / sampled rows of the same month x kind x stratum (1.0 for self-posts);
                estimate_prevalence.py uses it for weighted monthly shares
  - outputs/reports/hn_sample_sizes.csv — rows per month x kind x stratum (population, sample, weight)

Steps:
  1. Assign length stratum from config.HN_LENGTH_STRATA.
  2. Comments: sample config.HN_SAMPLE_PER_MONTH per month, allocated to the strata in proportion to their
     size (largest-remainder rounding, so a month gets exactly that many rows; a month with fewer comments
     keeps them all). Rows are picked in a random order fixed by a hash of (id, seed): the same input always
     gives the same sample, on any cluster or partitioning (sampleBy would give only approximate sizes).
  3. Self-written posts (ask_hn, show_hn, other_self_post): keep all (~1-1.5k a month), weight 1.
  4. Write sample + a CSV of realised sample sizes (needed to weight estimates back to the population).

Usage (inside the master container):
  spark-submit --master spark://spark-master:7077 scripts/hn/04_sample_hn.py
  spark-submit --master spark://spark-master:7077 scripts/hn/04_sample_hn.py \
      --input s3a://<bucket>/hacker-news/clean_test --output s3a://<bucket>/hacker-news/sample_test
  # local test without S3
  spark-submit scripts/hn/04_sample_hn.py --local --input data/interim/hn_clean --output data/interim/hn_sample
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
from pyspark.sql import Window
from pyspark.sql import functions as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as C                          # noqa: E402
from src.spark_utils import get_spark       # noqa: E402

KEYS = ["year", "month", "stratum"]


def parse_args():
    p = argparse.ArgumentParser(description="Stratified monthly sample of clean HN texts.")
    p.add_argument("--input", default=C.S3_HN_CLEAN)
    p.add_argument("--output", default=C.S3_HN_SAMPLE)
    p.add_argument("--per_month", type=int, default=C.HN_SAMPLE_PER_MONTH, help="comments per month")
    p.add_argument("--seed", type=int, default=C.SEED)
    p.add_argument("--local", action="store_true", help="local paths, no S3A (testing)")
    p.add_argument("--sizes_csv", default=str(C.REPORTS_DIR / "hn_sample_sizes.csv"))
    return p.parse_args()


def stratum_col(n_words):
    """n_words -> 'a-b' label of config.HN_LENGTH_STRATA (same labels as estimate_prevalence.py)."""
    edges = C.HN_LENGTH_STRATA
    labels = [f"{a}-{b}" for a, b in zip(edges[:-1], edges[1:])]
    expr = F.lit(labels[-1])                               # >= last-but-one edge (also above the last edge)
    for upper, label in reversed(list(zip(edges[1:-1], labels[:-1]))):
        expr = F.when(n_words < upper, label).otherwise(expr)
    return F.when(n_words < edges[0], F.lit(None).cast("string")).otherwise(expr)


def allocate(counts: pd.DataFrame, per_month: int) -> pd.DataFrame:
    """Proportional allocation of `per_month` rows over the strata of each month, summing exactly
    (largest remainder). counts: year, month, stratum, n_pop -> adds n_sample."""
    out = []
    for _, g in counts.groupby(["year", "month"], sort=True):
        g = g.copy()
        total = int(g["n_pop"].sum())
        if total <= per_month:
            g["n_sample"] = g["n_pop"]
        else:
            exact = g["n_pop"] * per_month / total
            base = exact.astype(int)
            extra = per_month - int(base.sum())
            order = (exact - base).sort_values(ascending=False, kind="stable").index[:extra]
            base.loc[order] += 1
            g["n_sample"] = base.clip(upper=g["n_pop"])
        out.append(g)
    return pd.concat(out, ignore_index=True)


def main():
    args = parse_args()
    spark = get_spark("hn-sample", use_s3=not args.local,
                      extra_conf={"spark.sql.session.timeZone": "UTC",
                                  "spark.sql.parquet.outputTimestampType": "TIMESTAMP_MICROS"})

    # year / month come back as columns from the year=/month= folders written by 03_etl_hn.py
    df = spark.read.option("pathGlobFilter", "*.parquet").parquet(args.input)
    missing = {"id", "kind", "n_words", "year", "month"} - set(df.columns)
    if missing:
        sys.exit(f"ERROR: {args.input} lacks columns {sorted(missing)} — is it the output of 03_etl_hn.py? "
                 f"Columns: {df.columns}")
    df = (df.withColumn("year", F.col("year").cast("int")).withColumn("month", F.col("month").cast("int"))
            .withColumn("stratum", stratum_col(F.col("n_words"))))
    n_short = df.filter(F.col("stratum").isNull()).count()
    if n_short:
        print(f"note: {n_short:,} rows below {C.HN_LENGTH_STRATA[0]} words left out")
        df = df.filter(F.col("stratum").isNotNull())

    # 1) + 2) comments: population per month x stratum -> exact quotas (small table, done on the driver)
    comments = df.filter(F.col("kind") == "comment")
    counts = comments.groupBy(*KEYS).agg(F.count("*").alias("n_pop")).toPandas()
    if counts.empty:
        sys.exit(f"ERROR: no comments in {args.input}")
    quotas = allocate(counts, args.per_month)
    quotas["weight"] = quotas["n_pop"] / quotas["n_sample"]
    q = spark.createDataFrame(quotas[KEYS + ["n_sample", "weight"]].astype(
        {"year": "int32", "month": "int32", "n_sample": "int64", "weight": "float64"}))

    order = F.xxhash64(F.col("id").cast("long"), F.lit(args.seed))
    w = Window.partitionBy(*KEYS).orderBy(order, F.col("id"))
    picked = (comments.join(F.broadcast(q), KEYS)
              .withColumn("_r", F.row_number().over(w))
              .filter(F.col("_r") <= F.col("n_sample"))
              .drop("_r", "n_sample"))

    # 3) self-written posts: all of them, weight 1
    posts = df.filter(F.col("kind") != "comment").withColumn("weight", F.lit(1.0))
    sample = picked.unionByName(posts)

    # 4) write, ~1 file per month
    (sample.repartition("year", "month")
           .write.mode("overwrite").partitionBy("year", "month").parquet(args.output))
    print(f"Written: {args.output}")

    # realised sizes, read back from the written sample
    res = spark.read.parquet(args.output)
    real = (res.groupBy("year", "month", "kind", "stratum")
               .agg(F.count("*").alias("n_sample"), F.sum("weight").alias("n_pop_weighted")).toPandas())
    pop = (df.groupBy("year", "month", "kind", "stratum").agg(F.count("*").alias("n_pop")).toPandas())
    sizes = (pop.merge(real, on=["year", "month", "kind", "stratum"], how="left")
                .fillna({"n_sample": 0, "n_pop_weighted": 0.0}))
    sizes["n_sample"] = sizes["n_sample"].astype(int)
    sizes["weight"] = (sizes["n_pop"] / sizes["n_sample"].where(sizes["n_sample"] > 0)).round(6)
    sizes = sizes.sort_values(["year", "month", "kind", "stratum"]).reset_index(drop=True)

    is_c = sizes["kind"] == "comment"
    per_month = (sizes.assign(comments=sizes["n_sample"].where(is_c, 0),
                              self_posts=sizes["n_sample"].where(~is_c, 0))
                 .groupby(["year", "month"])[["comments", "self_posts", "n_pop"]].sum()
                 .rename(columns={"n_pop": "population"}))
    print(per_month.to_string())
    bad = sizes[(sizes["n_pop_weighted"] - sizes["n_pop"]).abs() > 1e-6 * sizes["n_pop"].clip(lower=1)]
    print(f"months: {len(per_month)} | sampled rows: {int(sizes['n_sample'].sum()):,} of {int(sizes['n_pop'].sum()):,}"
          f" | weights re-add to the population: {'yes' if bad.empty else f'NO ({len(bad)} cells)'}")

    Path(args.sizes_csv).parent.mkdir(parents=True, exist_ok=True)
    sizes.drop(columns="n_pop_weighted").to_csv(args.sizes_csv, index=False)
    print(f"Sizes: {args.sizes_csv}")
    spark.stop()


if __name__ == "__main__":
    main()
