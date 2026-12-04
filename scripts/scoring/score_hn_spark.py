"""
score_hn_spark.py   (phase 6)
=================
Score the HN monthly sample (phase 4.3) with a detector, distributed over the Spark workers on CPU:
RoBERTa (main detector, run B_ratio3_weighted) and perplexity (GPT-2, baseline).
By default only config.HN_SCORE_PER_MONTH (1,000) random rows of EVERY month 2019-2026 are scored:
the trend, the 2022-12 break and the 2019-2021 check need every month, not 10,000 rows per month.
The same seed picks the same rows for both detectors. `--per_month 0` scores the whole sample.

Owner : TV4 / AWS person
Runs on: EC2 Spark cluster (inside the master container)

Input : config.S3_HN_SAMPLE  (any layout: needs `id` and a text column text_clean | clean_text | text;
                              every other column — kind, year, month, stratum, weight, ... — is kept)
        model folder visible to every container under /workspace (the repo is mounted there):
          roberta    : models/<run>/          (aws s3 sync from s3://<bucket>/models/<run>/)
          perplexity : models/gpt2/           (downloaded once on the EC2 host, see docs/RUNBOOK.md step 6.0)
Output: s3://<bucket>/hacker-news/scored/<name>/          partitioned by year (all sample columns
                                                         except the text, + score [+ prob for roberta])
        s3://<bucket>/hacker-news/scored/<name>_export/   the same table as ONE parquet file (for Drive)
        outputs/benchmarks/e4_scoring_spark.csv          rows, seconds, rows/s, cores  (E4)

Usage (inside the master container):
  spark-submit --master spark://spark-master:7077 scripts/scoring/score_hn_spark.py --detector roberta --run B_ratio3_weighted --limit 2000
  spark-submit --master spark://spark-master:7077 scripts/scoring/score_hn_spark.py --detector roberta --run B_ratio3_weighted
  spark-submit --master spark://spark-master:7077 scripts/scoring/score_hn_spark.py --detector perplexity
  ... --per_month 2000                       # more rows per month (default 1,000; 0 = all)
"""

import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
from pyspark.sql import Window
from pyspark.sql import functions as F
from pyspark.sql import types as T
from pyspark.sql.functions import pandas_udf

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as C                          # noqa: E402
from src.spark_utils import get_spark       # noqa: E402

TEXT_CANDIDATES = ["text_clean", "clean_text", "text"]
DROP_ALWAYS = ["text", "text_clean", "clean_text", "html", "parent_text", "parent_html", "title"]


def parse_args():
    p = argparse.ArgumentParser(description="Phase 6: score the HN sample with a detector in Spark (CPU).")
    p.add_argument("--detector", choices=["roberta", "perplexity"], required=True)
    p.add_argument("--run", default="B_ratio3_weighted", help="RoBERTa run folder under models/ (detector=roberta)")
    p.add_argument("--model_dir", default=None,
                   help="default: models/<run> (roberta) or models/gpt2 (perplexity), relative to the repo")
    p.add_argument("--input", default=C.S3_HN_SAMPLE)
    p.add_argument("--output", default=C.S3_HN_SCORED)
    p.add_argument("--name", default=None, help="output sub-folder; default: <run> (roberta) or perplexity")
    p.add_argument("--years", nargs="*", type=int, default=None, help="only these years (default: all in the sample)")
    p.add_argument("--months", nargs="*", default=None,
                   help="only these months, 'YYYY-MM' (e.g. 2026-01 2026-02); default: all")
    p.add_argument("--per_month", type=int, default=C.HN_SCORE_PER_MONTH,
                   help=f"score at most N random rows per month (default {C.HN_SCORE_PER_MONTH:,}; 0 = all rows)")
    p.add_argument("--limit", type=int, default=None, help="score only N random rows (smoke test / speed test)")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--max_length", type=int, default=None,
                   help="tokens per text; default config.MAX_LENGTH (roberta) / ZERO_SHOT_MAX_LENGTH (perplexity)")
    p.add_argument("--threads", type=int, default=1, help="torch threads per Spark task (1 = one task per core)")
    p.add_argument("--partitions", type=int, default=None, help="default: 8 x total executor cores")
    p.add_argument("--local", action="store_true", help="local paths, no S3A (testing)")
    return p.parse_args()


def add_year_month(df):
    """Make sure `year` and `month` exist (month as 'YYYY-MM'), deriving them from `time` if needed."""
    cols = dict(df.dtypes)
    if "year" in cols and "month" in cols:
        return df
    if "time" not in cols:
        sys.exit(f"ERROR: the sample needs `year` + `month` or a `time` column. Columns: {sorted(cols)}")
    ts = F.col("time") if cols["time"].startswith("timestamp") else F.to_timestamp(F.from_unixtime(F.col("time")))
    if "year" not in cols:
        df = df.withColumn("year", F.year(ts))
    if "month" not in cols:
        df = df.withColumn("month", F.date_format(ts, "yyyy-MM"))
    return df


def log_benchmark(row: dict):
    path = C.OUTPUTS_DIR / "benchmarks" / "e4_scoring_spark.csv"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        new = not path.exists()
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        print(f"Benchmark row appended to {path}")
    except OSError as e:          # e.g. the container user cannot write to the mounted repo
        print(f"(could not write {path}: {e}) — copy the BENCHMARK line above into the E4 table by hand")


def main():
    args = parse_args()
    root = Path(__file__).resolve().parents[2]
    if args.detector == "roberta":
        model_dir = Path(args.model_dir) if args.model_dir else root / "models" / args.run
        name = args.name or args.run
        max_length = args.max_length or C.MAX_LENGTH
        need = model_dir / "config.json"
        hint = (f"aws s3 sync {C.S3_MODELS.replace('s3a://', 's3://')}/{args.run}/ models/{args.run}/ "
                f"--exclude 'checkpoints/*'   (run on the EC2 host, in the repo folder)")
    else:
        model_dir = Path(args.model_dir) if args.model_dir else root / "models" / "gpt2"
        name = args.name or "perplexity"
        max_length = args.max_length or C.ZERO_SHOT_MAX_LENGTH
        need = model_dir / "config.json"
        hint = ("python -c \"from huggingface_hub import snapshot_download; "
                "snapshot_download('openai-community/gpt2', local_dir='models/gpt2', "
                "allow_patterns=['*.json','*.safetensors','*.txt'])\"   (on the EC2 host, in the repo folder)")
    if not need.exists():
        sys.exit(f"ERROR: model not found: {need}\nGet it with:\n  {hint}")
    model_path = str(model_dir)

    spark = get_spark(f"hn-score-{name}", use_s3=not args.local,
                      extra_conf={"spark.sql.execution.arrow.maxRecordsPerBatch": "256"})
    sc = spark.sparkContext
    cores = sc.defaultParallelism

    df = spark.read.option("recursiveFileLookup", "true").parquet(args.input)
    cols = set(df.columns)
    text_col = next((c for c in TEXT_CANDIDATES if c in cols), None)
    if "id" not in cols or text_col is None:
        sys.exit(f"ERROR: the sample needs `id` and one of {TEXT_CANDIDATES}. Columns: {sorted(cols)}")
    print(f"sample columns: {sorted(cols)}  -> text column = {text_col}")
    df = add_year_month(df)
    if args.years:
        df = df.filter(F.col("year").isin(args.years))
    if args.months:
        df = df.filter(F.col("month").cast("string").isin(args.months))
    if args.per_month:
        # N rows per month in a random order fixed by a hash of the id (not F.rand): every run and every
        # detector picks exactly the same rows, whatever the cluster or partitioning. Within a month the pick
        # is random, so the sample's `weight` column stays valid for weighted monthly shares.
        order = F.xxhash64(F.col("id").cast("string"), F.lit(C.SEED))
        w = Window.partitionBy("year", "month").orderBy(order, F.col("id").cast("string"))   # year too: month may be 1-12
        df = df.withColumn("_r", F.row_number().over(w)).filter(F.col("_r") <= args.per_month).drop("_r")
    if args.limit:
        df = df.orderBy(F.rand(C.SEED)).limit(args.limit)

    detector, threads, batch_size = args.detector, args.threads, args.batch_size

    @pandas_udf(T.FloatType())
    def score_udf(texts: pd.Series) -> pd.Series:
        from src.spark_scoring import score_series      # imported on the executor; model cached per worker
        return pd.Series(score_series(texts.tolist(), detector, model_path, max_length, threads, batch_size))

    n_part = args.partitions or cores * 8
    scored = (df.repartition(n_part)
                .withColumn("score", score_udf(F.col(text_col)))
                .withColumn("detector", F.lit(name)))
    if detector == "roberta":       # probability for display / the 0.5 threshold; thresholds use `score`
        scored = scored.withColumn("prob", (1.0 / (1.0 + F.exp(-F.col("score").cast("double")))).cast("float"))
    keep = [c for c in scored.columns if c not in DROP_ALWAYS]
    scored = scored.select(*keep)

    out = f"{args.output}/{name}"
    print(f"Scoring with {detector} ({model_path}, max_length {max_length}) on {cores} cores, "
          f"{n_part} partitions -> {out}")
    t0 = time.perf_counter()
    scored.write.mode("overwrite").partitionBy("year").parquet(out)
    seconds = time.perf_counter() - t0

    result = spark.read.parquet(out)
    n = result.count()
    rate = n / seconds if seconds > 0 else float("nan")
    print(f"BENCHMARK detector={name} rows={n:,} seconds={seconds:,.0f} rows_per_s={rate:.1f} cores={cores}")
    log_benchmark({"date": datetime.now().strftime("%Y-%m-%d %H:%M"), "detector": name, "rows": n,
                   "seconds": round(seconds, 1), "rows_per_s": round(rate, 2), "cores": cores,
                   "partitions": n_part, "batch_size": batch_size, "max_length": max_length,
                   "threads_per_task": threads, "limit": args.limit or "", "per_month": args.per_month or "",
                   "months": " ".join(args.months or [])})

    export = f"{args.output}/{name}_export"
    result.coalesce(1).write.mode("overwrite").parquet(export)
    print(f"Written: {out}\n         {export}  (one file: copy to Drive as data/processed/scored_{name}.parquet)")

    summary = (result.groupBy("year").agg(F.count("*").alias("rows"),
                                          F.round(F.avg("score"), 3).alias("mean_score"),
                                          F.round(F.expr("percentile_approx(score, 0.5)"), 3).alias("median_score"))
               .orderBy("year").toPandas())
    print(summary.to_string(index=False))
    nulls = result.filter(F.col("score").isNull() | F.isnan("score")).count()
    months = result.select("year", "month").distinct().count()
    print(f"rows with missing score: {nulls:,}   months: {months}   rows per month: ~{n / max(months, 1):,.0f}")


if __name__ == "__main__":
    main()
