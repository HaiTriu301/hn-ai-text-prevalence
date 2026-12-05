"""
e4_scoring_throughput.py
========================
Experiment E4 — detector inference throughput: texts per second vs batch size and max_length,
on the Spark cluster (CPU, all workers) and on one local machine (GPU or CPU), and what it means for scoring
the whole HN sample (time, and cost when a price per hour is given).

Owner : TV4
Status: implemented
Runs on: --mode spark: EC2 Spark cluster (inside the master container)
         --mode local: one process on a laptop with an NVIDIA GPU (or CPU with --device cpu)

Input :
  - spark: config.S3_HN_SAMPLE (texts of the monthly sample); local: data/processed/hn_testset.parquet (HN texts)
  - the detector: models/<run>/ (RoBERTa) or models/gpt2 / openai-community/gpt2 (perplexity)
Output:
  - outputs/benchmarks/e4_scoring_throughput.csv — mode, device, detector, n_workers, cores, batch_size,
    max_length, rows, seconds, rows_per_s, est_hours_scored, est_hours_full (+ machine / cluster description)

Steps:
  1. Take --rows texts (fixed order by a hash of the id, so every run scores the same texts).
  2. Warm up once per max_length (model loading is not timed), then time each batch_size x max_length config.
  3. Estimate hours for the texts scored in phase 6 and for the full sample (rows / measured texts per second);
     the report must label these as estimates.

Usage:
  # cluster, CPU (inside the master container)
  spark-submit --master spark://spark-master:7077 scripts/benchmarks/e4_scoring_throughput.py --mode spark --run B_ratio3_weighted
  # laptop GPU (repo root, .venv)
  python scripts/benchmarks/e4_scoring_throughput.py --mode local --run B_ratio3_weighted
  python scripts/benchmarks/e4_scoring_throughput.py --mode local --detector perplexity
"""

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as C                                                        # noqa: E402
from src.bench_utils import append_rows, machine_info, stamp               # noqa: E402

TEXT_CANDIDATES = ["text_clean", "clean_text", "text"]


def parse_args():
    p = argparse.ArgumentParser(description="E4: scoring throughput benchmark.")
    p.add_argument("--mode", choices=["spark", "local"], default="local")
    p.add_argument("--detector", choices=["roberta", "perplexity"], default="roberta")
    p.add_argument("--run", default="B_ratio3_weighted", help="RoBERTa run folder under models/")
    p.add_argument("--model_dir", default=None, help="default: models/<run> (roberta) or models/gpt2 / hub gpt2")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto", help="local mode only")
    p.add_argument("--input", default=None, help="default: S3 sample (spark) / hn_testset.parquet (local)")
    p.add_argument("--rows", type=int, default=2000)
    p.add_argument("--batch_sizes", nargs="*", type=int, default=[16, 32, 64])
    p.add_argument("--max_lengths", nargs="*", type=int, default=[128, 256, 512])
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--scored_rows", type=int, default=84_000, help="texts scored in phase 6 (for the estimate)")
    p.add_argument("--full_rows", type=int, default=None,
                   help="texts in the full monthly sample (spark mode counts it when not given)")
    p.add_argument("--price_per_hour", type=float, default=None, help="USD per hour of this machine / cluster")
    p.add_argument("--local", action="store_true", help="spark mode with local paths, no S3A (testing)")
    p.add_argument("--out", default=str(C.BENCHMARKS_DIR / "e4_scoring_throughput.csv"))
    return p.parse_args()


def model_path(args) -> str:
    if args.model_dir:
        return args.model_dir
    if args.detector == "roberta":
        return str(C.MODELS_DIR / args.run)
    local = C.ROOT / "models" / "gpt2"
    return str(local) if local.exists() else C.PERPLEXITY_MODEL


def estimate(row: dict, args, full_rows):
    rps = row["rows_per_s"]
    row["est_hours_scored"] = round(args.scored_rows / rps / 3600, 2)
    row["est_hours_full"] = round(full_rows / rps / 3600, 2) if full_rows else ""
    if args.price_per_hour:
        row["est_cost_full_usd"] = round(row["est_hours_full"] * args.price_per_hour, 2) if full_rows else ""
    return row


# ------------------------------------------------------------------ local: one process, GPU or CPU

def run_local(args, base):
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import numpy as np
    import pandas as pd
    import torch
    from src.text_utils import stable_hash

    path = Path(args.input) if args.input else C.PROCESSED_DIR / "hn_testset.parquet"
    df = pd.read_parquet(path)
    col = next(c for c in TEXT_CANDIDATES if c in df.columns)
    df = df.assign(_o=df["id"].astype(str).map(stable_hash)).sort_values("_o").head(args.rows)
    texts = df[col].fillna("").astype(str).tolist()
    cuda = torch.cuda.is_available() and args.device != "cpu"
    device = "cuda:" + torch.cuda.get_device_name(0) if cuda else f"cpu ({os.cpu_count()} threads)"
    print(f"{len(texts):,} texts from {path} on {device}")

    def sync():
        if cuda:
            torch.cuda.synchronize()

    rows = []
    for L in args.max_lengths:
        if args.detector == "roberta":
            from src.inference import load_detector, score_texts
            tok, model, dev = load_detector(model_path(args))
            fn = lambda t, b: score_texts(t, tok, model, dev, batch_size=b, max_length=L)   # noqa: E731
        else:
            from src.zero_shot import PerplexityDetector
            det = PerplexityDetector(model_path(args), max_length=L)
            fn = lambda t, b: det.score(t, batch_size=b)                                       # noqa: E731
        fn(texts[:64], 16)          # warm-up (CUDA kernels, caches)
        sync()
        for b in args.batch_sizes:
            for rep in range(1, args.repeats + 1):
                try:
                    t0 = time.perf_counter()
                    fn(texts, b)
                    sync()
                    s = time.perf_counter() - t0
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    print(f"  max_length {L:>3}, batch {b:>3}: out of GPU memory")
                    rows.append({**base, "device": device, "max_length": L, "batch_size": b, "rows": len(texts),
                                 "status": "out of memory"})
                    break
                row = {**base, "device": device, "max_length": L, "batch_size": b, "repeat": rep,
                       "rows": len(texts), "seconds": round(s, 2), "rows_per_s": round(len(texts) / s, 2),
                       "status": "ok"}
                rows.append(estimate(row, args, args.full_rows))
                print(f"  max_length {L:>3}, batch {b:>3}: {row['rows_per_s']:8.1f} texts/s")
        del fn
        if cuda:
            torch.cuda.empty_cache()
    return rows


# ------------------------------------------------------------------ spark: all workers, CPU

def run_spark(args, base):
    import pandas as pd
    from pyspark import StorageLevel
    from pyspark.sql import functions as F
    from pyspark.sql import types as T
    from pyspark.sql.functions import pandas_udf
    from src.bench_utils import spark_info
    from src.spark_utils import get_spark

    spark = get_spark("bench-e4-scoring", use_s3=not args.local,
                      extra_conf={"spark.sql.execution.arrow.maxRecordsPerBatch": "256"})
    info = spark_info(spark)
    print(f"cluster: {info}")
    src_df = spark.read.option("recursiveFileLookup", "true").parquet(args.input or C.S3_HN_SAMPLE)
    col = next(c for c in TEXT_CANDIDATES if c in src_df.columns)
    full_rows = args.full_rows or src_df.count()
    texts = (src_df.select(F.col("id").cast("string").alias("id"), F.col(col).alias("text"))
             .orderBy(F.xxhash64("id", F.lit(C.SEED))).limit(args.rows)
             .repartition(info["cores"] * 4).persist(StorageLevel.MEMORY_AND_DISK))
    n = texts.count()
    print(f"{n:,} texts (of {full_rows:,} in the sample), {info['cores']} cores")
    detector, path = args.detector, model_path(args)

    def make_udf(batch_size: int, max_length: int):
        @pandas_udf(T.FloatType())
        def score_udf(s: pd.Series) -> pd.Series:
            from src.spark_scoring import score_series      # model cached once per Python worker
            return pd.Series(score_series(s.tolist(), detector, path, max_length, 1, batch_size))
        return score_udf

    rows = []
    for L in args.max_lengths:
        for b in args.batch_sizes:
            score_udf = make_udf(b, L)
            if b == args.batch_sizes[0]:   # warm-up: every worker loads the model for this max_length (not timed)
                texts.select(score_udf("text").alias("s")).agg(F.count("s")).collect()
            for rep in range(1, args.repeats + 1):
                t0 = time.perf_counter()
                texts.select(score_udf("text").alias("s")).agg(F.sum("s")).collect()
                s = time.perf_counter() - t0
                row = {**base, **info, "device": f"cpu x {info['cores']} cores (Spark)", "max_length": L,
                       "batch_size": b, "repeat": rep, "rows": n, "seconds": round(s, 2),
                       "rows_per_s": round(n / s, 2), "status": "ok"}
                rows.append(estimate(row, args, full_rows))
                print(f"  max_length {L:>3}, batch {b:>3}: {row['rows_per_s']:8.1f} texts/s")
    spark.stop()
    return rows


def main():
    args = parse_args()
    base = {**stamp(), **machine_info(), "mode": args.mode, "detector": args.detector,
            "run": args.run if args.detector == "roberta" else "gpt2"}
    rows = run_spark(args, base) if args.mode == "spark" else run_local(args, base)
    append_rows(Path(args.out), rows)
    ok = [r for r in rows if r.get("status") == "ok"]
    if ok:
        best = max(ok, key=lambda r: r["rows_per_s"])
        prod = next((r for r in ok if r["batch_size"] == 32 and r["max_length"] == 256), None)
        shown = ([("production setting of phase 6 (batch 32, max_length 256)", prod)] if prod else []) + \
                [("fastest setting", best)]
        for name, r in shown:
            print(f"\n{name}: batch {r['batch_size']}, max_length {r['max_length']} → {r['rows_per_s']:.1f} texts/s")
            print(f"  ESTIMATE: {args.scored_rows:,} scored texts ≈ {r['est_hours_scored']} h"
                  + (f"; full sample ≈ {r['est_hours_full']} h" if r.get("est_hours_full") != "" else "")
                  + (f" (≈ {r['est_cost_full_usd']} USD)" if r.get("est_cost_full_usd") not in (None, "") else ""))


if __name__ == "__main__":
    main()
