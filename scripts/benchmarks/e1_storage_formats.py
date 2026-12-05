"""
e1_storage_formats.py
=====================
Experiment E1 — storage format: CSV vs JSON vs Parquet (snappy / zstd) for the same HN subset.

Owner : TV1
Status: implemented
Runs on: EC2 Spark cluster + S3 (inside the master container)

Input :
  - config.S3_HN_RAW/data/YYYY (one or more years; the scalar columns: list columns cannot be stored in CSV)
Output:
  - outputs/benchmarks/e1_storage_formats.csv — one row per format and repeat: format, size_bytes, write_s,
    read_full_s, read_2cols_s, filter_s, n_rows (+ cluster description)

Steps:
  1. Read the year(s) once, keep the scalar columns, cache in memory, then write the same DataFrame in each
     format to a temporary S3 prefix (write time measured once per format).
  2. Measure the size on S3, and per repeat: full scan (sum of text lengths: every column is decoded),
     projection (2 columns: id, time) and filtered count (comments only). CSV / JSON are read with the known
     schema (no inference), so only the format differs.
  3. Repeat 3 times (median in the report); delete the temporary prefix at the end (unless --keep).

Usage (inside the master container):
  spark-submit --master spark://spark-master:7077 scripts/benchmarks/e1_storage_formats.py --years 2023
"""

import argparse
import sys
from pathlib import Path

from pyspark import StorageLevel
from pyspark.sql import functions as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as C                                                               # noqa: E402
from src.bench_utils import (Timer, append_rows, delete_path, machine_info, median,   # noqa: E402
                             path_bytes, spark_info, stamp, year_paths)
from src.spark_utils import get_spark                                            # noqa: E402

FORMATS = {   # name -> (writer format, writer options, reader format, reader options)
    "csv": ("csv", {"header": "true", "escape": '"', "quoteAll": "true"},
            "csv", {"header": "true", "escape": '"', "multiLine": "true"}),
    "json": ("json", {}, "json", {}),
    "parquet_snappy": ("parquet", {"compression": "snappy"}, "parquet", {}),
    "parquet_zstd": ("parquet", {"compression": "zstd"}, "parquet", {}),
}


def parse_args():
    p = argparse.ArgumentParser(description="E1: storage format benchmark.")
    p.add_argument("--years", nargs="*", type=int, default=[2023])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--input", default=C.S3_HN_RAW + "/data")
    p.add_argument("--tmp", default=f"{C.S3_BUCKET}/benchmarks/e1_tmp")
    p.add_argument("--formats", nargs="*", default=list(FORMATS), choices=list(FORMATS))
    p.add_argument("--keep", action="store_true", help="keep the written copies")
    p.add_argument("--local", action="store_true", help="local paths, no S3A (testing)")
    p.add_argument("--out", default=str(C.BENCHMARKS_DIR / "e1_storage_formats.csv"))
    return p.parse_args()


def main():
    args = parse_args()
    spark = get_spark("bench-e1-formats", use_s3=not args.local,
                      extra_conf={"spark.sql.session.timeZone": "UTC"})
    env = {**stamp(), **machine_info(), **spark_info(spark), "years": " ".join(map(str, args.years))}
    print(f"cluster: {env}")

    raw = (spark.read.option("pathGlobFilter", "*.parquet").option("recursiveFileLookup", "true")
           .parquet(*year_paths(args.input, args.years)))
    df = raw.select(F.col("id").cast("long").alias("id"), F.col("type").cast("int").alias("type"),
                    F.col("by").cast("string").alias("by"), F.col("time").cast("timestamp").alias("time"),
                    F.coalesce(F.col("text"), F.lit("")).alias("text"), F.col("parent").cast("long").alias("parent"),
                    F.col("deleted").cast("int").alias("deleted"), F.col("dead").cast("int").alias("dead"),
                    F.col("title").cast("string").alias("title"), F.col("url").cast("string").alias("url"),
                    F.col("score").cast("int").alias("score"), F.col("descendants").cast("int").alias("descendants"))
    df = df.persist(StorageLevel.MEMORY_AND_DISK)
    n_rows = df.count()
    schema = df.schema
    print(f"rows: {n_rows:,}  (years {args.years})")

    rows = []
    for name in args.formats:
        wfmt, wopt, rfmt, ropt = FORMATS[name]
        path = f"{args.tmp}/{name}"
        with Timer() as t:
            df.write.mode("overwrite").format(wfmt).options(**wopt).save(path)
        write_s, size = t.s, path_bytes(spark, path)
        print(f"{name:<15} written in {write_s:6.1f} s, {size / 2**20:9.1f} MiB")

        def reader():
            r = spark.read.format(rfmt).options(**ropt)
            return (r.schema(schema) if rfmt != "parquet" else r).load(path)

        for rep in range(1, args.repeats + 1):
            spark.catalog.clearCache()
            with Timer() as full:
                reader().agg(F.sum(F.length("text")), F.count("*")).collect()
            with Timer() as proj:
                reader().select("id", "time").agg(F.max("time"), F.count("id")).collect()
            with Timer() as filt:
                reader().filter(F.col("type") == 2).agg(F.count("*")).collect()
            rows.append({**env, "format": name, "repeat": rep, "n_rows": n_rows, "size_bytes": size,
                         "write_s": round(write_s, 2) if rep == 1 else "", "read_full_s": round(full.s, 2),
                         "read_2cols_s": round(proj.s, 2), "filter_s": round(filt.s, 2)})
            print(f"  repeat {rep}: full {full.s:6.2f} s | 2 columns {proj.s:6.2f} s | filter {filt.s:6.2f} s")
        if not args.keep:
            delete_path(spark, path)

    df.unpersist()
    append_rows(Path(args.out), rows)
    base = next((r["size_bytes"] for r in rows if r["format"] == "csv"), None)
    print("\nformat            size MiB   vs CSV   full s  2-col s  filter s   (median)")
    for name in args.formats:
        rs = [r for r in rows if r["format"] == name]
        size = rs[0]["size_bytes"]
        print(f"{name:<15} {size / 2**20:10.1f} {(base / size if base else float('nan')):7.1f}x "
              f"{median([r['read_full_s'] for r in rs]):8.2f} {median([r['read_2cols_s'] for r in rs]):8.2f} "
              f"{median([r['filter_s'] for r in rs]):9.2f}")
    spark.stop()


if __name__ == "__main__":
    main()
