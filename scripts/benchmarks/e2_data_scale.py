"""
e2_data_scale.py
================
Experiment E2 — data scaling: runtime of the HN ETL + monthly aggregation for 1, 2, 4, 8 years on a fixed cluster.

Owner : TV1
Status: implemented
Runs on: EC2 Spark cluster (inside the master container), 3 workers

Input :
  - config.S3_HN_RAW/data/YYYY — the N years ending at --end_year
Output:
  - outputs/benchmarks/e2_data_scale.csv — n_years, years, n_items, n_texts, input_bytes, read_s, clean_s,
    roots_write_s, etl_s, agg_s, rows_per_s, repeat (+ cluster description)

Steps:
  1. For each data size run the production ETL steps of scripts/hn/03_etl_hn.py (src.bench_utils.run_etl imports
     its functions): read, clean HTML (pandas UDF), >= 50 words, kind, root story by iterative joins, write
     Parquet to a temporary prefix; then the monthly aggregation of the analysis on the written data.
  2. Wall time per stage with time.perf_counter around Spark actions; cache cleared between runs.
  3. Repeat (median in the report); runtime vs data size is expected to be close to linear.
     Roots older than the input years are not resolved here (benchmark only; the production run reads all years).

Usage (inside the master container):
  spark-submit --master spark://spark-master:7077 scripts/benchmarks/e2_data_scale.py --sizes 1 2 4 --repeats 3
  spark-submit --master spark://spark-master:7077 scripts/benchmarks/e2_data_scale.py --sizes 8 --repeats 1
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as C                                                               # noqa: E402
from src.bench_utils import (append_rows, delete_path, machine_info, median,     # noqa: E402
                             path_bytes, run_etl, spark_info, stamp, warm_up, year_paths)
from src.spark_utils import get_spark                                            # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="E2: data scaling benchmark.")
    p.add_argument("--sizes", nargs="*", type=int, default=[1, 2, 4, 8])
    p.add_argument("--end_year", type=int, default=2025)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--input", default=C.S3_HN_RAW + "/data")
    p.add_argument("--tmp", default=f"{C.S3_BUCKET}/benchmarks/e2_tmp")
    p.add_argument("--no_warmup", action="store_true", help="skip the untimed one-month warm-up run")
    p.add_argument("--local", action="store_true", help="local paths, no S3A (testing)")
    p.add_argument("--out", default=str(C.BENCHMARKS_DIR / "e2_data_scale.csv"))
    return p.parse_args()


def main():
    args = parse_args()
    spark = get_spark("bench-e2-scale", use_s3=not args.local,
                      extra_conf={"spark.sql.session.timeZone": "UTC",
                                  "spark.sql.parquet.outputTimestampType": "TIMESTAMP_MICROS"})
    env = {**stamp(), **machine_info(), **spark_info(spark)}
    print(f"cluster: {env}")

    if not args.no_warmup:
        warm_up(spark, args.input, args.end_year, f"{args.tmp}/warmup")
    rows = []
    for n in sorted(args.sizes):
        years = list(range(args.end_year - n + 1, args.end_year + 1))
        paths = year_paths(args.input, years)
        input_bytes = sum(path_bytes(spark, p) for p in paths)
        print(f"\n{n} year(s) {years[0]}–{years[-1]}: {input_bytes / 2**30:.2f} GiB of raw Parquet")
        for rep in range(1, args.repeats + 1):
            spark.catalog.clearCache()
            out = f"{args.tmp}/{n}y_r{rep}"
            r = run_etl(spark, paths, out)
            delete_path(spark, out)
            row = {**env, "n_years": n, "years": f"{years[0]}-{years[-1]}", "input_bytes": input_bytes,
                   "repeat": rep, **{k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()},
                   "rows_per_s": round(r["n_items"] / r["etl_s"], 1)}
            rows.append(row)
            print(f"  repeat {rep}: items {r['n_items']:,} → texts {r['n_texts']:,} | ETL {r['etl_s']:.0f} s "
                  f"(read {r['read_s']:.0f}, clean {r['clean_s']:.0f}, roots+write {r['roots_write_s']:.0f}) | "
                  f"aggregation {r['agg_s']:.1f} s | {row['rows_per_s']:,.0f} items/s")
    append_rows(Path(args.out), rows)

    print("\nyears   items        ETL s (median)   items/s")
    for n in sorted(args.sizes):
        rs = [r for r in rows if r["n_years"] == n]
        print(f"{n:>5} {rs[0]['n_items']:>12,} {median([r['etl_s'] for r in rs]):>14.0f} "
              f"{median([r['rows_per_s'] for r in rs]):>10,.0f}")
    spark.stop()


if __name__ == "__main__":
    main()
