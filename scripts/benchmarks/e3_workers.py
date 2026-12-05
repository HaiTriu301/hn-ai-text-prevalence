"""
e3_workers.py
=============
Experiment E3 — resource scaling: the same ETL job with 1, 2, 3, 4 Spark workers (strong scaling).

Owner : TV1
Status: implemented
Runs on: EC2 (docker compose up --scale spark-worker=N between runs; this script runs once per N)

Input :
  - config.S3_HN_RAW/data/YYYY — a fixed set of years (default 2022–2025)
Output:
  - outputs/benchmarks/e3_workers.csv — one row per run: n_workers, cores, n_items, etl_s, agg_s, ... (+ cluster)
  - outputs/benchmarks/e3_workers_summary.csv — per worker count: median etl_s, speedup, efficiency
    (recomputed from every row of e3_workers.csv after each run)

Steps:
  1. Read the live worker count from the driver (executors registered), check it against --expect_workers.
  2. Run the production ETL + aggregation (src.bench_utils.run_etl) --repeats times; append the timings.
  3. speedup = T(fewest workers) / T(N); efficiency = speedup / (N / fewest workers).

Usage (EC2 host; one block per worker count):
  docker compose -f infra/docker-compose.yml up -d --scale spark-worker=2 && sleep 30
  docker compose -f infra/docker-compose.yml exec -T spark-master spark-submit --master spark://spark-master:7077 \\
      scripts/benchmarks/e3_workers.py --expect_workers 2
"""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as C                                                               # noqa: E402
from src.bench_utils import (append_rows, delete_path, machine_info, median,     # noqa: E402
                             path_bytes, run_etl, spark_info, stamp, warm_up, year_paths)
from src.spark_utils import get_spark                                            # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="E3: worker scaling benchmark.")
    p.add_argument("--years", nargs="*", type=int, default=[2022, 2023, 2024, 2025])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--expect_workers", type=int, default=None, help="stop if the live worker count differs")
    p.add_argument("--input", default=C.S3_HN_RAW + "/data")
    p.add_argument("--tmp", default=f"{C.S3_BUCKET}/benchmarks/e3_tmp")
    p.add_argument("--no_warmup", action="store_true", help="skip the untimed one-month warm-up run")
    p.add_argument("--local", action="store_true", help="local paths, no S3A (testing)")
    p.add_argument("--out", default=str(C.BENCHMARKS_DIR / "e3_workers.csv"))
    return p.parse_args()


def summarise(path: Path):
    """Median ETL time per worker count over every run in the CSV, speedup and efficiency."""
    if not path.exists():
        return
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    by_n = {}
    for r in rows:
        by_n.setdefault(int(r["n_workers"]), []).append(float(r["etl_s"]))
    if not by_n:
        return
    n0 = min(by_n)
    t0 = median(by_n[n0])
    out = []
    print("\nworkers  runs  ETL s (median)  speedup  efficiency")
    for n in sorted(by_n):
        t = median(by_n[n])
        speed = t0 / t
        eff = speed / (n / n0)
        out.append({"n_workers": n, "runs": len(by_n[n]), "etl_s_median": round(t, 1),
                    "speedup": round(speed, 3), "efficiency": round(eff, 3), "baseline_workers": n0})
        print(f"{n:>7} {len(by_n[n]):>5} {t:>15.0f} {speed:>8.2f} {eff:>11.0%}")
    summary = path.with_name(path.stem + "_summary.csv")
    try:
        with open(summary, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0]))
            w.writeheader()
            w.writerows(out)
        print(f"Written: {summary}")
    except OSError as e:
        print(f"(could not write {summary}: {e})")


def main():
    args = parse_args()
    spark = get_spark("bench-e3-workers", use_s3=not args.local,
                      extra_conf={"spark.sql.session.timeZone": "UTC",
                                  "spark.sql.parquet.outputTimestampType": "TIMESTAMP_MICROS"})
    env = {**stamp(), **machine_info(), **spark_info(spark)}
    n = env["n_workers"]
    print(f"cluster: {env}")
    if args.expect_workers is not None and n != args.expect_workers:
        sys.exit(f"ERROR: {n} live workers, expected {args.expect_workers}. Wait a little longer after "
                 f"'docker compose up --scale spark-worker={args.expect_workers}' and check the Spark UI.")

    paths = year_paths(args.input, args.years)
    input_bytes = sum(path_bytes(spark, p) for p in paths)
    if not args.no_warmup:
        warm_up(spark, args.input, args.years[-1], f"{args.tmp}/warmup")
    rows = []
    for rep in range(1, args.repeats + 1):
        spark.catalog.clearCache()
        out = f"{args.tmp}/w{n}_r{rep}"
        r = run_etl(spark, paths, out)
        delete_path(spark, out)
        rows.append({**env, "years": f"{args.years[0]}-{args.years[-1]}", "input_bytes": input_bytes, "repeat": rep,
                     **{k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()}})
        print(f"  {n} worker(s), repeat {rep}: ETL {r['etl_s']:.0f} s, aggregation {r['agg_s']:.1f} s, "
              f"items {r['n_items']:,}")
    append_rows(Path(args.out), rows)
    summarise(Path(args.out))
    spark.stop()


if __name__ == "__main__":
    main()
