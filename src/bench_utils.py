"""
src/bench_utils.py
==================
Shared helpers for the phase 8 system experiments (scripts/benchmarks/e0..e4):
environment description, timing, S3 / HDFS sizes, CSV logging, and the HN ETL job
re-used from scripts/hn/03_etl_hn.py so that E2 and E3 time exactly the production code.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import os
import platform
import statistics
import time
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ environment

def instance_type() -> str:
    """EC2 instance type from the instance metadata service (IMDSv2); env HNAI_INSTANCE_TYPE overrides;
    'local' when not on EC2."""
    if os.environ.get("HNAI_INSTANCE_TYPE"):
        return os.environ["HNAI_INSTANCE_TYPE"]
    try:
        req = urllib.request.Request("http://169.254.169.254/latest/api/token", method="PUT",
                                     headers={"X-aws-ec2-metadata-token-ttl-seconds": "60"})
        token = urllib.request.urlopen(req, timeout=1).read().decode()
        req = urllib.request.Request("http://169.254.169.254/latest/meta-data/instance-type",
                                     headers={"X-aws-ec2-metadata-token": token})
        return urllib.request.urlopen(req, timeout=1).read().decode()
    except Exception:
        return "local"


def machine_info() -> dict:
    try:
        import psutil
        ram_gb = round(psutil.virtual_memory().total / 2**30, 1)
    except Exception:
        ram_gb = None
    return {"instance_type": instance_type(), "host_vcpu": os.cpu_count(), "host_ram_gb": ram_gb,
            "python": platform.python_version()}


def spark_info(spark, wait_s: int = 60) -> dict:
    """Live cluster size: executors registered with the driver (waits until the count is stable)."""
    sc = spark.sparkContext
    local = sc.master.startswith("local")
    n_exec, last, stable_since, t0 = 0, -1, time.time(), time.time()
    while not local and time.time() - t0 < wait_s:
        n_exec = sc._jsc.sc().getExecutorMemoryStatus().size() - 1       # minus the driver
        if n_exec != last:
            last, stable_since = n_exec, time.time()
        elif n_exec > 0 and time.time() - stable_since > 5:
            break
        time.sleep(1)
    return {"spark_version": spark.version, "master": sc.master,
            "n_workers": 1 if local else n_exec, "cores": sc.defaultParallelism,
            "executor_memory": sc.getConf().get("spark.executor.memory", "default")}


# ------------------------------------------------------------------ timing / sizes / files

class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.s = time.perf_counter() - self.t0


def hadoop_fs(spark, path: str):
    jvm = spark._jvm
    p = jvm.org.apache.hadoop.fs.Path(path)
    return p.getFileSystem(spark._jsc.hadoopConfiguration()), p


def path_bytes(spark, path: str) -> int:
    """Total bytes under a path (s3a:// or local), via the Hadoop file system Spark uses."""
    fs, p = hadoop_fs(spark, path)
    return int(fs.getContentSummary(p).getLength()) if fs.exists(p) else 0


def delete_path(spark, path: str) -> None:
    fs, p = hadoop_fs(spark, path)
    if fs.exists(p):
        fs.delete(p, True)


def year_paths(base: str, years) -> list:
    """Monthly raw files are stored as <base>/YYYY/YYYY-MM.parquet."""
    return [f"{base.rstrip('/')}/{y}" for y in years]


def append_rows(path: Path, rows: list) -> None:
    """Append dict rows to a CSV (header written once; new columns are tolerated by rewriting)."""
    if not rows:
        return
    path = Path(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        old = []
        if path.exists():
            with open(path, newline="", encoding="utf-8") as f:
                old = list(csv.DictReader(f))
        fields = list(dict.fromkeys([k for r in old + rows for k in r]))
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(old + rows)
        print(f"Appended {len(rows)} row(s) to {path}")
    except OSError as e:     # e.g. the container user cannot write to the mounted repo
        print(f"(could not write {path}: {e}) — rows as JSON below, keep them:")
        for r in rows:
            print("ROW " + json.dumps(r))


def stamp() -> dict:
    return {"date": datetime.now().strftime("%Y-%m-%d %H:%M")}


def median(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


# ------------------------------------------------------------------ the production ETL as a function

def _etl_module():
    spec = importlib.util.spec_from_file_location("etl_hn", ROOT / "scripts" / "hn" / "03_etl_hn.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_etl(spark, input_paths: list, output: str, min_words: int = 50, max_depth_iter: int = 30,
            partitions: int = 200) -> dict:
    """The steps of scripts/hn/03_etl_hn.py on the given raw folders (all their items, no time filter):
    read -> drop deleted/dead/empty -> clean HTML + count words (pandas UDF) -> keep >= min_words -> kind
    -> root story by iterative parent joins -> write Parquet partitioned by year/month.
    Returns timings per stage and row counts. Roots older than the input years stay unresolved (benchmark only)."""
    from pyspark import StorageLevel
    from pyspark.sql import functions as F

    m = _etl_module()
    timings = {}
    with Timer() as t:
        raw = (spark.read.option("pathGlobFilter", "*.parquet").option("recursiveFileLookup", "true")
               .parquet(*input_paths))
        raw = _select_raw(raw, F)
        nodes = (raw.select(F.col("id").alias("nid"), F.col("parent").alias("nparent"), F.col("type").alias("ntype"))
                 .repartition(partitions, "nid").persist(StorageLevel.MEMORY_AND_DISK))
        n_items = nodes.count()
    timings["read_s"] = t.s

    with Timer() as t:
        keep = ((F.col("deleted") == 0) & (F.col("dead") == 0) & (F.length(F.trim("text")) > 0)
                & F.col("type").isin(1, m.COMMENT))
        texts = (raw.filter(keep).withColumn("c", m.clean_udf(F.col("text")))
                 .select("id", "type", "time", "parent", "title",
                         F.col("c.text_clean").alias("text_clean"), F.col("c.n_words").alias("n_words"))
                 .filter(F.col("n_words") >= min_words).persist(StorageLevel.MEMORY_AND_DISK))
        n_texts = texts.count()
    timings["clean_s"] = t.s

    with Timer() as t:
        texts = texts.withColumn("kind", F.when(F.col("type") == m.COMMENT, "comment")
                                 .otherwise(m.title_kind(F.col("title"), "other_self_post")))
        posts = texts.filter(F.col("kind") != "comment").select(
            "id", F.col("id").alias("root_story_id"), F.lit(0).alias("depth"))
        links = posts.unionByName(m.resolve_roots(texts.filter(F.col("kind") == "comment").select("id", "parent"),
                                                  nodes, max_depth_iter))
        roots = (raw.filter(F.col("type").isin(m.ROOT_TYPES))
                 .select(F.col("id").alias("root_story_id"), F.col("title").alias("story_title")))
        out = (texts.join(links, "id", "left").join(roots, "root_story_id", "left")
               .withColumn("year", F.year("time")).withColumn("month", F.month("time"))
               .select("id", "kind", "time", "year", "month", "root_story_id", "depth",
                       "text_clean", "n_words", "story_title"))
        out.repartition("year", "month").write.mode("overwrite").partitionBy("year", "month").parquet(output)
    timings["roots_write_s"] = t.s
    nodes.unpersist()
    texts.unpersist()

    with Timer() as t:     # the aggregation of the analysis: monthly counts and mean length per kind
        res = spark.read.parquet(output)
        agg = res.groupBy("year", "month", "kind").agg(F.count("*").alias("n"), F.avg("n_words").alias("w")).collect()
    timings["agg_s"] = t.s
    timings["etl_s"] = timings["read_s"] + timings["clean_s"] + timings["roots_write_s"]
    return {**timings, "n_items": n_items, "n_texts": n_texts, "n_groups": len(agg)}


def warm_up(spark, input_base: str, year: int, tmp: str) -> None:
    """Run the ETL once on ONE month (not timed): starts the JVM code paths, the Python workers and the
    S3 connections, so the first timed run is not slower than the others."""
    path = f"{input_base.rstrip('/')}/{year}/{year}-01.parquet"
    with Timer() as t:
        run_etl(spark, [path], tmp, partitions=8)
    delete_path(spark, tmp)
    print(f"warm-up on {path}: {t.s:.0f} s (not recorded)")


def _select_raw(raw, F):
    """Same column selection / casts as read_raw() in 03_etl_hn.py, for an already-read DataFrame."""
    return raw.select(F.col("id").cast("long").alias("id"),
                      F.col("type").cast("int").alias("type"),
                      F.col("time").cast("timestamp").alias("time"),
                      F.coalesce(F.col("deleted").cast("int"), F.lit(0)).alias("deleted"),
                      F.coalesce(F.col("dead").cast("int"), F.lit(0)).alias("dead"),
                      F.coalesce(F.col("parent").cast("long"), F.lit(0)).alias("parent"),
                      F.coalesce(F.col("title"), F.lit("")).alias("title"),
                      F.coalesce(F.col("text"), F.lit("")).alias("text"))
