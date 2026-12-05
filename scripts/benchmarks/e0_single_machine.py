"""
e0_single_machine.py
====================
Experiment E0 — Big Data justification: can ONE machine do the HN ETL without Spark?
Runs the same steps as scripts/hn/03_etl_hn.py with pandas in a single process on 1, 2, 4, ... years of the
raw archive, and records runtime per stage and PEAK MEMORY. Results are compared with E2 (Spark, same years)
and extrapolated (clearly marked as estimates) to the full archive.

Owner : TV1 / TV2
Runs on: one machine, no Spark — the EC2 host (in .venv, with the Spark containers idle) or a laptop.
         Every data size runs in a fresh child process so that its peak memory is measured on its own.

Input : the raw monthly files <input>/YYYY/YYYY-MM.parquet — S3 (s3://..., read with pyarrow and the EC2 role)
        or a local copy (aws s3 cp ... --recursive)
Output: outputs/benchmarks/e0_single_machine.csv — n_years, years, n_items, n_texts, read_s, clean_s, roots_s,
        write_s, total_s, peak_rss_gb, status (+ machine description)

Steps (per size, years ending at --end_year):
  1. Read id, type, time, text, parent, deleted, dead, title of every file into pandas.
  2. Drop deleted / dead / empty; clean HTML (src.hn_cleaning.clean_hn_html) row by row; count words; keep >= 50.
  3. Kind; root story of every comment by iterative parent lookups over all loaded items.
  4. Write Parquet to a temporary folder (deleted afterwards).
  A size is SKIPPED (not crashed) when the previous size predicts more memory than --max_ram_frac of the machine.

Usage:
  python scripts/benchmarks/e0_single_machine.py --sizes 1 2 4                                  # from S3 (EC2 host)
  python scripts/benchmarks/e0_single_machine.py --input data/raw/hn/data --sizes 1 2            # local copy
  python scripts/benchmarks/e0_single_machine.py --sizes 1 --months 2                           # quick test
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as C                                                           # noqa: E402
from src.bench_utils import append_rows, machine_info, stamp                 # noqa: E402

COMMENT, ROOT_TYPES = 2, (1, 3, 5)
COLS = ["id", "type", "time", "text", "parent", "deleted", "dead", "title"]
FULL_ARCHIVE_ITEMS = 49_360_000      # dataset card [6]; used only for the extrapolation (estimate)


def parse_args():
    p = argparse.ArgumentParser(description="E0: single-machine (pandas) baseline of the HN ETL.")
    p.add_argument("--input", default=C.S3_HN_RAW.replace("s3a://", "s3://") + "/data",
                   help="raw monthly files: s3://bucket/.../data or a local folder")
    p.add_argument("--sizes", nargs="*", type=int, default=[1, 2, 4], help="numbers of years")
    p.add_argument("--end_year", type=int, default=2025)
    p.add_argument("--months", type=int, default=12, help="months per year to read (test: 1 or 2)")
    p.add_argument("--min_words", type=int, default=C.HN_MIN_WORDS)
    p.add_argument("--max_ram_frac", type=float, default=0.85, help="skip a size predicted above this share of RAM")
    p.add_argument("--region", default="ap-southeast-2")
    p.add_argument("--out", default=str(C.BENCHMARKS_DIR / "e0_single_machine.csv"))
    p.add_argument("--child", nargs="*", type=int, default=None, help=argparse.SUPPRESS)   # internal
    return p.parse_args()


# ------------------------------------------------------------------ child: one data size, one process

def list_files(base: str, years, months: int, region: str):
    import pyarrow.fs as pafs
    if base.startswith("s3://"):
        fs, root = pafs.S3FileSystem(region=region), base[len("s3://"):]
    else:
        fs, root = pafs.LocalFileSystem(), str(Path(base).resolve())
    files = []
    for y in years:
        for m in range(1, months + 1):
            f = f"{root.rstrip('/')}/{y}/{y}-{m:02d}.parquet"
            if fs.get_file_info(f).type == pafs.FileType.File:
                files.append(f)
    return fs, files


def peak_rss_gb() -> float:
    try:
        import resource                                     # Linux / macOS
        kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(kb / 2**20 if sys.platform != "darwin" else kb / 2**30, 3)
    except ImportError:                                     # Windows
        import psutil
        return round(psutil.Process().memory_info().peak_wset / 2**30, 3)


def child(years, args) -> dict:
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    from src.hn_cleaning import clean_hn_html
    from src.text_utils import word_count

    fs, files = list_files(args.input, years, args.months, args.region)
    if not files:
        return {"status": f"no files for {years} under {args.input}"}
    t = {}
    t0 = time.perf_counter()
    tables = []
    for f in files:
        tb = pq.read_table(f, columns=COLS, filesystem=fs)
        tables.append(tb.cast(pa.schema([("id", pa.int64()), ("type", pa.int8()), ("time", pa.timestamp("us", tz="UTC")),
                                         ("text", pa.string()), ("parent", pa.int64()), ("deleted", pa.int8()),
                                         ("dead", pa.int8()), ("title", pa.string())])))
    df = pa.concat_tables(tables).to_pandas()
    del tables
    t["read_s"] = time.perf_counter() - t0
    n_items = len(df)

    t0 = time.perf_counter()
    keep = ((df["deleted"].fillna(0) == 0) & (df["dead"].fillna(0) == 0) & df["type"].isin([1, COMMENT])
            & (df["text"].fillna("").str.strip().str.len() > 0))
    texts = df.loc[keep, ["id", "type", "time", "parent", "title", "text"]].copy()
    texts["text_clean"] = texts["text"].map(clean_hn_html)
    texts["n_words"] = texts["text_clean"].map(word_count)
    texts = texts[texts["n_words"] >= args.min_words].drop(columns="text")
    t["clean_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    title = texts["title"].fillna("").str.lower().str.lstrip()
    texts["kind"] = "comment"
    posts = texts["type"] != COMMENT
    texts.loc[posts, "kind"] = "other_self_post"
    texts.loc[posts & title.str.startswith("ask hn"), "kind"] = "ask_hn"
    texts.loc[posts & title.str.startswith("show hn"), "kind"] = "show_hn"
    parent_of = pd.Series(df["parent"].values, index=df["id"].values)
    type_of = pd.Series(df["type"].values, index=df["id"].values)
    parent_of = parent_of[~parent_of.index.duplicated()]
    type_of = type_of[~type_of.index.duplicated()]
    com = texts["kind"] == "comment"
    anc = texts.loc[com, "parent"].copy()
    root = pd.Series(pd.NA, index=anc.index, dtype="Int64")
    pending = anc.index
    for _ in range(30):                                     # walk up one level per round, like the Spark job
        if len(pending) == 0:
            break
        a = anc.loc[pending]
        ty = a.map(type_of)
        is_root = ty.isin(ROOT_TYPES)
        root.loc[is_root[is_root].index] = a[is_root].values
        up = (ty == COMMENT) & (a.map(parent_of).fillna(0) > 0)
        pending = up[up].index
        anc.loc[pending] = a[up].map(parent_of).astype("int64").values
    texts["root_story_id"] = root
    texts.loc[~com, "root_story_id"] = texts.loc[~com, "id"]
    t["roots_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    tmp = Path(tempfile.mkdtemp(prefix="e0_"))
    try:
        texts["year"], texts["month"] = texts["time"].dt.year, texts["time"].dt.month
        texts.to_parquet(tmp / "clean.parquet", index=False)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    t["write_s"] = time.perf_counter() - t0
    return {"n_items": n_items, "n_texts": int(len(texts)), "n_files": len(files),
            **{k: round(v, 2) for k, v in t.items()}, "total_s": round(sum(t.values()), 2),
            "peak_rss_gb": peak_rss_gb(), "status": "ok"}


# ------------------------------------------------------------------ parent: sizes, skip rule, CSV, extrapolation

def main():
    args = parse_args()
    if args.child is not None:
        print("RESULT " + json.dumps(child(args.child, args)))
        return

    info = machine_info()
    ram = info["host_ram_gb"] or 0
    print(f"machine: {info}")
    rows, per_year_gb = [], None
    for n in sorted(args.sizes):
        years = list(range(args.end_year - n + 1, args.end_year + 1))
        base = {**stamp(), **info, "n_years": n, "years": f"{years[0]}-{years[-1]}", "months_per_year": args.months}
        if per_year_gb and ram and per_year_gb * n > args.max_ram_frac * ram:
            est = round(per_year_gb * n, 1)
            print(f"{n} year(s): SKIPPED — predicted peak {est} GB > {args.max_ram_frac:.0%} of {ram} GB RAM")
            rows.append({**base, "status": f"skipped: predicted {est} GB > {args.max_ram_frac:.0%} of RAM",
                         "predicted_peak_gb": est})
            continue
        print(f"{n} year(s) {years[0]}–{years[-1]}: running in a child process ...", flush=True)
        cmd = [sys.executable, __file__, "--input", args.input, "--months", str(args.months), "--region", args.region,
               "--min_words", str(args.min_words), "--child", *map(str, years)]
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True)
        line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")), None)
        if proc.returncode != 0 or line is None:
            killed = proc.returncode in (-9, 137) or "MemoryError" in proc.stderr
            status = "out of memory" if killed else f"failed (exit {proc.returncode})"
            print(f"  {status} after {time.perf_counter() - t0:.0f} s\n{proc.stderr[-800:]}")
            rows.append({**base, "status": status, "total_s": round(time.perf_counter() - t0, 1)})
            continue
        r = json.loads(line[len("RESULT "):])
        if r.get("status") != "ok":
            print(f"  {r['status']}")
            rows.append({**base, **r})
            continue
        per_year_gb = r["peak_rss_gb"] / n * 12 / args.months
        print(f"  items {r['n_items']:,}  texts {r['n_texts']:,}  time {r['total_s']:.0f} s "
              f"(read {r['read_s']:.0f}, clean {r['clean_s']:.0f}, roots {r['roots_s']:.0f}, write {r['write_s']:.0f})  "
              f"peak RAM {r['peak_rss_gb']:.2f} GB")
        rows.append({**base, **r})
    append_rows(Path(args.out), rows)

    ok = sorted([r for r in rows if r.get("status") == "ok"], key=lambda r: r["n_items"])
    if ok:
        hi = ok[-1]
        if len(ok) >= 2 and hi["n_items"] > ok[0]["n_items"]:
            lo = ok[0]          # slope between the smallest and largest size: excludes the fixed Python overhead
            d_items = (hi["n_items"] - lo["n_items"]) / 1e6
            gb_per_m = (hi["peak_rss_gb"] - lo["peak_rss_gb"]) / d_items
            s_per_m = (hi["total_s"] - lo["total_s"]) / d_items
            gb0 = hi["peak_rss_gb"] - gb_per_m * hi["n_items"] / 1e6
            how = f"slope between {lo['n_years']} and {hi['n_years']} year(s)"
        else:
            gb_per_m, s_per_m, gb0 = hi["peak_rss_gb"] / (hi["n_items"] / 1e6), hi["total_s"] / (hi["n_items"] / 1e6), 0.0
            how = "one size only: ratio, includes the fixed overhead (run 2+ sizes for a better estimate)"
        full_gb = gb0 + gb_per_m * FULL_ARCHIVE_ITEMS / 1e6
        full_h = s_per_m * FULL_ARCHIVE_ITEMS / 1e6 / 3600
        print(f"\nEXTRAPOLATION (estimate, linear in items, {how}; the rows above are measured):")
        print(f"  +{gb_per_m:.2f} GB peak RAM and +{s_per_m / 60:.1f} min per million items on this machine")
        print(f"  full archive ≈ {FULL_ARCHIVE_ITEMS / 1e6:.1f} M items → ≈ {full_gb:.0f} GB peak RAM and ≈ {full_h:.1f} h "
              f"in one process, vs {ram} GB RAM on this machine")
        append_rows(Path(args.out).with_name("e0_extrapolation.csv"),
                    [{**stamp(), **info, "method": how, "gb_per_million_items": round(gb_per_m, 3),
                      "min_per_million_items": round(s_per_m / 60, 2), "full_archive_items": FULL_ARCHIVE_ITEMS,
                      "est_full_peak_gb": round(full_gb, 1), "est_full_hours": round(full_h, 2), "kind": "ESTIMATE"}])


if __name__ == "__main__":
    main()
