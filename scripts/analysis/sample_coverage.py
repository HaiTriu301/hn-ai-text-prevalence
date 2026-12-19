"""
sample_coverage.py
==================
Does the scored sample cover the HN population? Compares the WEIGHTED scored sample (phase 6 output,
1,000 rows per month) with the full cleaned population (phase 3 output) on:
  - design variables  : kind, length stratum (the sample was stratified on them -> should match closely)
  - other variables   : hour of day, weekday, comment depth, word count (NOT used by the design -> an
                        independent check that the sample is not skewed)
For every variable and year it writes the population share, the unweighted and the weighted sample share,
and the total variation distance (TVD = half the sum of |differences|; 0 = identical, < 0.05 is a close
match). For word count it writes the standardised mean difference (SMD; |SMD| < 0.1 = negligible).
It also checks that every month 2019-2025 is in the sample and how many rows each month has.

Weights: the sample's `weight` (population / sampled rows of month x kind x stratum) is rescaled inside each
month so that the weights of the scored rows add up to that month's population: the 1,000 scored rows are
a uniform hash subsample of the monthly sample, so this gives every scored row its full inverse inclusion
probability.

Owner : TV4 (Spark) + TV1 (report)
Runs on: EC2 Spark cluster (reads S3; the population aggregation is one pass over the clean table)
Input : config.S3_HN_CLEAN                       clean texts (id, kind, time, depth, n_words, year, month)
        S3_HN_SCORED/<run>_export/                scored sample (any folder/file with id, year, month, weight)
Output: outputs/reports/coverage/coverage_categorical.csv   variable, value, year, pop_share, sample_share,
                                                            weighted_share, abs_diff
        outputs/reports/coverage/coverage_tvd.csv           variable, year, tvd_unweighted, tvd_weighted
        outputs/reports/coverage/coverage_numeric.csv       year, pop_mean, pop_sd, sample_mean, smd, medians
        outputs/reports/coverage/coverage_months.csv        year, month, population, scored_rows
        outputs/reports/coverage/coverage_summary.md        short summary for the report appendix
Usage (inside the master container):
  spark-submit --master spark://spark-master:7077 scripts/analysis/sample_coverage.py
  spark-submit --master spark://spark-master:7077 scripts/analysis/sample_coverage.py \
      --scored s3a://<bucket>/hacker-news/scored/B_ratio3_weighted_export/
  # local test without S3
  spark-submit scripts/analysis/sample_coverage.py --local --clean data/interim/hn_clean --scored data/interim/scored
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pyspark.sql import functions as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as C                          # noqa: E402
from src.spark_utils import get_spark       # noqa: E402

OUT_DIR = C.REPORTS_DIR / "coverage"
WEEKDAYS = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]     # Spark dayofweek: 1 = Sunday


def parse_args():
    p = argparse.ArgumentParser(description="Compare the weighted scored sample with the HN population.")
    p.add_argument("--clean", default=C.S3_HN_CLEAN)
    p.add_argument("--scored", default=f"{C.S3_HN_SCORED}/B_ratio3_weighted_export")
    p.add_argument("--years", nargs="*", type=int, default=C.HN_YEARS)
    p.add_argument("--local", action="store_true", help="local paths, no S3A (testing)")
    return p.parse_args()


def stratum_col(n_words):
    """Same labels as 04_sample_hn.py: '50-100', '100-200', '200-10000' (longer texts -> last stratum)."""
    edges = C.HN_LENGTH_STRATA
    labels = [f"{a}-{b}" for a, b in zip(edges[:-1], edges[1:])]
    expr = F.lit(labels[-1])
    for upper, label in reversed(list(zip(edges[1:-1], labels[:-1]))):
        expr = F.when(n_words < upper, label).otherwise(expr)
    return expr


def depth_col(depth):
    return (F.when(depth.isNull(), "post / unresolved")
             .when(depth == 1, "1").when(depth == 2, "2").when(depth == 3, "3")
             .when(depth <= 5, "4-5").otherwise("6+"))


def add_vars(df):
    """Derived variables, computed with the same Spark expressions for population and sample."""
    ts = F.col("time").cast("timestamp")
    df = (df.withColumn("year", F.col("year").cast("int")).withColumn("month", F.col("month").cast("int"))
            .withColumn("stratum", stratum_col(F.col("n_words")))
            .withColumn("hour4", F.concat(F.lpad((F.floor(F.hour(ts) / 4) * 4).cast("string"), 2, "0"),
                                          F.lit("-"),
                                          F.lpad((F.floor(F.hour(ts) / 4) * 4 + 3).cast("string"), 2, "0"),
                                          F.lit(" UTC")))
            .withColumn("weekday", F.element_at(F.array(*[F.lit(d) for d in WEEKDAYS]), F.dayofweek(ts))))
    if "depth" in df.columns:
        df = df.withColumn("depth_bin", F.when(F.col("kind") == "comment", depth_col(F.col("depth")))
                                         .otherwise("post / unresolved"))
    return df


def tvd(a: pd.Series, b: pd.Series) -> float:
    a, b = a.align(b, fill_value=0.0)
    return float(0.5 * (a - b).abs().sum())


def main():
    args = parse_args()
    spark = get_spark("hn-sample-coverage", use_s3=not args.local,
                      extra_conf={"spark.sql.session.timeZone": "UTC"})

    # ---------------- population: one pass over the clean table, only small aggregates come back
    pop = spark.read.parquet(args.clean)
    need = {"id", "kind", "time", "n_words", "year", "month"}
    if need - set(pop.columns):
        sys.exit(f"ERROR: clean table misses {sorted(need - set(pop.columns))}; has {pop.columns}")
    pop = add_vars(pop.filter(F.col("year").cast("int").isin(args.years) & (F.col("n_words") >= C.HN_MIN_WORDS)))
    variables = ["kind", "stratum", "hour4", "weekday"] + (["depth_bin"] if "depth_bin" in pop.columns else [])
    pop.cache()

    pop_months = pop.groupBy("year", "month").count().withColumnRenamed("count", "population").toPandas()
    pop_cat = {v: pop.groupBy("year", v).count().toPandas() for v in variables}
    pop_num = (pop.groupBy("year").agg(F.mean("n_words").alias("pop_mean"), F.stddev("n_words").alias("pop_sd"),
                                       F.expr("percentile_approx(n_words, 0.5)").alias("pop_median"))
               .toPandas())

    # ---------------- scored sample (~84k rows): derived columns in Spark, then pandas
    smp = spark.read.parquet(args.scored)
    need_s = {"id", "kind", "time", "n_words", "year", "month", "weight"}
    if need_s - set(smp.columns):
        sys.exit(f"ERROR: scored table misses {sorted(need_s - set(smp.columns))}; has {smp.columns}")
    smp = add_vars(smp.filter(F.col("year").cast("int").isin(args.years)))
    cols = ["id", "year", "month", "weight", "n_words"] + variables
    s = smp.select(*[c for c in cols if c in smp.columns]).toPandas()
    spark.stop()

    # full weights: rescale inside each month so that they add up to the month's population
    s = s.merge(pop_months, on=["year", "month"], how="left")
    s["w_full"] = s["weight"] * s["population"] / s.groupby(["year", "month"])["weight"].transform("sum")

    # ---------------- months covered
    months = (pop_months.merge(s.groupby(["year", "month"]).size().rename("scored_rows").reset_index(),
                               on=["year", "month"], how="left").fillna({"scored_rows": 0})
              .sort_values(["year", "month"]))
    months["scored_rows"] = months["scored_rows"].astype(int)

    # ---------------- categorical variables, per year and all years together
    cat_rows, tvd_rows = [], []
    for v in variables:
        pc = pop_cat[v]
        groups = [(y, pc[pc["year"] == y], s[s["year"] == y]) for y in sorted(pc["year"].unique())]
        groups.append(("all", pc, s))
        for y, pc_y, s_y in groups:
            p_share = pc_y.groupby(v)["count"].sum() / pc_y["count"].sum()
            u_share = s_y.groupby(v).size() / len(s_y)
            w_share = s_y.groupby(v)["w_full"].sum() / s_y["w_full"].sum()
            for val in sorted(set(p_share.index) | set(u_share.index)):
                ps, us, ws = (float(x.get(val, 0.0)) for x in (p_share, u_share, w_share))
                cat_rows.append({"variable": v, "value": val, "year": y, "pop_share": ps,
                                 "sample_share": us, "weighted_share": ws, "abs_diff": abs(ws - ps)})
            tvd_rows.append({"variable": v, "year": y, "tvd_unweighted": tvd(u_share, p_share),
                             "tvd_weighted": tvd(w_share, p_share)})

    # ---------------- word count: standardised mean difference
    num_rows = []
    for _, r in pop_num.sort_values("year").iterrows():
        s_y = s[s["year"] == r["year"]]
        w_mean = float(np.average(s_y["n_words"], weights=s_y["w_full"]))
        order = np.argsort(s_y["n_words"].to_numpy())
        cw = np.cumsum(s_y["w_full"].to_numpy()[order])
        w_median = float(s_y["n_words"].to_numpy()[order][np.searchsorted(cw, cw[-1] / 2)])
        num_rows.append({"year": int(r["year"]), "pop_mean": r["pop_mean"], "pop_sd": r["pop_sd"],
                         "pop_median": r["pop_median"], "sample_mean_weighted": w_mean,
                         "sample_median_weighted": w_median,
                         "smd": (w_mean - r["pop_mean"]) / r["pop_sd"] if r["pop_sd"] else np.nan})

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cat, tv, num = pd.DataFrame(cat_rows), pd.DataFrame(tvd_rows), pd.DataFrame(num_rows)
    cat.to_csv(OUT_DIR / "coverage_categorical.csv", index=False)
    tv.to_csv(OUT_DIR / "coverage_tvd.csv", index=False)
    num.to_csv(OUT_DIR / "coverage_numeric.csv", index=False)
    months.to_csv(OUT_DIR / "coverage_months.csv", index=False)

    tv_all = tv[tv["year"] == "all"].set_index("variable")
    lines = [
        "# Sample coverage: weighted scored sample vs HN population",
        "",
        f"- Months covered: {int((months['scored_rows'] > 0).sum())} of {len(months)}; "
        f"scored rows per month: min {months['scored_rows'].min():,}, median {int(months['scored_rows'].median()):,}, "
        f"max {months['scored_rows'].max():,}.",
        f"- Population texts (>= {C.HN_MIN_WORDS} words): {int(months['population'].sum()):,}; "
        f"scored rows: {len(s):,}.",
        "",
        "| Variable | Used by the design | TVD unweighted | TVD weighted | Worst year (weighted) |",
        "|---|---|---|---|---|",
    ]
    for v in variables:
        per_year = tv[(tv["variable"] == v) & (tv["year"] != "all")]
        worst = per_year.loc[per_year["tvd_weighted"].idxmax()]
        lines.append(f"| {v} | {'yes' if v in ('kind', 'stratum') else 'no'} | "
                     f"{tv_all.loc[v, 'tvd_unweighted']:.3f} | {tv_all.loc[v, 'tvd_weighted']:.3f} | "
                     f"{worst['year']} ({worst['tvd_weighted']:.3f}) |")
    lines += ["", "| Year | Population mean words | Weighted sample mean | SMD |", "|---|---|---|---|"]
    lines += [f"| {r.year} | {r.pop_mean:.1f} | {r.sample_mean_weighted:.1f} | {r.smd:+.3f} |"
              for r in num.itertuples()]
    lines += ["", "Rule of thumb: TVD < 0.05 and |SMD| < 0.1 mean the weighted sample matches the population."]
    (OUT_DIR / "coverage_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWritten to {OUT_DIR}")


if __name__ == "__main__":
    main()
