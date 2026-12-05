"""
plots.py   (step 7.4)
========
Figures for the report and slides, from the CSV / JSON outputs of steps 5.5, 7.1–7.3 and phase 8.
No heavy computation; a figure whose input is missing is skipped with a message.

Owner : TV5
Runs on: local

Input :
  - outputs/reports/prevalence/<run>__by_month.csv, __by_quarter.csv, __by_year.csv   (7.2)
  - outputs/reports/its/<run>__by_month__p_acc__fitted.csv                             (7.3)
  - outputs/reports/calibration/<run>__calibration.json                                (7.1)
  - outputs/predictions/<run>__hn_testset.parquet                                      (5.5)
  - outputs/benchmarks/*.csv                                                           (6.x BENCHMARK lines, phase 8)
Output: outputs/figures/*.png (dpi 200); with --copy also report/figures/ (committed to git)

| --which      | figure                                                                                    |
|--------------|-------------------------------------------------------------------------------------------|
| prevalence   | prevalence_<run>.png  monthly AI share (main + scenario + raw), 95 % band, ChatGPT marked  |
| yearly       | yearly_<run>.png      AI share per year with 95 % CI, control years shaded                 |
| its          | its_<run>.png         monthly share, ITS fit and the no-ChatGPT counterfactual            |
| kinds        | kinds_<run>.png       quarterly AI share per kind                                         |
| detectors    | detectors_quarterly.png  quarterly AI share of every run (B vs perplexity)                 |
| calibration  | calibration_<run>.png holdout TPR overall / per mode / per generator, FPR, with 95 % CI   |
| roc          | roc_hn_testset.png    holdout ROC on the HN test set, log FPR axis, target FPR marked      |
| benchmarks   | bench_*.png           E0–E4 charts for the CSVs that exist                                |

Usage:
  python scripts/analysis/plots.py
  python scripts/analysis/plots.py --runs B_ratio3_weighted perplexity --which prevalence its --copy
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates           # noqa: E402
import matplotlib.pyplot as plt             # noqa: E402
import numpy as np                          # noqa: E402
import pandas as pd                         # noqa: E402
from matplotlib.ticker import PercentFormatter   # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as C                          # noqa: E402
from src.metrics import roc_points          # noqa: E402

# Palette: validated categorical order (blue, orange, aqua, yellow) on a white surface. Orange / aqua / yellow are
# below 3:1 contrast, so every series also gets a line style and a text label, and every figure has its CSV.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
STYLES = ["-", "--", ":", "-."]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
CHATGPT = pd.Timestamp("2022-11-30")
FIG_DIR = C.FIGURES_DIR
PREV_DIR = C.REPORTS_DIR / "prevalence"
ALL = ["prevalence", "yearly", "its", "kinds", "detectors", "calibration", "roc", "benchmarks"]


def parse_args():
    p = argparse.ArgumentParser(description="Step 7.4: report figures.")
    p.add_argument("--runs", nargs="+", default=["B_ratio3_weighted", "perplexity"],
                   help="first = main detector (single-run figures are drawn for every run)")
    p.add_argument("--which", nargs="*", default=["all"], choices=ALL + ["all"])
    p.add_argument("--copy", action="store_true", help="also copy the PNGs to report/figures/")
    return p.parse_args()


def style():
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 200, "figure.facecolor": "white", "axes.facecolor": "white",
        "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "axes.grid.axis": "y",
        "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "legend.fontsize": 9, "lines.linewidth": 1.6,
    })


def save(fig, name: str, saved: list):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / name
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    saved.append(path)
    print(f"  {path}")


def skip(what: str, path: Path):
    print(f"  skip {what}: {path} not found")


def read_csv(path: Path):
    return pd.read_csv(path) if path.exists() else None


def months_to_dates(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s.astype(str) + "-15")


def mark_chatgpt(ax):
    ax.axvline(CHATGPT, color=INK2, lw=0.9, ls=(0, (4, 3)))
    ax.annotate("ChatGPT release\n2022-11-30", (CHATGPT, 1), xycoords=("data", "axes fraction"),
                xytext=(4, -4), textcoords="offset points", va="top", fontsize=8, color=INK2)


def end_labels(ax, items, min_gap=0.055):
    """Direct labels at the right end of lines (identity is not carried by color alone).
    items: (x, y, text, color). Call after the y-limits are final; labels are spread apart so they never overlap."""
    if not items:
        return
    lo, hi = ax.get_ylim()
    frac = [(y - lo) / (hi - lo) for _, y, _, _ in items]
    order = np.argsort(frac)
    pos = np.array(frac, dtype=float)
    for a, b in zip(order[:-1], order[1:]):          # push upwards where two labels are too close
        if pos[b] - pos[a] < min_gap:
            pos[b] = pos[a] + min_gap
    if pos.max() > 1.0:                               # keep inside the axes
        pos -= pos.max() - 1.0
    for (x, y, text, color), yf in zip(items, pos):
        ax.plot([x], [y], marker="o", ms=4, color=color, mec="white", mew=1, clip_on=False)
        ax.annotate(text, (x, yf), xycoords=("data", "axes fraction"), xytext=(7, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=INK, annotation_clip=False)


def pct_axis(ax, top=None):
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_ylim(bottom=0, top=top)


def date_axis(ax):
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_xlim(pd.Timestamp(f"{min(C.HN_YEARS)}-01-01"), pd.Timestamp(f"{max(C.HN_YEARS)}-12-31"))


# ------------------------------------------------------------------ figures

def fig_prevalence(run, saved):
    t = read_csv(PREV_DIR / f"{run}__by_month.csv")
    if t is None:
        return skip("prevalence", PREV_DIR / f"{run}__by_month.csv")
    t = t[t["kind"] == "all"].sort_values("month")
    x = months_to_dates(t["month"])
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.fill_between(x, t["p_acc_low"], t["p_acc_high"], color=SERIES[0], alpha=0.15, lw=0, label="95 % CI (main)")
    lines = [("p_acc", "Fully AI-written (main, TPR new)", 0),
             ("p_acc_all", "Incl. AI-polished (scenario, TPR all)", 1),
             ("q_cc", "Raw flagged share (uncorrected)", 2)]
    labels = []
    for col, label, i in lines:
        ax.plot(x, t[col], color=SERIES[i], ls=STYLES[i], label=label)
        labels.append((x.iloc[-1], t[col].iloc[-1], f"{100 * t[col].iloc[-1]:.0f} %", SERIES[i]))
    mark_chatgpt(ax)
    date_axis(ax)
    pct_axis(ax)
    end_labels(ax, labels)
    ax.set_title(f"Share of AI-written texts on Hacker News per month — {run}")
    ax.set_ylabel("share of texts")
    ax.legend(loc="upper left", bbox_to_anchor=(0, 0.92))
    save(fig, f"prevalence_{run}.png", saved)


def fig_yearly(run, saved):
    t = read_csv(PREV_DIR / f"{run}__by_year.csv")
    if t is None:
        return skip("yearly", PREV_DIR / f"{run}__by_year.csv")
    t = t[t["kind"] == "all"].sort_values("year")
    fig, ax = plt.subplots(figsize=(8, 4))
    ctrl = t["year"].between(min(C.HN_CONTROL_YEARS), max(C.HN_CONTROL_YEARS))
    ax.axvspan(-0.5, ctrl.sum() - 0.5, color=GRID, alpha=0.6, lw=0)
    ax.text(0.5 * (ctrl.sum() - 1), 0.98, "control years\n(before ChatGPT)", transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=8, color=INK2)
    pos = np.arange(len(t))
    err = np.vstack([t["p_acc"] - t["p_acc_low"], t["p_acc_high"] - t["p_acc"]]).clip(min=0)
    ax.bar(pos, t["p_acc"], width=0.6, color=SERIES[0], edgecolor="white", lw=1, zorder=2)
    ax.errorbar(pos, t["p_acc"], yerr=err, fmt="none", ecolor=INK, elinewidth=1, capsize=3, zorder=3)
    for xi, v, hi in zip(pos, t["p_acc"], t["p_acc_high"]):
        ax.text(xi, hi, f"{100 * v:.1f} %", ha="center", va="bottom", fontsize=8, color=INK,
                transform=ax.transData)
    ax.set_xticks(pos, t["year"].astype(str))
    ax.grid(axis="x", visible=False)
    pct_axis(ax, top=max(0.05, float(t["p_acc_high"].max()) * 1.18))
    ax.set_title(f"Fully AI-written texts per year (95 % CI) — {run}")
    ax.set_ylabel("share of texts")
    save(fig, f"yearly_{run}.png", saved)


def fig_its(run, saved):
    path = C.REPORTS_DIR / "its" / f"{run}__by_month__p_acc__fitted.csv"
    t = read_csv(path)
    if t is None:
        return skip("its", path)
    if "kind" in t.columns:                       # one series: all kinds together if present
        t = t[t["kind"].astype(str) == "all"] if (t["kind"].astype(str) == "all").any() else \
            t[t["kind"] == t["kind"].iloc[0]]
    t = t.sort_values("month").reset_index(drop=True)
    x = months_to_dates(t["month"])
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(x, t["observed"], ls="none", marker="o", ms=3, color=SERIES[0], alpha=0.55, label="observed (monthly)")
    ax.plot(x, t["fitted"], color=SERIES[0], label="segmented regression")
    post = (x >= pd.Timestamp(C.ITS_BREAK_MONTH + "-01")).to_numpy()
    ax.plot(x[post], t.loc[post, "counterfactual"], color=SERIES[1], ls="--",
            label="counterfactual: pre-ChatGPT trend continued")
    mark_chatgpt(ax)
    date_axis(ax)
    pct_axis(ax)
    ax.set_title(f"Interrupted time series at {C.ITS_BREAK_MONTH} — {run}")
    ax.set_ylabel("fully AI-written share")
    ax.legend(loc="upper left", bbox_to_anchor=(0, 0.92))
    save(fig, f"its_{run}.png", saved)


def fig_kinds(run, saved):
    t = read_csv(PREV_DIR / f"{run}__by_quarter.csv")
    if t is None:
        return skip("kinds", PREV_DIR / f"{run}__by_quarter.csv")
    kinds = [k for k in t["kind"].unique() if k != "all"]
    if not kinds:
        return print("  skip kinds: the sample has no kind column")
    if len(kinds) > len(SERIES):
        print(f"  kinds: {len(kinds)} kinds, plotting the {len(SERIES)} largest")
        kinds = t[t["kind"] != "all"].groupby("kind")["n"].sum().nlargest(len(SERIES)).index.tolist()
    fig, ax = plt.subplots(figsize=(9, 4.2))
    labels = []
    for i, k in enumerate(kinds):
        s = t[t["kind"] == k].sort_values("quarter")
        x = pd.PeriodIndex(s["quarter"], freq="Q").to_timestamp(how="start") + pd.Timedelta(days=45)
        ax.plot(x, s["p_acc"], color=SERIES[i], ls=STYLES[i], marker="o", ms=3, label=k)
        labels.append((x[-1], s["p_acc"].iloc[-1], k, SERIES[i]))
    mark_chatgpt(ax)
    date_axis(ax)
    pct_axis(ax)
    end_labels(ax, labels)
    ax.set_title(f"Fully AI-written share per quarter, by kind — {run}")
    ax.set_ylabel("share of texts")
    ax.legend(loc="upper left", bbox_to_anchor=(0, 0.92))
    save(fig, f"kinds_{run}.png", saved)


def fig_detectors(runs, saved):
    data = [(r, read_csv(PREV_DIR / f"{r}__by_quarter.csv")) for r in runs]
    data = [(r, t[t["kind"] == "all"].sort_values("quarter")) for r, t in data if t is not None]
    if len(data) < 2:
        return print("  skip detectors: needs by_quarter.csv of at least two runs")
    fig, ax = plt.subplots(figsize=(9, 4.2))
    labels = []
    for i, (r, t) in enumerate(data[:len(SERIES)]):
        x = pd.PeriodIndex(t["quarter"], freq="Q").to_timestamp(how="start") + pd.Timedelta(days=45)
        ax.fill_between(x, t["p_acc_low"], t["p_acc_high"], color=SERIES[i], alpha=0.12, lw=0)
        ax.plot(x, t["p_acc"], color=SERIES[i], ls=STYLES[i], label=r)
        labels.append((x[-1], t["p_acc"].iloc[-1], r, SERIES[i]))
    mark_chatgpt(ax)
    date_axis(ax)
    pct_axis(ax)
    end_labels(ax, labels)
    ax.set_title("Fully AI-written share per quarter — detectors compared (95 % bands)")
    ax.set_ylabel("share of texts")
    ax.legend(loc="upper left", bbox_to_anchor=(0, 0.92))
    save(fig, "detectors_quarterly.png", saved)


def fig_calibration(run, saved):
    path = C.REPORTS_DIR / "calibration" / f"{run}__calibration.json"
    if not path.exists():
        return skip("calibration", path)
    h = json.loads(path.read_text(encoding="utf-8"))["holdout"]
    rows = [("TPR all AI texts", h["tpr_all"])]
    rows += [(f"TPR mode = {k}", v) for k, v in sorted(h["tpr_by_mode"].items())]
    rows += [(f"TPR {k.split('/')[-1]}", v) for k, v in sorted(h["tpr_by_generator"].items())]
    rows += [("FPR human texts", h["fpr"])]
    rows = [(n, d) for n, d in rows if d and d.get("value") is not None][::-1]
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(rows) + 1.2))
    pos = np.arange(len(rows))
    vals = np.array([d["value"] for _, d in rows])
    lo = vals - np.array([d["ci_low"] for _, d in rows])
    hi = np.array([d["ci_high"] for _, d in rows]) - vals
    colors = [SERIES[1] if n.startswith("FPR") else SERIES[0] for n, _ in rows]
    ax.barh(pos, vals, height=0.6, color=colors, edgecolor="white", lw=1, zorder=2)
    ax.errorbar(vals, pos, xerr=np.vstack([lo, hi]).clip(min=0), fmt="none", ecolor=INK, elinewidth=1, capsize=3, zorder=3)
    for yi, v, up in zip(pos, vals, vals + hi):
        ax.text(up + 0.01, yi, f"{100 * v:.1f} %", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(pos, [n for n, _ in rows])
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlim(0, 1.08)
    ax.set_title(f"Detection on the HN test set, holdout half (95 % CI) — {run}")
    save(fig, f"calibration_{run}.png", saved)


def fig_roc(runs, saved):
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    drawn = 0
    for i, r in enumerate(runs[:len(SERIES)]):
        path = C.PREDICTIONS_DIR / f"{r}__hn_testset.parquet"
        if not path.exists():
            skip(f"roc {r}", path)
            continue
        df = pd.read_parquet(path)
        if "split" in df.columns:
            df = df[df["split"] == "holdout"]
        fpr, tpr = roc_points(df["label"], df["score"])
        fpr = np.clip(np.asarray(fpr), 1e-4, 1)
        ax.plot(fpr, tpr, color=SERIES[i], ls=STYLES[i], label=r)
        drawn += 1
    if not drawn:
        plt.close(fig)
        return
    ax.axvline(C.TARGET_FPR, color=INK2, lw=0.9, ls=(0, (4, 3)))
    ax.annotate(f"FPR {C.TARGET_FPR:.0%}", (C.TARGET_FPR, 0.02), xytext=(4, 0), textcoords="offset points",
                fontsize=8, color=INK2)
    ax.set_xscale("log")
    ax.set_xlim(1e-3, 1)
    ax.set_ylim(0, 1.01)
    ax.grid(axis="x", visible=True)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("false positive rate (human texts flagged), log scale")
    ax.set_ylabel("true positive rate (AI texts flagged)")
    ax.set_title("ROC on the HN test set (holdout)")
    ax.legend(loc="lower right")
    save(fig, "roc_hn_testset.png", saved)


def fig_benchmarks(saved):
    b = C.BENCHMARKS_DIR
    found = False
    t = read_csv(b / "e4_scoring_spark.csv")
    if t is not None and {"detector", "rows_per_s"} <= set(t.columns):
        found = True
        if "limit" in t.columns:                  # prefer full runs over --limit speed tests
            full = t["limit"].isna() | (t["limit"].astype(str).str.strip() == "")
            t = t[full] if full.any() else t
        g = t.groupby("detector")["rows_per_s"].median().sort_values()
        fig, ax = plt.subplots(figsize=(7, 0.5 * len(g) + 1.3))
        ax.barh(np.arange(len(g)), g.values, height=0.6, color=SERIES[0], edgecolor="white", zorder=2)
        for yi, v in enumerate(g.values):
            ax.text(v, yi, f"  {v:,.1f}", va="center", fontsize=8.5)
        ax.set_yticks(np.arange(len(g)), g.index)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", visible=True)
        ax.set_xlabel("texts scored per second (Spark, CPU, median of runs)")
        ax.set_title("E4 — scoring throughput on the cluster")
        save(fig, "bench_e4_scoring.png", saved)
    t = read_csv(b / "e1_storage_formats.csv")
    if t is not None and {"format", "size_bytes"} <= set(t.columns):
        found = True
        nice = {"csv": "CSV", "json": "JSON", "parquet_snappy": "Parquet\nsnappy", "parquet_zstd": "Parquet\nzstd"}
        order = [f for f in nice if f in set(t["format"])] + [f for f in t["format"].unique() if f not in nice]
        g = t.groupby("format").median(numeric_only=True).reindex(order)
        labels = [nice.get(f, f) for f in g.index]
        cols = [(c, n) for c, n in (("read_full_s", "full scan"), ("read_2cols_s", "2 columns"), ("filter_s", "filter"))
                if c in g.columns]
        fig, axes = plt.subplots(1, 1 + bool(cols), figsize=(10 if cols else 5.5, 3.9))
        axes = np.atleast_1d(axes)
        gb = g["size_bytes"].max() >= 2**30
        axes[0].bar(np.arange(len(g)), g["size_bytes"] / (2**30 if gb else 2**20), color=SERIES[0],
                    edgecolor="white", width=0.6, zorder=2)
        axes[0].set_xticks(np.arange(len(g)), labels)
        axes[0].set_ylabel(f"size on S3 ({'GiB' if gb else 'MiB'})")
        axes[0].set_title("E1 — storage size")
        if cols:
            w = 0.8 / len(cols)
            for i, (c, name) in enumerate(cols):
                axes[1].bar(np.arange(len(g)) + i * w - 0.4 + w / 2, g[c], width=w, color=SERIES[i],
                            edgecolor="white", lw=1, label=name, zorder=2)
            axes[1].set_xticks(np.arange(len(g)), labels)
            axes[1].set_ylabel("seconds (median)")
            axes[1].set_title("E1 — query time")
            axes[1].legend()
        for a in axes:
            a.grid(axis="x", visible=False)
        save(fig, "bench_e1_formats.png", saved)
    t = read_csv(b / "e2_data_scale.csv")
    if t is not None and {"n_years", "etl_s"} <= set(t.columns):
        found = True
        g = t.groupby("n_years").median(numeric_only=True).reset_index()
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(g["n_years"], g["etl_s"] / 60, marker="o", ms=5, color=SERIES[0])
        for xv, yv in zip(g["n_years"], g["etl_s"] / 60):
            ax.annotate(f"{yv:.1f} min", (xv, yv), xytext=(5, -10), textcoords="offset points", fontsize=8)
        ax.set_xlabel("years of HN data")
        ax.set_ylabel("ETL time (minutes, median)")
        ax.set_title("E2 — runtime vs data size")
        ax.set_ylim(bottom=0)
        save(fig, "bench_e2_scale.png", saved)
    t = read_csv(b / "e3_workers.csv")
    if t is not None and {"n_workers", "etl_s"} <= set(t.columns):
        found = True
        g = t.groupby("n_workers").median(numeric_only=True).reset_index().sort_values("n_workers")
        base = g.loc[g["n_workers"] == g["n_workers"].min(), "etl_s"].iloc[0]
        speed = base / g["etl_s"]
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(g["n_workers"], g["n_workers"] / g["n_workers"].min(), color=INK2, ls="--", lw=1, label="ideal (linear)")
        ax.plot(g["n_workers"], speed, marker="o", ms=5, color=SERIES[0], label="measured")
        for xv, yv in zip(g["n_workers"], speed):
            ax.annotate(f"×{yv:.2f}", (xv, yv), xytext=(5, -10), textcoords="offset points", fontsize=8)
        ax.set_xticks(g["n_workers"])
        ax.set_xlabel("Spark workers")
        ax.set_ylabel(f"speedup vs {int(g['n_workers'].min())} worker(s)")
        ax.set_title("E3 — speedup with more workers")
        ax.set_ylim(bottom=0)
        ax.legend(loc="upper left")
        save(fig, "bench_e3_workers.png", saved)
    t = read_csv(b / "e0_single_machine.csv")
    if t is not None and {"n_years", "peak_rss_gb", "total_s", "status"} <= set(t.columns):
        found = True
        ok = t[t["status"] == "ok"].groupby("n_years").median(numeric_only=True).reset_index()
        bad = t[t["status"] != "ok"].drop_duplicates("n_years")
        e2 = read_csv(b / "e2_data_scale.csv")
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
        ax = axes[0]
        ax.plot(ok["n_years"], ok["peak_rss_gb"], marker="o", ms=5, color=SERIES[0], label="pandas, one process")
        ram = pd.to_numeric(t.get("host_ram_gb"), errors="coerce").dropna()
        if len(ram):
            ax.axhline(ram.iloc[0], color=INK2, ls="--", lw=1)
            ax.annotate(f"machine RAM {ram.iloc[0]:.0f} GB", (ax.get_xlim()[0], ram.iloc[0]), xytext=(4, 4),
                        textcoords="offset points", fontsize=8, color=INK2)
        for _, r in bad.iterrows():
            ax.annotate(str(r["status"]).split(":")[0], (r["n_years"], ax.get_ylim()[1] * 0.92), ha="center",
                        fontsize=8, color=SERIES[1])
        ax.set_xlabel("years of HN data")
        ax.set_ylabel("peak memory (GB)")
        ax.set_title("E0 — memory on one machine")
        ax.set_ylim(bottom=0)
        ax = axes[1]
        ax.plot(ok["n_years"], ok["total_s"] / 60, marker="o", ms=5, color=SERIES[0], label="pandas, one process")
        if e2 is not None and {"n_years", "etl_s"} <= set(e2.columns):
            g = e2.groupby("n_years").median(numeric_only=True).reset_index()
            ax.plot(g["n_years"], g["etl_s"] / 60, marker="s", ms=5, color=SERIES[1], ls="--", label="Spark cluster (E2)")
        ax.set_xlabel("years of HN data")
        ax.set_ylabel("ETL time (minutes)")
        ax.set_title("E0 vs E2 — ETL time")
        ax.set_ylim(bottom=0)
        ax.legend(loc="upper left")
        save(fig, "bench_e0_single_machine.png", saved)
    t = read_csv(b / "e4_scoring_throughput.csv")
    if t is not None and {"rows_per_s", "max_length", "batch_size", "device"} <= set(t.columns):
        found = True
        t = t[t.get("status", "ok").astype(str) == "ok"] if "status" in t.columns else t
        t = t.assign(setup=t["mode"].astype(str) + " · " + t["device"].astype(str).str.split("(").str[0].str.strip()
                     + " · " + t["detector"].astype(str))
        setups = t.groupby("setup")["rows_per_s"].max().sort_values(ascending=False).index[:len(SERIES)]
        fig, ax = plt.subplots(figsize=(8, 4.2))
        for i, sname in enumerate(setups):
            g = (t[t["setup"] == sname].groupby("max_length")["rows_per_s"].max().reset_index())
            ax.plot(g["max_length"], g["rows_per_s"], marker="o", ms=5, color=SERIES[i], ls=STYLES[i], label=sname)
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted(t["max_length"].unique()), [str(int(v)) for v in sorted(t["max_length"].unique())])
        ax.set_yscale("log")
        ax.set_xlabel("max_length (tokens)")
        ax.set_ylabel("texts per second (best batch size), log scale")
        ax.set_title("E4 — scoring throughput")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=8)
        save(fig, "bench_e4_grid.png", saved)
    if not found:
        print(f"  skip benchmarks: no usable CSV in {b}")


def main():
    args = parse_args()
    which = ALL if "all" in args.which else args.which
    style()
    saved = []
    print(f"Figures -> {FIG_DIR}")
    for run in args.runs:
        if "prevalence" in which:
            fig_prevalence(run, saved)
        if "yearly" in which:
            fig_yearly(run, saved)
        if "its" in which:
            fig_its(run, saved)
        if "kinds" in which:
            fig_kinds(run, saved)
        if "calibration" in which:
            fig_calibration(run, saved)
    if "detectors" in which:
        fig_detectors(args.runs, saved)
    if "roc" in which:
        fig_roc(args.runs, saved)
    if "benchmarks" in which:
        fig_benchmarks(saved)
    if args.copy and saved:
        dest = C.ROOT / "report" / "figures"
        dest.mkdir(parents=True, exist_ok=True)
        for p in saved:
            shutil.copy2(p, dest / p.name)
        print(f"Copied {len(saved)} figures to {dest}")
    print(f"{len(saved)} figures written.")


if __name__ == "__main__":
    main()
