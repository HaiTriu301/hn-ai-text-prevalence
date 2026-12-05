"""
fig_architecture.py   (report, Figure 2)
===================
Draw the system architecture and data flow of the report (Section 3.1):
  GitHub -> EC2 and laptops (code);
  HN archive -> S3 raw -> Spark ETL -> clean -> sample -> Spark scoring -> scored;
  clean -> control-year export -> testset -> laptops (HN test set);
  RAID -> laptop GPU training -> detector -> S3 models -> Spark scoring;
  scored -> Google Drive -> analysis on the laptops.

Owner : TV5
Runs on: local (matplotlib only, no data needed, < 5 seconds)

Output: outputs/figures/fig2_architecture.png (dpi 300) and .pdf; with --copy also report/figures/

Usage (repo root, VS Code terminal, .venv active):
  python scripts/analysis/fig_architecture.py
  python scripts/analysis/fig_architecture.py --copy
"""

import argparse
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                              # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle   # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as C                                                           # noqa: E402

# palette shared with plots.py / fig_method_overview.py
LOCAL, S3, SPARK, EXT = "#257de0", "#f47230", "#f2a600", "#8a8a8a"
FILL = {LOCAL: "#eaf2fc", S3: "#fdeee6", SPARK: "#fdf4dc", EXT: "#f3f3f3"}
INK, INK2, LINE = "#191919", "#555555", "#8a8a8a"

BW, BH = 1.5, 0.82            # default box size
Y_CHAIN, Y_AWS2 = 6.05, 4.85  # rows inside the AWS zone
Y_LOCAL, Y_DRIVE = 2.45, 0.95 # rows inside the local zone
X = {"raw": 2.2, "etl": 3.95, "clean": 5.7, "samp": 7.45, "sample": 9.2, "score": 10.95, "scored": 12.7}


def box(ax, x, y, title, lines=(), env=LOCAL, w=BW, h=BH, title_size=8.8, body_size=7.6):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.07",
                                fc=FILL[env], ec=env, lw=1.3, zorder=3))
    n = len(lines)
    top = y + (0.13 * n if n else 0)
    ax.text(x, top, title, ha="center", va="center", fontsize=title_size, fontweight="bold", color=INK, zorder=4)
    for i, line in enumerate(lines):
        ax.text(x, top - 0.25 * (i + 1), line, ha="center", va="center", fontsize=body_size, color=INK, zorder=4)


def arrow(ax, p, q, label=None, dx=0.0, dy=0.0, rad=0.0, dashed=False, both=False, ha="left"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="<|-|>" if both else "-|>", mutation_scale=11, lw=1.2,
                                 color=LINE, ls=(0, (4, 3)) if dashed else "-", shrinkA=1, shrinkB=1,
                                 connectionstyle=f"arc3,rad={rad}", zorder=2))
    if label:
        ax.text((p[0] + q[0]) / 2 + dx, (p[1] + q[1]) / 2 + dy, label, ha=ha, va="center", fontsize=7.4,
                color=INK2, style="italic", zorder=4, bbox=dict(fc="white", ec="none", pad=0.8))


def zone(ax, x0, y0, x1, y1, color, title, title_y=None):
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="none", ec=color, lw=1.4, ls=(0, (6, 3)), zorder=1))
    ax.text(x0 + 0.15, y1 - 0.22 if title_y is None else title_y, title, ha="left", va="center", fontsize=9.6,
            fontweight="bold", color=color)


def draw(out_png: Path):
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(13, 7.6))
    ax.set_xlim(0.1, 14.5)
    ax.set_ylim(0.05, 8.55)
    ax.axis("off")

    # ---------------- zones
    zone(ax, 0.3, 4.15, 13.75, 7.0, S3, "AWS cloud (ap-southeast-2)", title_y=5.15)
    ax.text(0.45, 4.9, "EC2 instance · Docker Compose ·\nSpark 3.5.8 standalone (1 master + 3 workers)",
            ha="left", va="top", fontsize=7.9, color=INK2, linespacing=1.35)
    zone(ax, 0.3, 0.25, 13.75, 3.65, LOCAL, "Local machines with NVIDIA GPU")
    ax.text(0.45, 3.1, "RTX 4050 6 GB · RTX 3050\nVS Code · Python .venv\nPyTorch · Transformers",
            ha="left", va="top", fontsize=7.9, color=INK2, linespacing=1.35)

    # ---------------- external sources
    box(ax, X["raw"], 7.95, "Hugging Face", ["HN archive 2006–2026"], EXT, w=1.75)
    box(ax, 12.7, 7.95, "GitHub", ["code, runbook"], EXT, w=1.5)

    # ---------------- AWS: main chain
    box(ax, X["raw"], Y_CHAIN, "S3 raw/", ["monthly Parquet"], S3)
    box(ax, X["etl"], Y_CHAIN, "Spark ETL", ["HTML cleaning,", "root-story joins"], SPARK, w=1.55)
    box(ax, X["clean"], Y_CHAIN, "S3 clean/", ["by year / month"], S3)
    box(ax, X["samp"], Y_CHAIN, "Spark sample", ["stratified,", "with weights"], SPARK)
    box(ax, X["sample"], Y_CHAIN, "S3 sample/", ["≈ 11k / month"], S3)
    box(ax, X["score"], Y_CHAIN, "Spark scoring", ["1,000 / month,", "pandas UDF"], SPARK)
    box(ax, X["scored"], Y_CHAIN, "S3 scored/", ["score per text"], S3)
    names = ["raw", "etl", "clean", "samp", "sample", "score", "scored"]
    for a, b in zip(names[:-1], names[1:]):
        wa = 1.55 if a == "etl" else BW
        wb = 1.55 if b == "etl" else BW
        arrow(ax, (X[a] + wa / 2, Y_CHAIN), (X[b] - wb / 2, Y_CHAIN))

    # ---------------- AWS: second row
    box(ax, X["clean"], Y_AWS2, "Spark export", ["control years", "2019–2021"], SPARK)
    box(ax, X["samp"], Y_AWS2, "S3 testset/", ["150k texts", "+ parent text"], S3)
    box(ax, X["score"], Y_AWS2, "S3 models/", ["detector B"], S3)
    arrow(ax, (X["clean"], Y_CHAIN - BH / 2), (X["clean"], Y_AWS2 + BH / 2))
    arrow(ax, (X["clean"] + BW / 2, Y_AWS2), (X["samp"] - BW / 2, Y_AWS2))
    arrow(ax, (X["score"], Y_AWS2 + BH / 2), (X["score"], Y_CHAIN - BH / 2))

    # ---------------- external -> AWS, code
    arrow(ax, (X["raw"], 7.95 - BH / 2), (X["raw"], Y_CHAIN + BH / 2))
    ax.text(X["raw"] + 0.12, 7.28, "download on EC2, aws s3 sync", ha="left", va="center", fontsize=7.4,
            color=INK2, style="italic")
    arrow(ax, (12.7, 7.95 - BH / 2), (12.7, 7.0), "git pull", dx=0.12, dashed=True)
    arrow(ax, (12.7 + 0.75, 7.95), (13.75, 3.0), dashed=True, rad=-0.32)
    ax.text(14.12, 5.5, "git pull", ha="center", va="center", fontsize=7.4, color=INK2, style="italic", rotation=-90)

    # ---------------- local row
    box(ax, X["samp"], Y_LOCAL, "HN test set", ["generated with", "Qwen3, Phi-4; scored"], LOCAL, w=1.75, h=0.95)
    box(ax, X["sample"], Y_LOCAL, "RAID", ["training split"], EXT, w=1.3)
    box(ax, X["score"], Y_LOCAL, "Train & select", ["RoBERTa A / B / C", "on GPU"], LOCAL, w=1.6, h=0.95)
    box(ax, X["scored"], Y_LOCAL, "Analysis", ["calibrate, estimate,", "ITS, figures"], LOCAL, w=1.6, h=0.95)
    arrow(ax, (X["sample"] + 0.65, Y_LOCAL), (X["score"] - 0.8, Y_LOCAL))
    arrow(ax, (X["samp"], Y_AWS2 - BH / 2), (X["samp"], Y_LOCAL + 0.475), "copy via Drive", dx=0.12, dy=0.22)
    arrow(ax, (X["score"], Y_LOCAL + 0.475), (X["score"], Y_AWS2 - BH / 2), "aws s3 sync", dx=0.12, dy=0.22)
    arrow(ax, (X["scored"], Y_CHAIN - BH / 2), (X["scored"], Y_LOCAL + 0.475), "copy via Drive", dx=0.12, dy=-0.38)

    # ---------------- Google Drive (shared storage) under the local boxes
    x0, x1 = X["samp"] - 1.05, X["scored"] + 0.9
    ax.add_patch(FancyBboxPatch((x0, Y_DRIVE - 0.3), x1 - x0, 0.6, boxstyle="round,pad=0.02,rounding_size=0.07",
                                fc=FILL[LOCAL], ec=LOCAL, lw=1.3, zorder=3))
    ax.text((x0 + x1) / 2, Y_DRIVE, "Google Drive (shared storage): RAID, models, test set, scored copies, results",
            ha="center", va="center", fontsize=7.9, fontweight="bold", color=INK, zorder=4)
    for k in ("samp", "score", "scored"):
        arrow(ax, (X[k], Y_LOCAL - 0.475), (X[k], Y_DRIVE + 0.3), both=True)

    # ---------------- legend
    items = [(S3, "Amazon S3 (storage)"), (SPARK, "Spark job on EC2 (compute)"),
             (LOCAL, "local machine / Google Drive"), (EXT, "external source")]
    for i, (env, text) in enumerate(items):
        lx, ly = 0.55, 1.95 - i * 0.42
        ax.add_patch(FancyBboxPatch((lx, ly - 0.09), 0.3, 0.18, boxstyle="round,pad=0.01,rounding_size=0.03",
                                    fc=FILL[env], ec=env, lw=1.1))
        ax.text(lx + 0.42, ly, text, ha="left", va="center", fontsize=8, color=INK)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_png.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description="Figure 2: system architecture and data flow.")
    p.add_argument("--out", default=str(C.FIGURES_DIR / "fig2_architecture.png"))
    p.add_argument("--copy", action="store_true", help="also copy to report/figures/")
    args = p.parse_args()
    out = Path(args.out)
    draw(out)
    print(f"Written: {out}\n         {out.with_suffix('.pdf')}")
    if args.copy:
        dest = C.ROOT / "report" / "figures"
        dest.mkdir(parents=True, exist_ok=True)
        for f in (out, out.with_suffix(".pdf")):
            shutil.copy2(f, dest / f.name)
        print(f"Copied to {dest}")


if __name__ == "__main__":
    main()
