"""
fig_method_overview.py   (report, Figure 3)
======================
Draw the method overview diagram of the report (Section 4.1): RAID -> detector -> calibration on the HN test set
-> scoring of the HN sample on Spark -> corrected monthly share and change-point test.

Owner : TV5
Runs on: local (matplotlib only, no data needed, < 5 seconds)

Output: outputs/figures/fig3_method_overview.png (dpi 300) and .pdf (vector, sharp in Word when inserted as picture);
        with --copy also report/figures/

Usage (repo root, VS Code terminal, .venv active):
  python scripts/analysis/fig_method_overview.py
  python scripts/analysis/fig_method_overview.py --copy
"""

import argparse
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch   # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as C                                               # noqa: E402

# same palette as plots.py: blue = local GPU machines, orange = AWS (S3 + EC2 Spark)
LOCAL, AWS = "#257de0", "#f47230"
INK, INK2, LINE = "#191919", "#666666", "#8a8a8a"
FILL = {LOCAL: "#eaf2fc", AWS: "#fdeee6"}

# main stages: (x centre, title, body lines, environment)
STAGES = [
    (1.15, "1  Train & select", ["RoBERTa-base fine-tuned", "on RAID: runs A, B, C", "+ zero-shot baselines", "→ run B selected"], LOCAL),
    (3.65, "2  Calibrate", ["threshold: FPR = 1 %", "on the calibration half;", "TPR and FPR measured", "on the holdout half"], LOCAL),
    (6.15, "3  Score", ["1,000 texts per month,", "Jan 2019 – Dec 2025;", "pandas UDF on Spark", r"→ raw flagged share $q_t$"], AWS),
    (8.65, "4  Estimate", ["corrected share", r"$p_t = (q_t - \mathrm{FPR})\,/\,(\mathrm{TPR} - \mathrm{FPR})$", "95 % bootstrap intervals;", "change-point test (Dec 2022)"], LOCAL),
]
# data inputs below the stages: (x centre, title, body lines, environment, stage index it feeds)
INPUTS = [
    (1.15, "RAID training split", ["6 domains, no attack,", "human : AI = 1 : 3"], LOCAL, 0),
    (3.65, "HN test set", ["5,000 human (2019–2021)", "4,797 AI (Qwen3, Phi-4)"], LOCAL, 1),
    (6.15, "HN sample on S3", ["archive → ETL → clean", "→ stratified sample"], AWS, 2),
]
W, H = 2.2, 1.55          # stage box size
IW, IH = 2.2, 0.95        # input box size
Y_STAGE, Y_INPUT = 2.55, 0.55


def box(ax, x, y, w, h, title, lines, env, title_size=10.5, body_size=8.4, bold=True):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=FILL[env], ec=env, lw=1.4, zorder=2))
    top = y + h / 2 - 0.2
    ax.text(x, top, title, ha="center", va="center", fontsize=title_size, color=INK,
            fontweight="bold" if bold else "normal", zorder=3)
    step = (h - 0.42) / max(len(lines), 1)
    for i, line in enumerate(lines):
        ax.text(x, top - 0.3 - i * step, line, ha="center", va="center", fontsize=body_size, color=INK, zorder=3)


def arrow(ax, start, end, rad=0.0, label=None, label_xy=None, color=LINE):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=13, lw=1.3, color=color,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2, zorder=1))
    if label:
        ax.text(*label_xy, label, ha="center", va="center", fontsize=8.4, color=INK2, style="italic",
                bbox=dict(fc="white", ec="none", pad=1.5), zorder=3)


def draw(out_png: Path):
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})   # $p_t$: real subscripts
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    ax.set_xlim(-0.05, 9.85)
    ax.set_ylim(-0.25, 4.35)
    ax.axis("off")

    for x, title, lines, env in STAGES:
        box(ax, x, Y_STAGE, W, H, title, lines, env)
    for x, title, lines, env, _ in INPUTS:
        box(ax, x, Y_INPUT, IW, IH, title, lines, env, title_size=9.4, body_size=8.2)

    # stage -> stage
    for (x1, *_), (x2, *_) in zip(STAGES[:-1], STAGES[1:]):
        arrow(ax, (x1 + W / 2, Y_STAGE), (x2 - W / 2, Y_STAGE))
    # input -> stage
    for x, *_ in INPUTS:
        arrow(ax, (x, Y_INPUT + IH / 2), (x, Y_STAGE - H / 2))
    # calibration numbers go straight to the estimate
    s2, s4 = STAGES[1][0], STAGES[3][0]
    arrow(ax, (s2 + 0.35, Y_STAGE + H / 2), (s4 - 0.35, Y_STAGE + H / 2), rad=-0.28,
          label="TPR, FPR (with bootstrap replicates)", label_xy=((s2 + s4) / 2, Y_STAGE + H / 2 + 0.66))

    # legend: environment colours (under stage 4, where there is no input box)
    for i, (env, text) in enumerate([(LOCAL, "local machines with NVIDIA GPU"),
                                     (AWS, "AWS: S3 + Spark cluster on EC2")]):
        x0, y0 = STAGES[3][0] - IW / 2 + 0.05, Y_INPUT + 0.22 - i * 0.42
        ax.add_patch(FancyBboxPatch((x0, y0 - 0.09), 0.28, 0.18, boxstyle="round,pad=0.01,rounding_size=0.03",
                                    fc=FILL[env], ec=env, lw=1.2))
        ax.text(x0 + 0.4, y0, text, ha="left", va="center", fontsize=8.4, color=INK)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_png.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description="Figure 3: method overview diagram.")
    p.add_argument("--out", default=str(C.FIGURES_DIR / "fig3_method_overview.png"))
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
