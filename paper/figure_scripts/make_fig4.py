"""Figure 4 of the CMoNet manuscript: leakage between duplicate structures (vector PDF).

(a, b) Pooled ROC-AUC of the test MOFs of the ungrouped splits without (a) and with (b) another structure of the
same MOF in the training or validation set, under the group-based and the ungrouped split; (b) also shows the
ROC-AUC obtained from the labels of the duplicates alone. (c) Change under the ungrouped split with the group
bootstrap 95% intervals of Table S18.
Inputs: data/leakage_material.json, data/leakage_delta_ci.csv (analysis/leakage_and_duplicates/leakage/fig4_delta_ci.csv),
data/leakage_lookup.csv (analysis/leakage_and_duplicates/leakage/lookup_vs_models.csv).
Run by paper/build.sh in the build folder paper/_build (this script in scripts/, its inputs in data/):
  python3 -I scripts/make_fig4.py [OUTDIR]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from figstyle import INK, GROUP, UNGROUP  # noqa: E402  (also sets fonts)

W, H = 6.5, 2.45
F_TIT, F_LAB, F_SMA = 7.5, 7, 6.5
MODELS = ["CMoNet (GCCA)", "PMTransformer", "CGCNN", "MOFormer"]
XLAB = ["CMoNet", "PMTrans-\nformer", "CGCNN", "MOFormer"]
GRID = "#E6E6E6"
NODUP = "#7F8C9A"


def axes_in(fig, x, y, w, h):
    """Axes at a position given in inches."""
    return fig.add_axes([x / W, y / H, w / W, h / H])


def style(ax):
    """Shared axis style of panels a and b."""
    ax.set_xlim(-0.6, 3.6)
    ax.set_xticks(range(4))
    ax.set_xticklabels(XLAB, fontsize=F_SMA, linespacing=1.0)
    ax.tick_params(axis="x", length=0, pad=3)
    ax.yaxis.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def dumbbell(ax, L, sub, dx=0.15):
    """ROC-AUC under the grouped and the ungrouped split of each model, joined by an arrow."""
    for k, m in enumerate(MODELS):
        g, u = L[m][sub]["group_based"], L[m][sub]["ungrouped"]
        if abs(u - g) > 0.02:
            ax.add_patch(FancyArrowPatch((k - dx, g), (k + dx, u), arrowstyle="-|>", mutation_scale=6, lw=0.9,
                                         color="#9AA3AD", shrinkA=3.4, shrinkB=3.6, zorder=2))
        else:
            ax.plot([k - dx, k + dx], [g, u], color="#9AA3AD", lw=0.9, zorder=2)
        ax.plot(k - dx, g, "o", ms=5.2, color=GROUP, mec="white", mew=0.6, zorder=3)
        ax.plot(k + dx, u, "s", ms=4.8, color=UNGROUP, mec="white", mew=0.6, zorder=4)


def draw():
    """Draw Figure 4."""
    L = json.load(open(ROOT / "data/leakage_material.json"))
    D = pd.read_csv(ROOT / "data/leakage_delta_ci.csv").set_index("model")
    C = {}
    for m in D.index:
        for s, x in (("without_duplicate", "a"), ("with_duplicate", "b")):
            C[(m, s)] = (D.loc[m, f"delta_{x}"], D.loc[m, f"delta_{x}_ci_lo"], D.loc[m, f"delta_{x}_ci_hi"])
    lk = pd.read_csv(ROOT / "data/leakage_lookup.csv").iloc[0]          # ROC-AUC from the labels of the duplicates alone
    LOOKUP = (lk.auc, lk.ci_lo, lk.ci_hi)
    fig = plt.figure(figsize=(W, H))
    y0, h = 0.50, 1.62
    a = axes_in(fig, 0.52, y0, 1.68, h)
    b = axes_in(fig, 2.26, y0, 1.68, h)
    c = axes_in(fig, 4.62, y0, 1.84, h)

    for ax, sub, title in ((a, "without_duplicate", "No duplicate in training"),
                           (b, "with_duplicate", "Duplicate in training")):
        style(ax)
        dumbbell(ax, L, sub)
        ax.set_ylim(0.70, 1.0)
        ax.set_yticks([0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00])
        ax.set_title(title, fontsize=F_TIT, color=INK, loc="left", pad=4)
    a.set_ylabel("ROC-AUC", fontsize=F_LAB)
    b.tick_params(axis="y", labelleft=False)
    b.spines["left"].set_color("#BFBFBF")
    # labels of the duplicates alone
    b.axhspan(LOOKUP[1], LOOKUP[2], color="#E9E3F3", lw=0, zorder=0.5)
    b.axhline(LOOKUP[0], color="#6A51A3", lw=0.8, ls=(0, (3, 2)), zorder=1)
    b.text(3.55, LOOKUP[2] + 0.004, "Labels of the\nduplicates alone", fontsize=F_SMA, color="#4B3780",
           ha="right", va="bottom", linespacing=1.0)
    # legend (boxed)
    a.plot([], [], "o", ms=5.2, color=GROUP, mec="white", mew=0.6, label="Group-based split")
    a.plot([], [], "s", ms=4.8, color=UNGROUP, mec="white", mew=0.6, label="Ungrouped split")
    a.legend(loc="upper right", fontsize=F_SMA, frameon=True, handletextpad=0.3, borderpad=0.4,
             edgecolor="#4D4D4D", framealpha=1.0, fancybox=False)

    # (c) change with bootstrap intervals
    style(c)
    c.axhline(0, color="#4D4D4D", lw=0.6, zorder=1)
    for k, m in enumerate(MODELS):
        for dx, sub, col, mk, fc in ((-0.14, "without_duplicate", NODUP, "o", "white"),
                                     (0.14, "with_duplicate", UNGROUP, "s", UNGROUP)):
            d, lo, hi = C[(m, sub)]
            c.plot([k + dx, k + dx], [lo, hi], color=col, lw=1.0, solid_capstyle="butt", zorder=2)
            c.plot(k + dx, d, mk, ms=4.6, color=col, mfc=fc, mec=col, mew=0.9, zorder=3)
    c.set_ylim(-0.04, 0.235)
    c.set_yticks([0.0, 0.05, 0.10, 0.15])
    c.set_yticklabels(["0", "0.05", "0.10", "0.15"])
    c.set_ylabel("Change in ROC-AUC\n(ungrouped $-$ group-based)", fontsize=F_LAB, linespacing=1.1)
    c.set_title("Change with 95% interval", fontsize=F_TIT, color=INK, loc="left", pad=4)
    c.plot([], [], "o", ms=4.6, color=NODUP, mfc="white", mec=NODUP, mew=0.9, label="No duplicate")
    c.plot([], [], "s", ms=4.6, color=UNGROUP, mec=UNGROUP, label="Duplicate")
    c.legend(loc="upper left", fontsize=F_SMA, frameon=True, handletextpad=0.3, borderpad=0.4,
             edgecolor="#4D4D4D", framealpha=1.0, fancybox=False)

    for x, lab in ((0.02, "a"), (2.21, "b"), (4.02, "c")):
        fig.text(x / W, (y0 + h + 0.30) / H, lab, fontsize=10, fontweight="bold", ha="left", va="top", color=INK)
    return fig


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig = draw()
    fig.savefig(out / "Figure4.pdf")
    fig.savefig(out / "Figure4.png", dpi=300)
    print("written", out / "Figure4.pdf")
