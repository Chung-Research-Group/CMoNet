"""Figure 1 of the CMoNet manuscript, vector PDF, 6.5 in wide.

(a) Distribution of log10 KH over the 2,674 structures, colored by class (as before).
(b) Agreement between duplicate structures of the same MOF: log10 KH of each structure in a group with more than one
    structure against the mean log10 KH of the other structures of its group. Points in the shaded quadrants fall in
    the other class than the mean of the other structures.
(c, d) UMAP of the six geometric descriptors colored by class and by fold (moved from Figure S5).
Inputs: data/dataset/fig_data_slim.csv, data/groups.csv, data/umap_coordinates.csv.
Run by paper/build.sh in the build folder paper/_build (this script in scripts/, its inputs in data/):
  python3 -I scripts/make_fig1.py [OUTDIR]
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
os.chdir(ROOT)
from figstyle import *  # noqa: E402,F401,F403
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

S5 = 6.5
H = 4.45
FOLD = ["#E69F00", "#56B4E9", "#009E73", "#CC79A7", "#0072B2"]


def data():
    """Structures with log10 K_H and the mean log10 K_H of the other structures of their duplicate group."""
    d = pd.read_csv("data/dataset/fig_data_slim.csv")
    a = pd.read_csv("data/groups.csv", usecols=["coreid", "group_id"])
    d["logkh"] = np.log10(d["K_H(mmol/g) Pa)"])
    m = a.merge(d[["coreid", "logkh", "KH_Label"]], on="coreid", validate="one_to_one")
    g = m.groupby("group_id")
    m["n"] = g.logkh.transform("size")
    m["loo"] = (g.logkh.transform("sum") - m.logkh) / (m.n - 1)
    return d, m[m.n > 1].copy()


def figure1(out):
    """Draw Figure 1."""
    d, md = data()
    u = pd.read_csv("data/umap_coordinates.csv")
    fig = plt.figure(figsize=(W2, H))

    # (a) distribution of log10 KH
    ax = axes_in(fig, 0.50, 2.62, 3.25, 1.55)
    step = 0.25
    lo = -3 - np.ceil((-3 - d.logkh.min()) / step) * step
    hi = -3 + np.ceil((d.logkh.max() + 3) / step) * step
    bins = np.arange(lo, hi + step / 2, step)
    ax.axvspan(-3.5, -2.5, color="#EBEBEB", zorder=0, lw=0)
    for lab, col, name in ((0, PHOBIC, "Hydrophobic"), (1, PHILIC, "Hydrophilic")):
        v = d.loc[d.KH_Label == lab, "logkh"]
        ax.hist(v, bins=bins, color=col, edgecolor="white", linewidth=0.3, zorder=2, label=f"{name}, {len(v):,}")
    ax.axvline(-3, color=INK, ls=(0, (3, 2)), lw=0.8, zorder=3)
    ax.set_ylim(0, np.histogram(d.logkh, bins=bins)[0].max() * 1.16)
    ax.set_xlim(bins[0], bins[-1])
    ax.set_xlabel("log$_{10}$ $K_\\mathrm{H}$ (mmol g$^{-1}$ Pa$^{-1}$)")
    ax.set_ylabel("Structures")
    ax.legend(loc="upper right", handlelength=0.9, handleheight=0.7, title="Class, structures", title_fontsize=6.5,
              alignment="left", frameon=True, edgecolor="#4D4D4D", fancybox=False, framealpha=1.0)

    # (b) agreement between duplicate structures
    bx = axes_in(fig, 4.55, 2.62, 1.55, 1.55)
    L = (-8.6, 4.6)
    bx.fill_between([L[0], -3], -3, L[1], color="#F6DCD5", lw=0, zorder=0)
    bx.fill_between([-3, L[1]], L[0], -3, color="#F6DCD5", lw=0, zorder=0)
    bx.plot(L, L, color="#9E9E9E", lw=0.6, ls=(0, (2, 2)), zorder=1)
    bx.axhline(-3, color=INK, lw=0.6, ls=(0, (3, 2)), zorder=1)
    bx.axvline(-3, color=INK, lw=0.6, ls=(0, (3, 2)), zorder=1)
    other = (md.loo >= -3).astype(int)
    same = other == md.KH_Label
    bx.scatter(md.loc[same, "loo"], md.loc[same, "logkh"], s=5, color="#7F7F7F", edgecolor="none", alpha=0.6, zorder=2)
    bx.scatter(md.loc[~same, "loo"], md.loc[~same, "logkh"], s=7, color=MIXED, edgecolor="none", zorder=3)
    auc = roc_auc_score(md.KH_Label, md.loo)
    bx.set_xlim(*L); bx.set_ylim(*L); bx.set_aspect("equal")
    ticks = [-8, -4, 0, 4]
    bx.set_xticks(ticks); bx.set_yticks(ticks)
    bx.set_xlabel("Mean of the other structures")
    bx.set_ylabel("log$_{10}$ $K_\\mathrm{H}$ of structure")
    bx.text(L[0] + 0.3, L[1] - 0.3, "Other class", fontsize=S5, color=MIXED, ha="left", va="top")
    bx.text(L[1] - 0.3, L[0] + 0.3, "Other class", fontsize=S5, color=MIXED, ha="right", va="bottom")
    n, k = len(md), int((~same).sum())
    stats = dict(n=n, groups=md.group_id.nunique(), other=k, same_frac=float(same.mean()), auc=float(auc))

    # (c, d) UMAP of the geometric descriptors
    cx = axes_in(fig, 0.50, 0.22, 2.75, 1.78)
    dx = axes_in(fig, 3.65, 0.22, 2.75, 1.78)
    for lab, col in ((0, PHOBIC), (1, PHILIC)):
        v = u[u.KH_Label == lab]
        cx.scatter(v.umap1, v.umap2, s=2.2, color=col, edgecolor="none", alpha=0.75, rasterized=False, zorder=2 + lab)
    order = np.random.default_rng(0).permutation(len(u))
    uu = u.iloc[order]
    folds = sorted(u.fold.unique())
    dx.scatter(uu.umap1, uu.umap2, s=2.2, c=[FOLD[folds.index(f)] for f in uu.fold], edgecolor="none", alpha=0.8)
    for a_ in (cx, dx):
        a_.set_xticks([]); a_.set_yticks([])
        for sp in ("top", "right"):
            a_.spines[sp].set_visible(True)
        a_.set_xlabel("UMAP 1", labelpad=2); a_.set_ylabel("UMAP 2", labelpad=2)
    hc = [Line2D([], [], marker="o", ls="", ms=3.5, color=c, label=t) for c, t in ((PHOBIC, "Hydrophobic"), (PHILIC, "Hydrophilic"))]
    cx.legend(handles=hc, loc="lower left", fontsize=S5, handletextpad=0.2, borderpad=0.35, frameon=True,
              edgecolor="#4D4D4D", fancybox=False, framealpha=1.0)
    hf = [Line2D([], [], marker="o", ls="", ms=3.5, color=FOLD[i], label=f"Fold {i + 1}") for i in range(5)]
    dx.legend(handles=hf, loc="lower left", fontsize=S5, handletextpad=0.2, borderpad=0.35, labelspacing=0.2,
              frameon=True, edgecolor="#4D4D4D", fancybox=False, framealpha=1.0)

    letter_at(fig, 0.02, H - 0.03, "a"); letter_at(fig, 4.05, H - 0.03, "b")
    letter_at(fig, 0.02, 2.13, "c"); letter_at(fig, 3.30, 2.13, "d")
    fig.savefig(Path(out) / "Figure1.pdf")
    fig.savefig(Path(out) / "Figure1.png", dpi=300)
    return fig, stats


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "figures"
    out.mkdir(parents=True, exist_ok=True)
    f, s = figure1(out)
    print(s)
