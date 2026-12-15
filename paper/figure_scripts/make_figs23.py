"""Figures 2 and 3 of the CMoNet manuscript, vector PDF, 6.5 in wide.

Figure 2: (a) test ROC-AUC of the three pooling strategies and the benchmark models (as before);
          (b) pre-filter trade-off: share of test MOFs discarded against the share of hydrophobic MOFs kept,
              with the threshold swept over the test predictions (data/prefilter_curves_both.csv, computed from the
              per-run test predictions aggregated to evaluation units).
Figure 3: (a) ROC-AUC of CMoNet (GCCA) and its ablation variants with their inputs (as before);
          (b) the two routes of the charge information: graph without or with charges, with or without the grid
              (data/charge_routes_split_auc.csv, split averages of grouped_cv_per_run.csv).
Run by paper/build.sh in the build folder paper/_build (this script in scripts/, its inputs in data/):
  python3 -I scripts/make_figs23.py [OUTDIR]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import os
os.chdir(ROOT)
import fig_helpers as mm  # noqa: E402  (helpers, data, style)
from figstyle import *  # noqa: E402,F401,F403
import matplotlib.pyplot as plt  # noqa: E402

S5 = 6.5   # small text (pt)
OPS = [(0.944, 0.207, "95%"), (0.897, 0.292, "90%")]   # validation-chosen thresholds, Table S20 (recall, share)


def prefilter_panel(bx, M, keep, philic, ops=()):
    """Share of test MOFs discarded against the share of sought MOFs kept, per model."""
    r = np.linspace(0.80, 1.00, 201)
    fk = philic if keep == "hydrophobic" else 1 - philic          # share of the class to discard entirely
    perfect = (fk + (1 - r) * (1 - fk)) * 100
    bx.plot(r * 100, perfect, color="#9E9E9E", lw=0.8, ls=(0, (1, 1.5)), zorder=1)
    xr = 92.5
    yr = (fk + (1 - xr / 100) * (1 - fk)) * 100
    bx.text(xr, yr + 1.8, "Perfect ranking", fontsize=S5, color="#6E6E6E", ha="center", va="bottom")
    styles = [("CMoNet (GCCA)", "CMoNet", CMONET, "-", 1.5), ("PMTransformer", "PMTransformer", "#4D4D4D", "-", 1.0),
              ("CGCNN", "CGCNN", "#4D4D4D", (0, (4, 1.5)), 1.0), ("Descriptor RF", "Descriptor RF", "#9E9E9E", "-", 1.0)]
    G = M[M.keep == keep]
    for m, lab, col, ls, lw in styles:
        g = G[G.model == m].sort_values("recall")
        bx.plot(g.recall * 100, g["mean"] * 100, color=col, ls=ls, lw=lw, label=lab,
                zorder=3 if m.startswith("CMoNet") else 2)
        if m.startswith("CMoNet"):
            bx.fill_between(g.recall * 100, (g["mean"] - g["std"]) * 100, (g["mean"] + g["std"]) * 100,
                            color=CMONET, alpha=0.15, lw=0, zorder=1)
    for rr, sh in ops:
        bx.plot(rr * 100, sh * 100, "D", ms=4.2, mfc="white", mec=CMONET, mew=1.0, zorder=5)
    bx.set_xlim(80, 100); bx.set_xticks([80, 85, 90, 95, 100])
    bx.yaxis.grid(True, color=GRID, lw=0.5); bx.xaxis.grid(True, color=GRID, lw=0.5); bx.set_axisbelow(True)


def figure2(out):
    """Draw Figure 2."""
    com = pd.read_csv("data/common_set_auc.csv").groupby(["model", "fold"]).roc_auc.mean()
    H = 4.55
    fig = plt.figure(figsize=(W2, H))
    ax = axes_in(fig, 0.55, 2.80, 5.85, 1.55)
    for k, (key, lab) in enumerate(mm.BENCH):
        v = mm.sv(key)
        col = CMONET if key in ("Mean", "Gate", "GCCA") else "#4D4D4D"
        mm.dot_mean_sd(ax, k, v, col, seed=k)
        if key != "GCCA":
            a_, b_ = ((com.loc["CMoNet (GCCA)"].values, com.loc["MOFormer"].values) if key == "MOFormer"
                      else (mm.sv("GCCA"), v))
            _, mean, lo, hi, p = mm.nb_test(a_, b_)
            ax.text(k + 0.11, 0.912, mm.ptxt(p), ha="center", va="bottom", fontsize=S5, color=INK)
    ax.text(0.11, 0.912, "ref.", ha="center", va="bottom", fontsize=S5, color=INK)
    ax.set_xticks(np.arange(len(mm.BENCH)) + 0.11)
    ax.set_xticklabels([l.replace("\n", " ") if "PMTrans" not in l else "PMTransformer" for _, l in mm.BENCH], fontsize=S5)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.5, len(mm.BENCH) - 0.3)
    ax.set_ylim(0.68, 0.93); ax.set_yticks([0.70, 0.75, 0.80, 0.85, 0.90])
    ax.set_ylabel("ROC-AUC")
    ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)

    M = pd.read_csv("data/prefilter_curves_both.csv")
    philic = 0.346
    bx = axes_in(fig, 0.55, 0.45, 2.55, 1.75)
    prefilter_panel(bx, M, "hydrophobic", philic, [(r, sh) for r, sh, _ in OPS])
    bx.set_ylim(0, 52); bx.set_yticks([0, 10, 20, 30, 40, 50])
    bx.set_xlabel("Hydrophobic MOFs kept (%)"); bx.set_ylabel("Test MOFs discarded (%)")
    bx.set_title("Gas separation under humid conditions", fontsize=7, loc="left", pad=3)
    bx.plot([], [], "D", ms=4.2, mfc="white", mec=CMONET, mew=1.0, label="Validation threshold")
    bx.legend(loc="lower left", fontsize=S5, frameon=True, handlelength=1.6, borderpad=0.35, labelspacing=0.25,
              edgecolor="#4D4D4D", framealpha=1.0, fancybox=False)
    cx = axes_in(fig, 3.85, 0.45, 2.55, 1.75)
    prefilter_panel(cx, M, "hydrophilic", philic)
    cx.set_ylim(0, 80); cx.set_yticks([0, 20, 40, 60, 80])
    cx.set_xlabel("Hydrophilic MOFs kept (%)"); cx.set_ylabel("Test MOFs discarded (%)")
    cx.set_title("Water harvesting", fontsize=7, loc="left", pad=3)
    letter_at(fig, 0.02, H - 0.03, "a"); letter_at(fig, 0.02, 2.38, "b"); letter_at(fig, 3.32, 2.38, "c")
    fig.savefig(out / "Figure2.pdf")
    fig.savefig(out / "Figure2.png", dpi=300)
    return fig


def figure3(out):
    """Draw Figure 3."""
    fig = plt.figure(figsize=(W2, 3.05))
    ax = axes_in(fig, 0.95, 1.08, 3.55, 1.80)
    mx = axes_in(fig, 0.95, 0.12, 3.55, 0.62)
    ABL = mm.ABL
    n = len(ABL)
    full = mm.sv("GCCA").mean()
    ax.axhline(full, color=CMONET, lw=0.6, ls=(0, (3, 2)), zorder=1)
    for k, (key, lab, _) in enumerate(ABL):
        mm.dot_mean_sd(ax, k, mm.sv(key), CMONET if k == 0 else "#4D4D4D", seed=20 + k, ms=4.0, jw=0.08)
    for a_, b_, y in ((0, 3, 0.915), (0, 6, 0.950)):
        _, mean, lo, hi, p = mm.nb_test(mm.sv(ABL[a_][0]), mm.sv(ABL[b_][0]))
        mm.bracket(ax, a_ + 0.11, b_ + 0.11, y, f"Δ = {mean:.3f}, {mm.ptxt(p)}")
    ax.set_xlim(-0.5, n - 0.3)
    ax.set_xticks(np.arange(n) + 0.11); ax.set_xticklabels([l for _, l, _ in ABL], fontsize=S5)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0.70, 0.975); ax.set_yticks([0.70, 0.75, 0.80, 0.85, 0.90, 0.95])
    ax.set_ylabel("ROC-AUC")
    ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    names = ["Graph", "Charge", "Grid", "Volume"]
    for r_, nm in enumerate(names):
        for k, (_, _, inc) in enumerate(ABL):
            on = inc[r_]
            mx.plot(k + 0.11, r_, "o", ms=4.2, color=INK if on else "white", mec=INK if on else "#9E9E9E", mew=0.7)
    mx.set_xlim(-0.5, n - 0.3); mx.set_ylim(3.5, -0.5)
    mx.set_yticks(range(4)); mx.set_yticklabels(names, fontsize=S5)
    mx.set_xticks([]); mx.tick_params(axis="y", length=0)
    for sname in ("left", "bottom"):
        mx.spines[sname].set_visible(False)
    mx.text(-0.62, -1.05, "Inputs", ha="right", va="center", fontsize=7, fontweight="bold")

    # (b) two routes of the charge information
    SA = pd.read_csv("data/charge_routes_split_auc.csv", index_col=0)
    bx = axes_in(fig, 5.05, 1.08, 1.35, 1.80)
    series = [("Graph only w/o charge", "w/o charge", "No charges in graph", "#4D4D4D", "o"),
              ("Graph only", "GCCA", "Charges in graph", CMONET, "s")]
    for j, (m0, m1, lab, col, mk) in enumerate(series):
        dx = -0.06 if j == 0 else 0.06
        y0, y1 = SA[m0].values, SA[m1].values
        for v0, v1 in zip(y0, y1):
            bx.plot([0 + dx, 1 + dx], [v0, v1], color=col, lw=0.4, alpha=0.30, zorder=1)
        bx.errorbar([0 + dx, 1 + dx], [y0.mean(), y1.mean()], yerr=[y0.std(ddof=1), y1.std(ddof=1)], fmt=mk + "-",
                    color=col, ms=4.4, lw=1.3, elinewidth=0.9, capsize=2.0, label=lab, zorder=3)
    def eff(a, b):
        """Mean difference and p-value of two models (corrected t-test)."""
        _, mean, lo, hi, p = mm.nb_test(SA[a].values, SA[b].values)
        return mean, p
    g_nc, p_nc = eff("w/o charge", "Graph only w/o charge")
    g_c, p_c = eff("GCCA", "Graph only")
    c0, pc0 = eff("Graph only", "Graph only w/o charge")
    c1, pc1 = eff("GCCA", "w/o charge")
    sgn = lambda v: ("+" if v >= 0 else "\u2212") + f"{abs(v):.3f}"
    rows = [(0.64, "Grid effect", None, INK, "bold"),
            (0.54, "graph w/o charges", f"{sgn(g_nc)} ({mm.ptxt(p_nc)})", "#4D4D4D", "normal"),
            (0.44, "graph with charges", f"{sgn(g_c)} ({mm.ptxt(p_c)})", CMONET, "normal"),
            (0.31, "Charge effect", None, INK, "bold"),
            (0.21, "without grid", f"{sgn(c0)} ({mm.ptxt(pc0)})", INK, "normal"),
            (0.11, "with grid", f"{sgn(c1)} ({mm.ptxt(pc1)})", INK, "normal")]
    for y, lab, val, col, fw in rows:
        fig.text((4.68 if val is None else 4.76) / W2, y / 3.05, lab, fontsize=S5, color=col, fontweight=fw,
                 ha="left", va="center")
        if val is not None:
            fig.text(5.58 / W2, y / 3.05, val, fontsize=S5, color=col, ha="left", va="center")
    bx.set_xlim(-0.75, 1.75); bx.set_xticks([0, 1]); bx.set_xticklabels(["Without\ngrid", "With\ngrid"], fontsize=S5)
    bx.tick_params(axis="x", length=0)
    bx.set_ylim(0.785, 0.92); bx.set_yticks([0.80, 0.84, 0.88, 0.92])
    bx.set_ylabel("ROC-AUC")
    bx.yaxis.grid(True, color=GRID, lw=0.5); bx.set_axisbelow(True)
    bx.legend(loc="lower right", fontsize=S5, frameon=True, handlelength=1.4, borderpad=0.35,
              edgecolor="#4D4D4D", framealpha=1.0, fancybox=False)
    letter_at(fig, 0.02, 3.03, "a"); letter_at(fig, 4.55, 3.03, "b")
    fig.savefig(out / "Figure3.pdf")
    fig.savefig(out / "Figure3.png", dpi=300)
    print("effects: grid (no charges) %+.3f p=%.3f | grid (charges) %+.3f p=%.3f | charges (no grid) %+.3f p=%.3f | "
          "charges (grid) %+.3f p=%.3f" % (g_nc, p_nc, g_c, p_c, c0, pc0, c1, pc1))
    return fig


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "figures"
    out.mkdir(parents=True, exist_ok=True)
    plt.close(figure2(out)); plt.close(figure3(out))
    print("written", out)
