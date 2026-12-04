"""Main-text Figures 1-4 of the CMoNet manuscript (layout in inches, final size, 6.5 in wide).

Inputs, all from Dropbox MEFNet_classifier/Code_and_Data:
  data/dataset/fig_data_slim.csv          dataset/fig_data_slim.csv (K_H, labels, descriptors)
  data/splits/split_assignment_new.csv    splits/split_assignment_new.csv (duplicate groups)
  data/nested_per_run.csv                 results/analysis/nested_per_run.csv (group-based CV, 13 models x 5 splits x 3 seeds)
  data/common_set_auc.csv                 results/analysis/aggregate_cv/cv_common_runs.csv (CMoNet and MOFormer, 1,386 common MOFs)
  data/pred_hydrophilic_fraction.csv      results/analysis/nested_pred_hydrophilic_fraction.csv
  data/leakage_pooled_auc.csv             results/analysis/split34_paired.csv (material level, ROC-AUC rows)
  data/leakage_material.json              results/analysis/leakage_material.json
Run from figbuild/:  python3 -I scripts/make_main.py
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, "scripts")
from figstyle import *  # noqa: E402,F401,F403
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

R_TEST_TRAIN = 0.2 / 0.7
T975 = stats.t.ppf(0.975, 4)
SPLIT = pd.read_csv("data/nested_per_run.csv").groupby(["model", "fold"])[["auc", "acc", "f1w"]].mean()
XL = (-0.07, 0.20)                                   # shared x range of the forest plots (Figs 2a, 3)
XT = [-0.05, 0, 0.05, 0.10, 0.15, 0.20]


def sv(model, metric="auc"):
    return SPLIT.loc[model, metric].values


def nb_test(a, b):
    d = np.asarray(a) - np.asarray(b)
    se = np.sqrt((1 / 5 + R_TEST_TRAIN) * d.var(ddof=1))
    p = 2 * stats.t.sf(abs(d.mean() / se), 4)
    return d, d.mean(), d.mean() - T975 * se, d.mean() + T975 * se, p


def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}" if p < 0.01 else f"{p:.2f}"


def rows(ax, n, labels=None, fs=7):
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_yticks(range(n))
    ax.set_yticklabels(labels if labels is not None else [], fontsize=fs)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.spines["left"].set_visible(False)
    for k in range(n):
        ax.axhline(k, color=GRID, lw=0.5, zorder=0)


def jit(n, s=0.12, seed=0):
    return np.random.default_rng(seed).uniform(-s, s, n)


def forest_row(ax, k, dvals, mean, lo, hi, color=INK, seed=0):
    ax.scatter(dvals, k + jit(len(dvals), seed=seed), s=8, facecolor="white", edgecolor="#9E9E9E",
               lw=0.55, zorder=2)
    ax.plot([lo, hi], [k, k], color=color, lw=1.1, zorder=3, solid_capstyle="butt")
    ax.plot(mean, k, marker="D", ms=3.8, color=color, zorder=4)


def stat_cols(ax, k, wins, p, x0=1.02):
    tr = ax.get_yaxis_transform()
    ax.text(x0, k, f"{wins}/5", transform=tr, va="center", ha="left", fontsize=6.8, color=INK)
    ax.text(x0 + 0.13, k, fmt_p(p), transform=tr, va="center", ha="left", fontsize=6.8, color=INK)


def stat_header(ax, x0=1.02):
    tr = ax.transAxes
    ax.text(x0, 1.0, "splits", transform=tr, va="bottom", ha="left", fontsize=6.5, color=MUTED)
    ax.text(x0 + 0.13, 1.0, "p", transform=tr, va="bottom", ha="left", fontsize=6.5, color=MUTED)


def zero_line(ax):
    ax.axvline(0, color=INK, lw=0.6, zorder=1)
    ax.set_xlim(*XL)
    ax.set_xticks(XT)
    ax.set_xticklabels(["−0.05", "0", "0.05", "0.10", "0.15", "0.20"])


# ---------------------------------------------------------------- Figure 1
def figure1():
    d = pd.read_csv("data/dataset/fig_data_slim.csv")
    a = pd.read_csv("data/splits/split_assignment_new.csv", usecols=["coreid", "group_id"])
    d["logkh"] = np.log10(d["K_H(mmol/g) Pa)"])
    fig = plt.figure(figsize=(W2, 2.35))
    ax_a = axes_in(fig, 0.50, 0.42, 3.30, 1.70)
    ax_b = axes_in(fig, 4.45, 0.42, 1.98, 1.70)

    step = 0.25
    lo = -3 - np.ceil((-3 - d.logkh.min()) / step) * step
    hi = -3 + np.ceil((d.logkh.max() + 3) / step) * step
    bins = np.arange(lo, hi + step / 2, step)
    near = int((d.logkh.sub(-3).abs() <= 0.5).sum())
    ax_a.axvspan(-3.5, -2.5, color="#EBEBEB", zorder=0, lw=0)
    for lab, col, name in ((0, PHOBIC, "Hydrophobic"), (1, PHILIC, "Hydrophilic")):
        v = d.loc[d.KH_Label == lab, "logkh"]
        ax_a.hist(v, bins=bins, color=col, edgecolor="white", linewidth=0.3, zorder=2,
                  label=f"{name}, {len(v):,}")
    ax_a.axvline(-3, color=INK, ls=(0, (3, 2)), lw=0.8, zorder=3)
    top = np.histogram(d.logkh, bins=bins)[0].max()
    ax_a.set_ylim(0, top * 1.16)
    pass
    ax_a.set_xlim(bins[0], bins[-1])
    ax_a.set_xlabel("log$_{10}$ $K_\\mathrm{H}$ (mmol g$^{-1}$ Pa$^{-1}$)")
    ax_a.set_ylabel("Structures")
    ax_a.legend(loc="upper right", handlelength=0.9, handleheight=0.7, title="Class, structures",
                title_fontsize=6.5, alignment="left")

    m = a.merge(d[["coreid", "logkh", "KH_Label"]], on="coreid", validate="one_to_one")
    g = m.groupby("group_id").agg(size=("logkh", "size"), lo=("logkh", "min"), hi=("logkh", "max"),
                                  n1=("KH_Label", "sum"))
    g["n0"] = g["size"] - g["n1"]
    multi = g[g["size"] > 1].copy()
    multi["spread"] = multi.hi - multi.lo
    multi["x"] = multi["size"] * np.exp(np.random.default_rng(3).uniform(-0.08, 0.08, len(multi)))
    single = multi[(multi.n0 == 0) | (multi.n1 == 0)]
    mixed = multi[(multi.n0 > 0) & (multi.n1 > 0)]
    tie = mixed[mixed.n0 == mixed.n1]
    maj = mixed[mixed.n0 != mixed.n1]
    ax_b.scatter(single.x, single.spread, s=6, color=DOT, edgecolor="none", zorder=2,
                 label=f"One class ({len(single)})")
    ax_b.scatter(maj.x, maj.spread, s=11, color=MIXED, edgecolor="white", linewidth=0.3, zorder=3,
                 label=f"Both classes ({len(maj)})")
    ax_b.scatter(tie.x, tie.spread, s=11, facecolor="white", edgecolor=MIXED, linewidth=0.8, zorder=3,
                 label=f"Both classes, tie ({len(tie)})")
    ax_b.axhline(1, color="#BDBDBD", lw=0.5, ls=(0, (2, 2)), zorder=1)
    ax_b.set_xscale("log")
    ax_b.set_xticks([2, 5, 10, 20, 50]); ax_b.set_xticklabels(["2", "5", "10", "20", "50"])
    ax_b.minorticks_off()
    ax_b.set_xlim(1.7, 60); ax_b.set_ylim(-0.15, 6.0)
    ax_b.set_xlabel("Structures in group")
    ax_b.set_ylabel("Range of log$_{10}$ $K_\\mathrm{H}$ in group")
    ax_b.legend(loc="upper left", handletextpad=0.1, title=f"{len(multi)} groups with ≥2 structures",
                title_fontsize=6.5, alignment="left", borderaxespad=0.1)
    letter_at(fig, 0.02, 2.33, "a")
    letter_at(fig, 3.98, 2.33, "b")
    save(fig, "Figure1")
    return dict(near=near, multi=len(multi), single_label=len(single), mixed=len(mixed), tie=len(tie),
                max_spread=round(multi.spread.max(), 2))




# ---------------------------------------------------------------- shared helpers (conventional dot plots)
def dot_mean_sd(ax, x, vals, color, seed=0, ms=4.6, jw=0.10, marker="o", open_pts=True):
    jx = x + np.random.default_rng(seed).uniform(-jw, jw, len(vals))
    ax.scatter(jx, vals, s=10, facecolor="white" if open_pts else color, edgecolor=color, lw=0.6,
               zorder=2, alpha=0.9)
    ax.errorbar(x + 0.22, vals.mean(), yerr=vals.std(ddof=1), fmt=marker, ms=ms, color=color, mec=color,
                elinewidth=0.9, capsize=2.2, capthick=0.9, zorder=3)


def bracket(ax, x1, x2, y, text, h=0.006):
    ax.plot([x1, x1, x2, x2], [y - h, y, y, y - h], color=INK, lw=0.6)
    ax.text((x1 + x2) / 2, y + 0.002, text, ha="center", va="bottom", fontsize=6.5, color=INK)


def ptxt(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}" if p < 0.01 else f"p = {p:.2f}"


# ---------------------------------------------------------------- Figure 2
BENCH = [("GCCA", "CMoNet\n(GCCA)"), ("Mean", "CMoNet\n(Mean)"), ("Gate", "CMoNet\n(Gate)"),   # instruction 28: GCCA = main model (reference)
         ("PMT", "PMTrans-\nformer"), ("CGCNN", "CGCNN"), ("MOFormer", "MOFormer$^{a}$")]
CCNAME = {"Mean": "CMoNet (Mean)", "Gate": "CMoNet (Gate)", "GCCA": "CMoNet (GCCA)", "PMT": "PMTransformer",
          "CGCNN": "CGCNN", "MOFormer": "MOFormer"}


def figure2():
    com = pd.read_csv("data/common_set_auc.csv").groupby(["model", "fold"]).roc_auc.mean()
    cc = pd.read_csv("data/confusion_counts.csv").set_index("model")
    fig = plt.figure(figsize=(W2, 2.45))
    ax = axes_in(fig, 0.55, 0.50, 3.05, 1.75)
    out = {}
    for k, (key, lab) in enumerate(BENCH):
        v = sv(key)
        col = CMONET if key in ("Mean", "Gate", "GCCA") else "#4D4D4D"
        dot_mean_sd(ax, k, v, col, seed=k)
        if key != "GCCA":
            a_, b_ = ((com.loc["CMoNet (GCCA)"].values, com.loc["MOFormer"].values) if key == "MOFormer"
                      else (sv("GCCA"), v))
            _, mean, lo, hi, p = nb_test(a_, b_)
            out[CCNAME[key]] = (round(mean, 3), round(p, 3))
            ax.text(k + 0.11, 0.893, ptxt(p), ha="center", va="bottom", fontsize=6.5, color=INK)
    ax.text(0.11, 0.893, "ref.", ha="center", va="bottom", fontsize=6.5, color=INK)
    ax.set_xticks(np.arange(len(BENCH)) + 0.11)
    ax.set_xticklabels([l for _, l in BENCH], fontsize=6.8)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.5, len(BENCH) - 0.3)
    ax.set_ylim(0.70, 0.91); ax.set_yticks([0.70, 0.75, 0.80, 0.85, 0.90])
    ax.set_ylabel("ROC-AUC")
    ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)

    bx = axes_in(fig, 4.15, 0.62, 2.30, 1.63)
    xs = np.arange(len(BENCH)); w = 0.36
    for j, (cls, col, lab) in enumerate((("phobic", PHOBIC, "Hydrophobic"), ("philic", PHILIC, "Hydrophilic"))):
        vals = []
        for key, _ in BENCH:
            r = cc.loc[CCNAME[key]]
            vals.append(r.TN / (r.TN + r.FP) if cls == "phobic" else r.TP / (r.TP + r.FN))
        bx.bar(xs + (j - 0.5) * w, vals, w, color=col, edgecolor="white", lw=0.4, label=lab)
        out[f"recall_{cls}"] = [round(x, 3) for x in vals]
    bx.set_xticks(xs)
    bx.set_xticklabels(["CMoNet (GCCA)", "CMoNet (Mean)", "CMoNet (Gate)", "PMTransformer", "CGCNN", "MOFormer"],
                       fontsize=6.3, rotation=35, ha="right", rotation_mode="anchor")
    bx.tick_params(axis="x", length=0)
    bx.set_ylim(0, 1.13); bx.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    bx.set_ylabel("Recall")
    bx.yaxis.grid(True, color=GRID, lw=0.5); bx.set_axisbelow(True)
    bx.legend(loc="upper center", ncol=2, handlelength=1.0, columnspacing=1.0, borderaxespad=0.1)
    letter_at(fig, 0.02, 2.43, "a"); letter_at(fig, 3.72, 2.43, "b")
    save(fig, "Figure2")
    return out


# ---------------------------------------------------------------- Figure 3
ABL = [("GCCA", "Full", (1, 1, 1, 1)), ("w/o volume", "w/o\nvolume", (1, 1, 1, 0)),
       ("w/o charge", "w/o\ncharge", (1, 0, 1, 1)), ("w/o grid", "w/o\ngrid", (1, 1, 0, 1)),
       ("Graph only", "Graph\nonly", (1, 1, 0, 0)), ("Graph only w/o charge", "Graph only\nw/o charge", (1, 0, 0, 0)),
       ("w/o graph", "w/o\ngraph", (0, 0, 1, 1)), ("Grid only", "Grid\nonly", (0, 0, 1, 0))]


def figure3():
    fig = plt.figure(figsize=(W2, 3.05))
    ax = axes_in(fig, 1.00, 1.08, 5.40, 1.80)
    mx = axes_in(fig, 1.00, 0.12, 5.40, 0.62)
    n = len(ABL)
    full = sv("GCCA").mean()
    ax.axhline(full, color=CMONET, lw=0.6, ls=(0, (3, 2)), zorder=1)
    for k, (key, lab, _) in enumerate(ABL):
        dot_mean_sd(ax, k, sv(key), CMONET if k == 0 else "#4D4D4D", seed=20 + k)
    out = {}
    pairs = [(0, 2, 0.868), (4, 5, 0.868), (0, 3, 0.891), (0, 6, 0.914)]
    for a_, b_, y in pairs:
        _, mean, lo, hi, p = nb_test(sv(ABL[a_][0]), sv(ABL[b_][0]))
        out[f"{ABL[a_][0]} - {ABL[b_][0]}"] = (round(mean, 3), round(p, 3))
        bracket(ax, a_ + 0.11, b_ + 0.11, y, f"Δ = {mean:+.3f}, {ptxt(p)}".replace("-", "−", 1)
                if mean < 0 else f"Δ = {mean:.3f}, {ptxt(p)}")
    ax.set_xlim(-0.5, n - 0.3)
    ax.set_xticks(np.arange(n) + 0.11); ax.set_xticklabels([l for _, l, _ in ABL], fontsize=6.8)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0.62, 0.935); ax.set_yticks([0.65, 0.70, 0.75, 0.80, 0.85, 0.90])
    ax.set_ylabel("ROC-AUC")
    ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    names = ["Graph", "Charge", "Grid", "Volume"]
    for r, nm in enumerate(names):
        for k, (_, _, inc) in enumerate(ABL):
            on = inc[r]
            mx.plot(k + 0.11, r, "o", ms=4.6, color=INK if on else "white", mec=INK if on else "#9E9E9E", mew=0.7)
    mx.set_xlim(-0.5, n - 0.3); mx.set_ylim(3.5, -0.5)
    mx.set_yticks(range(4)); mx.set_yticklabels(names, fontsize=7)
    mx.set_xticks([]); mx.tick_params(axis="y", length=0)
    for sname in ("left", "bottom"):
        mx.spines[sname].set_visible(False)
    mx.text(-0.62, -1.05, "Inputs", ha="right", va="center", fontsize=7, fontweight="bold")
    save(fig, "Figure3")
    return out


# ---------------------------------------------------------------- Figure 4
LEAK = ["CMoNet (GCCA)", "PMTransformer", "CGCNN", "MOFormer"]
LEAKLAB = ["CMoNet\n(GCCA)", "PMTrans-\nformer", "CGCNN", "MOFormer"]


def figure4():
    L = json.load(open("data/leakage_material.json"))
    fig = plt.figure(figsize=(W2, 2.25))
    out = {}
    for i, (sub, title) in enumerate((("without_duplicate", "No duplicate in training or validation"),
                                      ("with_duplicate", "Duplicate in training or validation"))):
        ax = axes_in(fig, 0.60 + i * 3.10, 0.42, 2.70, 1.45)
        for k, m in enumerate(LEAK):
            g, u = L[m][sub]["group_based"], L[m][sub]["ungrouped"]
            ax.plot([k - 0.13, k + 0.13], [g, u], color="#BDBDBD", lw=0.8, zorder=1)
            ax.plot(k - 0.13, g, "o", ms=5, color=GROUP, zorder=3, label="Group-based split" if k == 0 else None)
            ax.plot(k + 0.13, u, "s", ms=4.6, color=UNGROUP, zorder=3, label="Ungrouped split" if k == 0 else None)
            d = u - g
            ax.text(k, max(g, u) + 0.012, f"{d:+.2f}".replace("-", "−"), ha="center", va="bottom",
                    fontsize=6.8, color=INK)
            out[(m, sub)] = (round(g, 3), round(u, 3), L[m][sub]["n_material_fold_pairs"])
        ax.set_xticks(range(4)); ax.set_xticklabels(LEAKLAB, fontsize=6.8)
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(-0.55, 3.55); ax.set_ylim(0.70, 1.0)
        ax.set_yticks([0.70, 0.80, 0.90, 1.00])
        ax.set_ylabel("ROC-AUC")
        ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
        ax.set_title(title, fontsize=7.5, color=INK, loc="left")
        if i == 0:
            ax.legend(loc="upper left", handletextpad=0.2, fontsize=6.8, frameon=True)
    letter_at(fig, 0.02, 2.23, "a"); letter_at(fig, 3.12, 2.23, "b")
    save(fig, "Figure4")
    return out


if __name__ == "__main__":
    for f in (figure1, figure2, figure3, figure4):
        print(f.__name__, f())
