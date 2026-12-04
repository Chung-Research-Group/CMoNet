"""Supporting Information Figures S1-S8 (same style as the main figures).

Inputs from Dropbox MEFNet_classifier/Code_and_Data: dataset/fig_data_slim.csv, dataset/fig1_data.csv,
splits/split_assignment_new.csv, splits/group/split_fold{0-4}.json, figures/Figure1_umap_coordinates.csv,
results/analysis/confusion_counts.csv, results/analysis/nested_per_run.csv,
results/analysis/aggregate_cv/ungrouped_material/random_nogroup_new_material_full_runs.csv,
and data/irmof1/irmof1_grid.npz (IRMOF-1 CoRE CIF with PACMAN charges; Ewald grid re-implemented with
the settings of generate_grids.py).
Evaluation units ("MOFs") are (duplicate group, class) pairs of the test structures, as in the evaluation code.
"""
import json
import sys
from collections import Counter

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

sys.path.insert(0, "scripts")
from figstyle import *  # noqa: E402,F401,F403
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

D = pd.read_csv("data/dataset/fig_data_slim.csv")
A = pd.read_csv("data/splits/split_assignment_new.csv", usecols=["coreid", "group_id"])
D = D.merge(A, on="coreid", validate="one_to_one")
D["unit"] = D.group_id.astype(str) + "_" + D.KH_Label.astype(str)
D["w"] = 1.0 / D.groupby("unit").coreid.transform("size")          # weight so that each MOF counts once
FOLD = {}
for k in range(5):
    for c in json.load(open(f"data/splits/group/split_fold{k}.json"))["test"]:
        FOLD[c] = k + 1
D["fold"] = D.coreid.map(FOLD)
CLASS_LEG = [Patch(facecolor=PHOBIC, label="Hydrophobic"), Patch(facecolor=PHILIC, label="Hydrophilic")]


def s1():
    fig = plt.figure(figsize=(W2, 1.95))
    out = {}
    for i, (level, title) in enumerate((("structure", "Structures"), ("unit", "MOFs (evaluation units)"))):
        ax = axes_in(fig, 0.75 + i * 3.05, 0.38, 2.2, 1.12)
        names = ["All"] + [f"Fold {k}" for k in range(1, 6)]
        for r, nm in enumerate(names):
            sub = D if nm == "All" else D[D.fold == r]
            if level == "structure":
                n0, n1 = int((sub.KH_Label == 0).sum()), int((sub.KH_Label == 1).sum())
            else:
                u = sub.drop_duplicates("unit")
                n0, n1 = int((u.KH_Label == 0).sum()), int((u.KH_Label == 1).sum())
            tot = n0 + n1
            ax.barh(r, n0 / tot, color=PHOBIC, height=0.62, edgecolor="white", lw=0.6)
            ax.barh(r, n1 / tot, left=n0 / tot, color=PHILIC, height=0.62, edgecolor="white", lw=0.6)
            ax.text(0.02, r, f"{n0:,}", va="center", ha="left", fontsize=6.5, color="white")
            ax.text(0.98, r, f"{n1:,} ({100 * n1 / tot:.0f}%)", va="center", ha="right", fontsize=6.5, color="white")
            out[(level, nm)] = (n0, n1)
        ax.set_ylim(len(names) - 0.5, -0.5)
        ax.set_yticks(range(len(names))); ax.set_yticklabels(names)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_xlim(0, 1); ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xlabel("Fraction")
        ax.set_title(title, fontsize=7.5, color=MUTED, loc="left")
    fig.legend(handles=CLASS_LEG, loc="upper right", ncol=2, bbox_to_anchor=(0.99, 1.0))
    letter_at(fig, 0.02, 1.70, "a"); letter_at(fig, 3.07, 1.70, "b")
    save(fig, "FigureS1")
    return out


def s2():
    u = pd.read_csv("data/umap_coordinates.csv")
    fig = plt.figure(figsize=(W2, 2.9))
    FOLDC = {1: "#E69F00", 2: "#56B4E9", 3: "#009E73", 4: "#CC79A7", 5: "#0072B2"}
    idx = np.random.default_rng(42).permutation(len(u))
    for i in range(2):
        ax = axes_in(fig, 0.30 + i * 3.25, 0.30, 2.9, 2.45)
        col = (np.where(u.KH_Label.values[idx] == 1, PHILIC, PHOBIC) if i == 0
               else [FOLDC[f] for f in u.fold.values[idx]])
        ax.scatter(u.umap1.values[idx], u.umap2.values[idx], s=1.6, c=col, alpha=0.8, linewidths=0,
                   rasterized=True)
        for s in ax.spines.values():
            s.set_visible(True); s.set_linewidth(0.6)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlabel("UMAP 1"); ax.set_ylabel("UMAP 2")
        h = ([Line2D([], [], marker="o", ls="", ms=3.5, color=c, label=l) for c, l in
              ((PHOBIC, "Hydrophobic"), (PHILIC, "Hydrophilic"))] if i == 0 else
             [Line2D([], [], marker="o", ls="", ms=3.5, color=FOLDC[f], label=f"Fold {f}") for f in FOLDC])
        ax.legend(handles=h, loc="upper left", handletextpad=0.1)
    letter_at(fig, 0.02, 2.88, "a"); letter_at(fig, 3.27, 2.88, "b")
    save(fig, "FigureS2")


def s3():
    F = [("LCD (Å)", "Largest cavity diameter (Å)", (0, 25), False),
         ("PLD (Å)", "Pore limiting diameter (Å)", (0, 20), False),
         ("Density (g/cm3)", "Density (g cm$^{-3}$)", (0, 3), False),
         ("PV (cm3/g)", "Pore volume (cm$^{3}$ g$^{-1}$)", (0, 2.5), False),
         ("VF", "Void fraction", (0, 1), False),
         ("ASA (m2/g)", "Accessible surface area (m$^{2}$ g$^{-1}$)", (0, 6000), True)]
    fig = plt.figure(figsize=(W2, 3.2))
    axs = []
    for i, (col, lab, xr, nonzero) in enumerate(F):
        r, c = divmod(i, 3)
        ax = axes_in(fig, 0.35 + c * 2.1, 1.92 - r * 1.55, 1.85, 1.0)
        grid = np.linspace(*xr, 400)
        for k, color in ((0, PHOBIC), (1, PHILIC)):
            sub = D[D.KH_Label == k]
            if nonzero:
                sub = sub[sub[col] > 0]
            kde = gaussian_kde(sub[col].values, weights=sub.w.values)
            y = kde(grid)
            ax.fill_between(grid, y, color=color, alpha=0.30, lw=0)
            ax.plot(grid, y, color=color, lw=1.0)
        ax.set_xlim(*xr); ax.set_ylim(bottom=0)
        ax.set_yticks([]); ax.spines["left"].set_visible(False)
        ax.set_xlabel(lab + (" (ASA > 0)" if nonzero else ""), fontsize=7)
        axs.append(ax)
    axs[0].legend(handles=CLASS_LEG, loc="upper right", handlelength=1.0)
    for ax, ch in zip(axs, "abcdef"):
        p = ax.get_position()
        fig.text(p.x0 - 0.035, p.y1 + 0.02, ch, fontsize=10, fontweight="bold", va="bottom")
    save(fig, "FigureS3")


def s4():
    M = pd.read_csv("data/dataset/fig1_data.csv", usecols=["coreid", "Metal Types", "topology(SingleNodes)"])
    X = D.merge(M, on="coreid")
    fig = plt.figure(figsize=(W2, 3.5))
    out = {}
    for i, (col, lab, split, drop) in enumerate((("Metal Types", "Metal", True, ()),
                                                 ("topology(SingleNodes)", "Topology", False,
                                                  ("unnamed", "unstable", "mismatch")))):
        ax = axes_in(fig, 0.75, 2.0 - i * 1.65, 5.65, 1.15)
        sets = X[col].astype(str).apply(lambda s: {t.strip() for t in s.split(",")} if split else {s.strip()})
        tot = Counter()
        for st, w in zip(sets, X.w):
            for t in st:
                tot[t] += w
        keys = [k for k, _ in tot.most_common() if k not in drop][:15]
        xs = np.arange(len(keys)); bw = 0.38
        for j, (k, color) in enumerate(((0, PHOBIC), (1, PHILIC))):
            m = X.KH_Label == k
            W = X.w[m].sum()
            fr = [X.w[m][sets[m].apply(lambda s: key in s)].sum() / W for key in keys]
            ax.bar(xs + (j - 0.5) * bw, fr, bw, color=color, edgecolor="white", lw=0.4)
            out[(lab, k)] = dict(zip(keys, np.round(fr, 3)))
        ax.set_xticks(xs); ax.set_xticklabels(keys, fontsize=7)
        ax.set_xlim(-0.6, len(keys) - 0.4)
        ax.set_ylabel("Fraction of MOFs\nin class")
        ax.set_xlabel(lab)
        ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
    fig.legend(handles=CLASS_LEG, loc="upper right", ncol=2, bbox_to_anchor=(0.99, 1.0))
    letter_at(fig, 0.02, 3.48, "a"); letter_at(fig, 0.02, 1.83, "b")
    save(fig, "FigureS4")
    return out


CC = pd.read_csv("data/confusion_counts.csv").set_index("model")


def cm_grid(models, ncol, name, side=1.45):
    nrow = int(np.ceil(len(models) / ncol))
    spare = nrow * ncol > len(models)
    left, gapx, gapy, top, bottom, right = 0.70, 0.22, 0.78, 0.48, 0.45, (0.25 if spare else 0.70)
    W = left + ncol * side + (ncol - 1) * gapx + right
    H = top + nrow * side + (nrow - 1) * gapy + bottom
    fig = plt.figure(figsize=(W, H))
    im = None
    for i, m in enumerate(models):
        r, c = divmod(i, ncol)
        ax = axes_in(fig, left + c * (side + gapx), H - top - (r + 1) * side - r * gapy, side, side)
        x = CC.loc[m]
        cm = np.array([[x.TN, x.FP], [x.FN, x.TP]], float)
        fr = cm / cm.sum(1, keepdims=True)
        im = ax.imshow(fr, cmap="Blues", vmin=0, vmax=1)
        for a in range(2):
            for b in range(2):
                ax.text(b, a, f"{int(cm[a, b])}\n{100 * fr[a, b]:.0f}%", ha="center", va="center", fontsize=8,
                        color="white" if fr[a, b] > 0.55 else INK, linespacing=1.15)
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["Hydrophobic", "Hydrophilic"], fontsize=7)
        if c == 0:
            ax.set_yticklabels(["Hydrophobic", "Hydrophilic"], fontsize=7, rotation=90, va="center")
            ax.set_ylabel("True", fontsize=7.5, labelpad=3)
        else:
            ax.set_yticklabels([])
        ax.tick_params(length=0, pad=2)
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_linewidth(0.6)
        ax.set_title(f"{m}\nn = {int(x.n):,}", fontsize=7.5, pad=4, linespacing=1.2)
        if r == nrow - 1 or i + ncol >= len(models):
            ax.set_xlabel("Predicted", fontsize=7.5, labelpad=3)
    if spare:  # horizontal colour bar in the empty last cell
        c = len(models) % ncol
        x0 = left + c * (side + gapx)
        cax = axes_in(fig, x0 + 0.12, bottom + side * 0.45, side - 0.24, 0.10)
        cb = fig.colorbar(im, cax=cax, ticks=[0, 0.5, 1], orientation="horizontal")
    else:
        cax = axes_in(fig, W - right + 0.18, bottom, 0.10, H - top - bottom)
        cb = fig.colorbar(im, cax=cax, ticks=[0, 0.5, 1])
    cb.outline.set_linewidth(0.5); cb.ax.tick_params(labelsize=7, width=0.5, length=2)
    cb.set_label("Fraction of true class", fontsize=7.5)
    save(fig, name)


def s7():
    R = pd.read_csv("data/nested_per_run.csv").groupby(["model", "fold"])[["acc", "f1w", "auc"]].mean()
    U = pd.read_csv("data/ungrouped_material_runs.csv").groupby(["model", "fold"])[
        ["accuracy_material", "f1_weighted_material", "roc_auc_material"]].mean()
    U.columns = ["acc", "f1w", "auc"]
    rows = [("GCCA", "CMoNet (GCCA)", "CMoNet\n(GCCA)"), ("PMT", "PMTransformer", "PMTrans-\nformer"),
            ("CGCNN", "CGCNN", "CGCNN"), ("MOFormer", "MOFormer", "MOFormer")]
    fig = plt.figure(figsize=(W2, 2.35))
    rng = np.random.default_rng(1)
    for i, (met, lab, yr) in enumerate((("acc", "Accuracy", (0.40, 0.95)), ("f1w", "Weighted F1-score", (0.40, 0.95)),
                                        ("auc", "ROC-AUC", (0.70, 0.95)))):
        ax = axes_in(fig, 0.50 + i * 2.15, 0.45, 1.60, 1.35)
        for k, (g, u, _) in enumerate(rows):
            for off, vals, col, mk in ((-0.17, R.loc[g, met].values, GROUP, "o"), (0.17, U.loc[u, met].values, UNGROUP, "s")):
                ax.scatter(k + off + rng.uniform(-0.05, 0.05, 5), vals, s=7, facecolor="white", edgecolor=col, lw=0.5, zorder=2)
                ax.errorbar(k + off, vals.mean(), yerr=vals.std(ddof=1), fmt=mk, ms=3.8, color=col, elinewidth=0.8,
                            capsize=2, zorder=3)
        ax.set_xticks(range(4)); ax.set_xticklabels([r[2] for r in rows], fontsize=6.3)
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(-0.5, 3.5); ax.set_ylim(*yr); ax.set_ylabel(lab)
        ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    h = [Line2D([], [], marker="o", ls="", ms=3.8, color=GROUP, label="Group-based split"),
         Line2D([], [], marker="s", ls="", ms=3.8, color=UNGROUP, label="Ungrouped split")]
    fig.legend(handles=h, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    letter_at(fig, 0.02, 1.95, "a"); letter_at(fig, 2.17, 1.95, "b"); letter_at(fig, 4.32, 1.95, "c")
    save(fig, "FigureS7")


def s8():
    G = np.load("data/irmof1/irmof1_grid.npz")
    phi, d = G["phi"], G["d"]
    z = (phi - phi.mean()) / phi.std()
    k = 28  # slice with the largest share of |z| > 0.5
    fig = plt.figure(figsize=(W2, 2.3))
    ax = axes_in(fig, 0.35, 0.35, 1.75, 1.75)
    img = ax.imshow(np.clip(z.reshape(30, 30, 30)[:, :, k].T, -3, 3), cmap="RdBu_r", vmin=-3, vmax=3,
                    origin="lower", interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_linewidth(0.6)
    ax.set_xlabel("grid index along a"); ax.set_ylabel("grid index along b")
    cax = axes_in(fig, 2.15, 0.35, 0.07, 1.75)
    cb = fig.colorbar(img, cax=cax, ticks=[-3, 0, 3])
    cb.outline.set_linewidth(0.5); cb.ax.tick_params(labelsize=6.5, width=0.5, length=2)
    cb.set_label("standardized $\\phi$", fontsize=7, labelpad=6)
    ax2 = axes_in(fig, 3.25, 0.40, 3.0, 1.70)
    order = np.argsort(d)
    dv = (phi - phi.mean()) ** 2
    cum_var = np.cumsum(dv[order]) / dv.sum()
    cum_pts = np.arange(1, len(d) + 1) / len(d)
    ax2.plot(d[order], cum_var, color=PHILIC, lw=1.4, label="share of $\\phi$ variance")
    ax2.plot(d[order], cum_pts, color=MUTED, lw=1.2, ls=(0, (3, 2)), label="share of grid points")
    for x in (1.5, 3.0):
        ax2.axvline(x, color=GRID, lw=0.6, zorder=0)
    v15, p15 = cum_var[np.searchsorted(d[order], 1.5)], cum_pts[np.searchsorted(d[order], 1.5)]
    ax2.plot([1.5, 1.5], [p15, v15], ls="", marker="o", ms=3.2, mfc="white", mec=INK, mew=0.7, zorder=4)
    ax2.text(5.0, 0.42, f"Within 1.5 Å of an atom:\n{100 * p15:.0f}% of grid points,\n{100 * v15:.0f}% of the variance",
             fontsize=6.8, color=INK, ha="left", va="center", linespacing=1.25)
    ax2.set_xlim(0, max(6.0, d.max())); ax2.set_ylim(0, 1.02)
    ax2.set_xlabel("Distance to the nearest atom (Å)")
    ax2.set_ylabel("Cumulative share")
    ax2.legend(loc="lower right")
    letter_at(fig, 0.02, 2.28, "a"); letter_at(fig, 2.75, 2.28, "b")
    save(fig, "FigureS8")
    return dict(slice=k, pts_15=round(p15, 3), var_15=round(v15, 3), far3=round(float((d > 3).mean()), 3))


if __name__ == "__main__":
    print("S1", s1())
    s2(); s3()
    print("S4", {k: list(v.items())[:4] for k, v in s4().items()})
    cm_grid(["CMoNet (GCCA)", "CMoNet (Mean)", "CMoNet (Gate)", "PMTransformer", "CGCNN", "MOFormer"], 3, "FigureS5")
    cm_grid(["CMoNet (GCCA)", "w/o volume", "w/o charge", "w/o grid", "Graph only", "Graph only w/o charge",
             "w/o graph", "Grid only"], 3, "FigureS6")
    s7()
    print("S8", s8())
