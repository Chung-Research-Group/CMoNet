"""Figure S2: ROC curves with the operating point at the threshold, and the fraction of misclassified MOFs against the
distance of the reference log10 K_H from the threshold.

Run by paper/build.sh in the build folder paper/_build (this script in scripts/, its inputs in data/):
  python3 -I scripts/fig_roc_threshold.py --data data/dataset/fig_data_slim.csv --pred data/test_predictions.csv

data/test_predictions.csv (analysis/main_results/predictions/predictions_group_cv.csv): model, split, seed, mof_id, group_id,
y_true, score (predicted log10 K_H). A MOF (evaluation unit) is a (group_id, y_true) pair; the score is averaged over the
structures of a MOF and then over the three seeds. Hydrophilic when the score >= -3.
"""
import argparse
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, roc_auc_score

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from figstyle import *  # noqa: F401,F403,E402
import matplotlib.pyplot as plt  # noqa: E402

COLORS = {"CMoNet (GCCA)": CMONET, "PMTransformer": "#1B9E77", "CGCNN": "#555555", "MOFormer": "#D95F02"}
THR = -3.0


def mofs(P, model, kh):
    """Score and reference log10 K_H of each test MOF of one model, averaged over structures and seeds."""
    d = P[P.model == model].copy()
    d["logkh"] = d.mof_id.map(kh)
    unit = d.groupby(["split", "seed", "group_id", "y_true"]).agg(p=("score", "mean"), logkh=("logkh", "mean")).reset_index()
    return unit.groupby(["split", "group_id", "y_true"]).agg(p=("p", "mean"), logkh=("logkh", "mean")).reset_index()


def main():
    """Draw Figure S2."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out", default="figures/FigureS2")
    a = ap.parse_args()
    D = pd.read_csv(a.data)
    P = pd.read_csv(a.pred)
    kh = dict(zip(D.coreid, np.log10(D["K_H(mmol/g) Pa)"])))
    fig = plt.figure(figsize=(W2, 2.5))
    ax1 = axes_in(fig, 0.55, 0.45, 1.85, 1.85)
    ax2 = axes_in(fig, 3.30, 0.45, 3.05, 1.85)
    edges = np.array([0, 0.25, 0.5, 1.0, 2.0, 9.0])
    for name in COLORS:
        mof = mofs(P, name, kh)
        y, p = mof.y_true.values, mof.p.values
        fpr, tpr, _ = roc_curve(y, p)
        col = COLORS.get(name, INK)
        ax1.plot(fpr, tpr, color=col, lw=1.2, label=f"{name} ({roc_auc_score(y, p):.2f})")
        pred = p >= THR
        ax1.plot((pred & (y == 0)).sum() / (y == 0).sum(), (pred & (y == 1)).sum() / (y == 1).sum(), "o",
                 color=col, ms=4.5, mec="white", mew=0.5, zorder=4)
        dist = np.abs(mof.logkh.values + 3)
        b = np.digitize(dist, edges) - 1
        err = [(pred[b == k] != y[b == k]).mean() for k in range(len(edges) - 1)]
        ax2.plot(range(len(err)), err, "-o", color=col, ms=3.5, lw=1.0, label=name)
        print(name, "MOFs", len(mof), "pooled ROC-AUC", round(roc_auc_score(y, p), 3),
              "error by distance", np.round(err, 3), "n per bin", np.bincount(b, minlength=len(edges) - 1))
    ax1.plot([0, 1], [0, 1], color=GRID, lw=0.6)
    ax1.set_xlim(0, 1); ax1.set_ylim(0, 1); ax1.set_aspect("equal")
    ax1.set_xlabel("False positive rate (hydrophobic as hydrophilic)")
    ax1.set_ylabel("Hydrophilic recall")
    ax1.legend(loc="lower right", fontsize=6.5, title="pooled ROC-AUC", title_fontsize=6.5, frameon=True)
    ax2.set_xticks(range(len(edges) - 1))
    ax2.set_xticklabels(["<0.25", "0.25-0.5", "0.5-1", "1-2", ">2"])
    ax2.set_xlabel("|log$_{10}$ $K_\\mathrm{H}$ + 3| (distance from threshold, log units)")
    ax2.set_ylabel("Misclassified MOFs (fraction)")
    ax2.set_ylim(0, None)
    letter_at(fig, 0.02, 2.48, "a"); letter_at(fig, 2.85, 2.48, "b")
    save(fig, a.out, outdir=".")


if __name__ == "__main__":
    main()
