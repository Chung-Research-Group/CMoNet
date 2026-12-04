"""ROC curves with operating points, and error rate against distance from the label threshold.

Needs the per-run test predictions, which were not available in the environment where the
other figures were drawn. Run from the repository root, for example:

  python3 -I fig_roc_threshold.py \
    --data dataset/fig_data_slim.csv --out FigureS9 \
    --model "CMoNet (Mean)=results/nested/mefnet/best_none_f*_s*/test_predictions.csv" \
    --model "PMTransformer=results/bench/pmt/*/test_predictions.csv" \
    --model "CGCNN=results/nested/cgcnn/cgcnn_f*_s*/test_predictions.csv" \
    --model "MOFormer=results/bench/moformer/*/test_predictions.csv"

Each test_predictions.csv has mof_id, group_id, y_true, y_pred, y_pred_proba (one row per structure).
A MOF (evaluation unit) is a (group_id, y_true) pair, as in the evaluation code. Probabilities are averaged
over the structures of a MOF and over the runs (seeds) in which the MOF was tested; the fold is taken
from the run directory name (_f<k>_).
"""
import argparse
import glob
import re
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, roc_auc_score

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from figstyle import *  # noqa: F401,F403,E402
import matplotlib.pyplot as plt  # noqa: E402

COLORS = {"CMoNet (GCCA)": CMONET, "CMoNet (Mean)": CMONET, "PMTransformer": "#1B9E77", "CGCNN": "#555555", "MOFormer": "#D95F02"}


def load(pattern, kh):
    frames = []
    for f in sorted(glob.glob(pattern)):
        m = re.search(r"_f(\d+)", f)
        d = pd.read_csv(f)
        d["fold"] = int(m.group(1)) if m else -1
        d["run"] = f
        frames.append(d)
    if not frames:
        raise SystemExit(f"no files match {pattern}")
    d = pd.concat(frames)
    d["logkh"] = d.mof_id.map(kh)
    unit = d.groupby(["run", "fold", "group_id", "y_true"]).agg(p=("y_pred_proba", "mean"),
                                                                 logkh=("logkh", "mean")).reset_index()
    mof = unit.groupby(["fold", "group_id", "y_true"]).agg(p=("p", "mean"), logkh=("logkh", "mean")).reset_index()
    return mof, len(frames)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", action="append", required=True)
    ap.add_argument("--out", default="FigureS9")
    a = ap.parse_args()
    D = pd.read_csv(a.data)
    kh = dict(zip(D.coreid, np.log10(D["K_H(mmol/g) Pa)"])))
    fig = plt.figure(figsize=(W2, 2.5))
    ax1 = axes_in(fig, 0.55, 0.45, 1.85, 1.85)
    ax2 = axes_in(fig, 3.30, 0.45, 3.05, 1.85)
    edges = np.array([0, 0.25, 0.5, 1.0, 2.0, 9.0])
    for spec in a.model:
        name, pat = spec.split("=", 1)
        mof, nrun = load(pat, kh)
        y, p = mof.y_true.values, mof.p.values
        fpr, tpr, _ = roc_curve(y, p)
        col = COLORS.get(name, INK)
        ax1.plot(fpr, tpr, color=col, lw=1.2, label=f"{name} ({roc_auc_score(y, p):.2f})")
        pred = p >= 0.5
        ax1.plot((pred & (y == 0)).sum() / (y == 0).sum(), (pred & (y == 1)).sum() / (y == 1).sum(), "o",
                 color=col, ms=4.5, mec="white", mew=0.5, zorder=4)
        dist = np.abs(mof.logkh.values + 3)
        b = np.digitize(dist, edges) - 1
        err = [(pred[b == k] != y[b == k]).mean() for k in range(len(edges) - 1)]
        ax2.plot(range(len(err)), err, "-o", color=col, ms=3.5, lw=1.0, label=name)
        print(name, "runs", nrun, "MOFs", len(mof), "pooled ROC-AUC", round(roc_auc_score(y, p), 3),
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
