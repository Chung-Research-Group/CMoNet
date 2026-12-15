"""Helpers shared by the figure scripts: split averages of the test ROC-AUC, the corrected resampled t-test,
dot plots and labels.

Input: data/grouped_cv_per_run.csv (test metrics of every run of the grouped splits). Run from the build folder.
"""
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, "scripts")
from figstyle import *  # noqa: E402,F401,F403

R_TEST_TRAIN = 0.2 / 0.7
T975 = stats.t.ppf(0.975, 4)
SPLIT = pd.read_csv("data/grouped_cv_per_run.csv").groupby(["model", "fold"])[["auc", "acc", "f1w"]].mean()


def sv(model, metric="auc"):
    """Split averages of one metric of a model (five values)."""
    return SPLIT.loc[model, metric].values


def nb_test(a, b):
    """Corrected resampled t-test of two sets of split averages: differences, mean, 95% interval, p-value."""
    d = np.asarray(a) - np.asarray(b)
    se = np.sqrt((1 / 5 + R_TEST_TRAIN) * d.var(ddof=1))
    p = 2 * stats.t.sf(abs(d.mean() / se), 4)
    return d, d.mean(), d.mean() - T975 * se, d.mean() + T975 * se, p


def dot_mean_sd(ax, x, vals, color, seed=0, ms=4.6, jw=0.10, marker="o", open_pts=True):
    """Split averages as open points with their mean and SD."""
    jx = x + np.random.default_rng(seed).uniform(-jw, jw, len(vals))
    ax.scatter(jx, vals, s=10, facecolor="white" if open_pts else color, edgecolor=color, lw=0.6,
               zorder=2, alpha=0.9)
    ax.errorbar(x + 0.22, vals.mean(), yerr=vals.std(ddof=1), fmt=marker, ms=ms, color=color, mec=color,
                elinewidth=0.9, capsize=2.2, capthick=0.9, zorder=3)


def bracket(ax, x1, x2, y, text, h=0.006):
    """Bracket between two x positions with a label."""
    ax.plot([x1, x1, x2, x2], [y - h, y, y, y - h], color=INK, lw=0.6)
    ax.text((x1 + x2) / 2, y + 0.002, text, ha="center", va="bottom", fontsize=6.5, color=INK)


def ptxt(p):
    """p-value as text."""
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}" if p < 0.01 else f"p = {p:.2f}"


BENCH = [("GCCA", "CMoNet\n(GCCA)"), ("Mean", "CMoNet\n(Mean)"), ("Gate", "CMoNet\n(Gate)"),   # GCCA = main model (reference)
         ("PMT", "PMTrans-\nformer"), ("CGCNN", "CGCNN"), ("MOFormer", "MOFormer$^{a}$")]


ABL = [("GCCA", "Full", (1, 1, 1, 1)), ("w/o volume", "w/o\nvolume", (1, 1, 1, 0)),
       ("w/o charge", "w/o\ncharge", (1, 0, 1, 1)), ("w/o grid", "w/o\ngrid", (1, 1, 0, 1)),
       ("Graph only", "Graph\nonly", (1, 1, 0, 0)), ("Graph only w/o charge", "Graph only\nw/o charge", (1, 0, 0, 0)),
       ("w/o graph", "w/o\ngraph", (0, 0, 1, 1)), ("Grid only", "Grid\nonly", (0, 0, 1, 0))]
