"""Figure 1 (cv5): panel c coloured by the five cross-validation folds; descriptors standardised over all structures for the projection.
Original v16 description:: (a) distribution of water Henry coefficients with the class threshold,
(b, c) UMAP projection of six geometric descriptors coloured by class and by subset of the
group-based split. Also writes the statistics quoted in Section 3.1 to figures/Figure1_umap_stats.json.

Descriptors: LCD, PLD, crystal density, accessible surface area (ASA), pore volume (PV), void
fraction (VF) from data/dataset/fig_data_slim.csv. LCD, PLD and PV are log-transformed and ASA is
log(1+x)-transformed because of their skewed distributions; all six are standardised with the
mean and standard deviation of the training set. UMAP: n_neighbors=30, min_dist=0.3,
Euclidean metric, random_state=42 (umap-learn). The projection is for visualisation only; the
statistics below are computed in the standardised six-dimensional descriptor space.

Statistics (structure level, group-based split of data/splits/split_assignment.csv):
  * class separability: k-nearest-neighbour (k=15) and random-forest (500 trees, balanced class
    weights) classifiers trained on the training set and evaluated on the test set, compared
    with the majority-class accuracy of the test set;
  * train/test overlap: a random forest trained to tell test from training structures, evaluated
    by 5-fold StratifiedGroupKFold (duplicate groups kept together); ROC-AUC near 0.5 means the
    two subsets are not distinguishable. Nearest-neighbour distances from test to training
    structures are compared with training-to-training distances (excluding the same group) by a
    two-sample Kolmogorov-Smirnov test.

Package (from the root, figure venv with umap-learn):  python -I code/7_figures/fig1_kh_umap_cv5.py
  -> figures/Figure1.png, figures/Figure1_umap_stats.json, figures/Figure1_umap_coordinates.csv
  (paths changed to the package layout: groups data/splits/split_assignment_new.csv, folds data/splits/group/)
Requires: umap-learn (tested with 0.5.12), scikit-learn, scipy, matplotlib, pandas."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import ks_2samp
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(legacy('revision/stageB_final_gcca/_cache/umap/afa080bc98c276bc/code')))
from panel_font import letter_font, letter_size, place_letters  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)
import umap  # noqa: E402

SEED = 42
HYDROPHOBIC, HYDROPHILIC = "#4CBB4C", "#4C72D8"
C_FOLD = {1: "#E69F00", 2: "#56B4E9", 3: "#009E73", 4: "#CC79A7", 5: "#D55E00"}
N_FOLD = {k: f"Fold {k}" for k in C_FOLD}
SPLIT_DIR = os.environ.get("SPLIT_DIR", "data/splits")
KH_COL = "K_H(mmol/g) Pa)"
THRESHOLD = 1e-3
DESC = ["LCD (Å)", "PLD (Å)", "Density (g/cm3)", "ASA (m2/g)", "PV (cm3/g)", "VF"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11,
    "axes.linewidth": 1.0, "xtick.direction": "out", "ytick.direction": "out",
})


def load():
    d = pd.read_csv(os.environ.get("FIG_DATA", "data/dataset/fig_data_slim.csv"))
    s = pd.read_csv(os.path.join(SPLIT_DIR, "split_assignment_new.csv"))[["coreid", "group_id"]]
    m = d.merge(s, on="coreid", how="left", validate="one_to_one")
    if m["group_id"].isna().any():
        sys.exit(f"{m['group_id'].isna().sum()} structures without group")
    fold = {}
    for k in range(5):
        for c in json.load(open(os.path.join(SPLIT_DIR, "group", f"split_fold{k}.json")))["test"]:
            fold[c] = k + 1
    m["fold"] = m["coreid"].map(fold)
    if m["fold"].isna().any():
        sys.exit("structures without a test fold")
    if m[DESC].isna().any().any():
        sys.exit("missing descriptor values")
    return m


def raw(m):
    X = m[DESC].astype(float).copy()
    for c in ("LCD (Å)", "PLD (Å)", "PV (cm3/g)"):
        X[c] = np.log(X[c])
    X["ASA (m2/g)"] = np.log1p(X["ASA (m2/g)"])
    return X


def features(m):
    """Projection only (no model is trained): standardised over all structures."""
    return StandardScaler().fit_transform(raw(m))


def statistics(m):
    """Train/test overlap for each of the five splits: a random forest is trained to tell the
    test structures from the training structures of that split (descriptors standardised with
    that split's training set), evaluated by 5-fold StratifiedGroupKFold over the pooled
    training and test structures (duplicate groups kept together). ROC-AUC near 0.5 means the two
    subsets are not distinguishable."""
    X = raw(m).values
    g = m["group_id"].values
    idx = {c: i for i, c in enumerate(m["coreid"])}
    out = {"n_structures": int(len(m)), "train_vs_test_rf_roc_auc": []}
    for k in range(5):
        sp = json.load(open(os.path.join(SPLIT_DIR, "group", f"split_fold{k}.json")))
        tr = np.array([idx[c] for c in sp["train"]]); te = np.array([idx[c] for c in sp["test"]])
        Z = StandardScaler().fit(X[tr]).transform(X)
        mask = np.concatenate([tr, te]); dom = np.r_[np.zeros(len(tr)), np.ones(len(te))].astype(int)
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
        pp = cross_val_predict(RandomForestClassifier(n_estimators=500, class_weight="balanced",
                                                      random_state=SEED, n_jobs=-1),
                               Z[mask], dom, groups=g[mask], cv=cv, method="predict_proba")[:, 1]
        out["train_vs_test_rf_roc_auc"].append(float(roc_auc_score(dom, pp)))
    v = np.array(out["train_vs_test_rf_roc_auc"])
    out["train_vs_test_rf_roc_auc_mean"] = float(v.mean())
    out["train_vs_test_rf_roc_auc_sd"] = float(v.std(ddof=1))
    return out


def hist_panel(ax, m):
    logkh = np.log10(m[KH_COL].values)
    label = m["KH_Label"].values
    cut = np.log10(THRESHOLD)
    step = 0.25
    lo = cut - np.ceil((cut - logkh.min()) / step) * step
    hi = cut + np.ceil((logkh.max() - cut) / step) * step
    bins = np.arange(lo, hi + step / 2, step)
    ax.hist(logkh[label == 0], bins=bins, color=HYDROPHOBIC, edgecolor="black", linewidth=0.4,
            label=r"Hydrophobic: $\mathrm{K_H} < 10^{-3}$ mmol g$^{-1}$ Pa$^{-1}$")
    ax.hist(logkh[label == 1], bins=bins, color=HYDROPHILIC, edgecolor="black", linewidth=0.4,
            label=r"Hydrophilic: $\mathrm{K_H} > 10^{-3}$ mmol g$^{-1}$ Pa$^{-1}$")
    ax.axvline(cut, color="black", linestyle="--", linewidth=1.2, zorder=5)
    n0, n1 = int((label == 0).sum()), int((label == 1).sum())
    counts, _ = np.histogram(logkh, bins=bins)
    peak = counts.max()
    ax.set_ylim(0, peak * 1.55)
    ax.set_xlabel(r"$\log_{10}(\mathrm{K_H})$")
    ax.set_ylabel("Number of MOFs", labelpad=12)   # room for the panel letter beside the top tick
    ax.set_xlim(bins[0], bins[-1])
    leg = ax.legend(loc="upper right", frameon=True, framealpha=1.0, edgecolor="black", fontsize=9)
    ax.figure.canvas.draw()
    leg_bottom = ax.transData.inverted().transform(leg.get_window_extent().p0)[1]
    y_ann = (peak + leg_bottom) / 2
    ax.text((bins[0] + cut) / 2, y_ann, f"n = {n0:,}", color=HYDROPHOBIC,
            fontsize=12, fontweight="bold", ha="center", va="center")
    ax.text((cut + bins[-1]) / 2, y_ann, f"n = {n1:,}", color=HYDROPHILIC,
            fontsize=12, fontweight="bold", ha="center", va="center")


def umap_panel(ax, emb, groups, colors, names, order, shuffle):
    """Scatter the projection; with shuffle=True the drawing order is random so that neither
    group hides the other, otherwise groups are drawn in `order` (last on top)."""
    if shuffle:
        idx = np.random.default_rng(SEED).permutation(len(groups))
        ax.scatter(emb[idx, 0], emb[idx, 1], s=7, c=[colors[k] for k in groups[idx]],
                   alpha=0.85, linewidths=0, rasterized=True)
    else:
        for key in order:
            sel = groups == key
            ax.scatter(emb[sel, 0], emb[sel, 1], s=7, c=colors[key], alpha=0.85,
                       linewidths=0, rasterized=True)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel("UMAP 1"); ax.set_ylabel("UMAP 2", labelpad=14)   # room for the panel letter
    handles = [Line2D([], [], marker="o", ls="", ms=6, color=colors[k], label=names[k])
               for k in order]
    # same legend settings as panel a (fontsize 9, black frame, default frame width and padding)
    ax.legend(handles=handles, loc="best", frameon=True, framealpha=1.0,
              edgecolor="black", fontsize=9)


def main():
    m = load()
    Z = features(m)
    stats = statistics(m)
    emb = umap.UMAP(n_neighbors=30, min_dist=0.3, metric="euclidean",
                    random_state=SEED).fit_transform(Z)
    stats["umap"] = {"n_neighbors": 30, "min_dist": 0.3, "random_state": SEED,
                     "umap_learn_version": umap.__version__}
    os.makedirs("figures", exist_ok=True)
    with open("figures/Figure1_umap_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    pd.DataFrame({"coreid": m["coreid"], "KH_Label": m["KH_Label"], "fold": m["fold"],
                  "umap1": emb[:, 0], "umap2": emb[:, 1]}).to_csv(
        "figures/Figure1_umap_coordinates.csv", index=False)
    print(json.dumps(stats, indent=2))

    # Layout (inches, 7.2-in canvas). The y-axis labels of a and b start at the same x (X0), so
    # the panel letters of a and b, placed at the left edge of the y label, line up and sit at
    # the same distance from their labels; c's letter sits at the left edge of c's y label.
    # The right edges of a and c coincide (R); b and c are squares of equal size.
    # Letters follow panel_font.place_letters (letter top level with the axes top).
    W, Ha = 7.2, 3.6
    X0, R, GAP = 0.10, 7.056, 0.25           # y-label left of a/b, right edge of a/c, b to c label
    side0 = 2.9
    Hb = side0 + 0.68
    H = Ha + Hb
    fig = plt.figure(figsize=(W, H))
    ax_a = fig.add_axes([0.9 / W, (Hb + 0.50) / H, (R - 0.9) / W, (Ha - 0.62) / H])
    hist_panel(ax_a, m)
    y0 = 0.45 / H
    ax_b = fig.add_axes([0.9 / W, y0, side0 / W, side0 / H])
    ax_c = fig.add_axes([4.0 / W, y0, side0 / W, side0 / H])
    cls = np.where(m["KH_Label"].values == 1, "philic", "phobic")
    umap_panel(ax_b, emb, cls, {"phobic": HYDROPHOBIC, "philic": HYDROPHILIC},
               {"phobic": "Hydrophobic", "philic": "Hydrophilic"}, ["phobic", "philic"],
               shuffle=True)
    umap_panel(ax_c, emb, m["fold"].values.astype(int), C_FOLD, N_FOLD, [1, 2, 3, 4, 5],
               shuffle=True)
    # measure the y-label-to-axes distances (inches) and place the axes accordingly
    fig.canvas.draw(); r = fig.canvas.get_renderer(); dpi = fig.dpi
    da = (ax_a.get_window_extent(r).x0 - ax_a.get_tightbbox(r).x0) / dpi
    db = (ax_b.get_window_extent(r).x0 - ax_b.get_tightbbox(r).x0) / dpi
    bL = X0 + db
    side = (R - bL - GAP - db) / 2
    Hb = side + 0.80                          # b/c axes + x label below + space below a's x label
    H = Ha + Hb
    fig.set_size_inches(W, H)
    y0 = 0.45 / H
    ax_a.set_position([(X0 + da) / W, (Hb + 0.50) / H, (R - X0 - da) / W, (Ha - 0.62) / H])
    ax_b.set_position([bL / W, y0, side / W, side / H])
    ax_c.set_position([(R - side) / W, y0, side / W, side / H])
    # Figure 1 is shown 5.098 in wide in the manuscript (canvas 7.2 in)
    place_letters(fig, [ax_a, ax_b, ax_c], "abc", letter_font(letter_size(W, 5.0984)))
    fig.savefig("figures/Figure1.png", dpi=300)
    print("Saved figures/Figure1.png")


if __name__ == "__main__":
    main()
