"""UMAP projection of six geometric descriptors (Figure 1c, d) and the train/test overlap test of Section 3.1.

Descriptors: LCD, PLD, crystal density, accessible surface area (ASA), pore volume (PV) and void fraction (VF) from
data/dataset/fig_data_slim.csv. LCD, PLD and PV are log-transformed and ASA is log(1+x)-transformed because of their
skewed distributions; all six are standardized. UMAP: n_neighbors=30, min_dist=0.3, Euclidean metric, random_state=42
(umap-learn). The projection is for visualization only. Train/test overlap: in each split, a random forest is trained
to tell test from training structures in the standardized six-dimensional space (5-fold StratifiedGroupKFold,
duplicate groups kept together); a ROC-AUC near 0.5 means the two sets are not distinguishable.
Inputs (environment variables): FIG_DATA (default data/dataset/fig_data_slim.csv), GROUPS (data/groups.csv),
SPLIT_DIR (data/splits, with split_fold{k}.json); output: OUT_DIR (default .)/umap_coordinates.csv and umap_stats.json.
Requires umap-learn (tested with 0.5.12).
"""
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)
import umap  # noqa: E402

SEED = 42
SPLIT_DIR = os.environ.get("SPLIT_DIR", "data/splits")
OUT = os.environ.get("OUT_DIR", ".")
DESC = ["LCD (Å)", "PLD (Å)", "Density (g/cm3)", "ASA (m2/g)", "PV (cm3/g)", "VF"]


def load():
    """Descriptor table with duplicate group and test fold of every structure."""
    d = pd.read_csv(os.environ.get("FIG_DATA", "data/dataset/fig_data_slim.csv"))
    s = pd.read_csv(os.environ.get("GROUPS", "data/groups.csv"))[["coreid", "group_id"]]
    m = d.merge(s, on="coreid", how="left", validate="one_to_one")
    if m["group_id"].isna().any():
        sys.exit(f"{m['group_id'].isna().sum()} structures without group")
    fold = {}
    for k in range(5):
        for c in json.load(open(os.path.join(SPLIT_DIR, f"split_fold{k}.json")))["test"]:
            fold[c] = k + 1
    m["fold"] = m["coreid"].map(fold)
    if m["fold"].isna().any():
        sys.exit("structures without a test fold")
    if m[DESC].isna().any().any():
        sys.exit("missing descriptor values")
    return m


def raw(m):
    """The six descriptors, with LCD, PLD and PV log-transformed and ASA log(1+x)-transformed."""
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
        sp = json.load(open(os.path.join(SPLIT_DIR, f"split_fold{k}.json")))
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


def main():
    """Coordinates and statistics."""
    m = load()
    Z = features(m)
    stats = statistics(m)
    emb = umap.UMAP(n_neighbors=30, min_dist=0.3, metric="euclidean",
                    random_state=SEED).fit_transform(Z)
    stats["umap"] = {"n_neighbors": 30, "min_dist": 0.3, "random_state": SEED,
                     "umap_learn_version": umap.__version__}
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "umap_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    pd.DataFrame({"coreid": m["coreid"], "KH_Label": m["KH_Label"], "fold": m["fold"],
                  "umap1": emb[:, 0], "umap2": emb[:, 1]}).to_csv(
        os.path.join(OUT, "umap_coordinates.csv"), index=False)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
