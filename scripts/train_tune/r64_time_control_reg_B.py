#!/usr/bin/env python3
"""R64 supplement: the PI time-split control (rf_time_control.py) with per-fold output, and a regression variant that uses
the stage B Descriptor RF regression model (rf_reg_B.py) instead of the PI classifier.

The data, features, group-year rule, folds (6 repeats x 5-fold over post-2019 groups, default_rng(rep)), size-matched
pre-2019 control (same number of groups, drawn from the same rng) and unit ROC-AUC ((group, label) units, mean score)
are a line-by-line copy of revision/R64_from_PI/CMoNet_3차검토_확인계산/rf_time_control.py (that file is not modified).
  --model cls : PI model, RandomForestClassifier(500, min_samples_leaf=2), weight group x class, y = KH_Label_binary.
                Must reproduce pi_rf_time_control_v3_output.txt exactly (checked by the caller / README).
  --model reg : stage B model, RandomForestRegressor(500, min_samples_leaf=2, max_features='sqrt'), weight = group weight
                1/n per (group, label) unit only (no class weight, as every stage B regression model), y = log10 K_H;
                score = predicted log10 K_H. random_state = rep as in the PI script.
Run from r64/figbuild_v3 (data/dataset/fig1_data.csv, data/splits/split_assignment_new.csv; made by r64_time_control_B.py).
Output: r64/per_fold_{model}.csv and printed summary.  Usage: CUDA_VISIBLE_DEVICES= python r64_time_control_reg_B.py --model reg
"""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import argparse, re
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import roc_auc_score

ap = argparse.ArgumentParser(); ap.add_argument('--model', choices=['cls', 'reg'], required=True)
ap.add_argument('--n_jobs', type=int, default=16); A = ap.parse_args()
OUT = legacy('revision/stageB/r64')

# ---- PI code (rf_time_control.py), unchanged apart from layout
d = pd.read_csv("data/dataset/fig1_data.csv"); s = pd.read_csv("data/splits/split_assignment_new.csv")[["coreid", "group_id"]]
m = d.merge(s, on="coreid")
geo = ["LCD (Å)", "PLD (Å)", "Density (g/cm3)", "ASA (m2/g)", "PV (cm3/g)", "VF"]; X = m[geo].copy()
metals = m["Metal Types"].fillna("").str.split(",").apply(lambda l: [x.strip() for x in l if x.strip()])
for mt in pd.Series([x for l in metals for x in l]).value_counts().index[:25]: X["M_" + mt] = metals.apply(lambda l: int(mt in l))
LN = set("La Ce Pr Nd Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Y Sc".split()); X["M_LnYSc"] = metals.apply(lambda l: int(any(x in LN for x in l)))
smi = m["mofid-v1"].fillna("").str.split(" ").str[0]
pats = {"N": r"N|n", "O": r"O|o", "S": r"S(?!i|c|n|r|b|m)|s", "F": r"F(?!e)", "Cl": r"Cl", "Br": r"Br", "Oneg": r"\[O-\]", "OH": r"\[OH\]", "NH": r"\[nH\]|\[NH", "arom_n": r"n", "C": r"C(?!l|o|u|d|e|r|s|a)|c", "frag": r"\."}
for k, p in pats.items(): X["L_" + k] = smi.apply(lambda t: len(re.findall(p, t)))
X["L_none"] = (smi == "").astype(int); topo = m["topology(SingleNodes)"].fillna("unk")
for t in topo.value_counts().index[:15]: X["T_" + t] = (topo == t).astype(int)
Xv = X.values; y = m["KH_Label_binary"].values
yr = pd.to_numeric(m["Year"], errors="coerce"); m["gyr"] = m.group_id.map(m.assign(yr=yr).groupby("group_id").yr.min())
old = (m.gyr < 2019).values; new = (m.gyr >= 2019).values
logk = np.log10(m["K_H(mmol/g) Pa)"].astype(float).values)
assert ((logk >= -3) == (y == 1)).all()


def fit(tr, seed):
    gw = 1 / m[tr].groupby(["group_id", "KH_Label_binary"]).coreid.transform("size").values
    if A.model == 'cls':
        cw = np.where(y[tr] == 1, (1 - y[tr].mean()) / y[tr].mean(), 1.0)
        return RandomForestClassifier(n_estimators=500, min_samples_leaf=2, n_jobs=A.n_jobs, random_state=seed).fit(Xv[tr], y[tr], sample_weight=gw * cw)
    return RandomForestRegressor(n_estimators=500, min_samples_leaf=2, max_features='sqrt', n_jobs=A.n_jobs,
                                 random_state=seed).fit(Xv[tr], logk[tr], sample_weight=gw)


def auc(c, te):
    sc = c.predict_proba(Xv[te])[:, 1] if A.model == 'cls' else c.predict(Xv[te])
    u = m[te].assign(p=sc).groupby(["group_id", "KH_Label_binary"]).p.mean().reset_index()
    return roc_auc_score(u.KH_Label_binary, u.p), len(u)


ng = np.array(sorted(m[new].group_id.unique())); og = np.array(sorted(m[old].group_id.unique())); ntr = int(len(ng) * 0.8)
rows = []
for rep in range(6):
    rng = np.random.default_rng(rep); folds = np.array_split(rng.permutation(ng), 5)
    for k in range(5):
        te = new & m.group_id.isin(set(folds[k])).values; tr = new & ~m.group_id.isin(set(folds[k])).values
        a_nn, u_nn = auc(fit(tr, rep), te)
        p = rng.permutation(og); trg = set(p[:ntr]); heldg = set(p[ntr:ntr + len(folds[k])])
        tro = old & m.group_id.isin(trg).values; c = fit(tro, rep); ho = old & m.group_id.isin(heldg).values
        a_oo, u_oo = auc(c, ho); a_on, _ = auc(c, te)
        rows.append(dict(rep=rep, fold=k, new_new=a_nn, old_old=a_oo, old_new=a_on, n_train_groups_new=len(set(m[tr].group_id)),
                         n_train_groups_old=len(trg), n_train_struct_new=int(tr.sum()), n_train_struct_old=int(tro.sum()),
                         n_test_units_new=u_nn, n_test_units_old=u_oo))
R = pd.DataFrame(rows); R.to_csv(OUT / f'per_fold_{A.model}.csv', index=False)
f = lambda v: f"{np.mean(v):.3f} (SD over 30 folds {np.std(v, ddof=1):.3f})"
print(f"model: {A.model}; groups new/old: {len(ng)}/{len(og)}; structures new/old/unknown year: {new.sum()}/{old.sum()}/{(~new & ~old).sum()}")
print(f"training groups per model: {ntr}")
print("new -> new (CV within post-2019):      ", f(R.new_new))
print("old -> old (size-matched, held-out old):", f(R.old_old))
print("old -> new (same size-matched models):  ", f(R.old_new))
print(f"intrinsic difficulty (new-new minus old-old): {R.new_new.mean() - R.old_old.mean():+.3f}; shift (old-new minus new-new): {R.old_new.mean() - R.new_new.mean():+.3f}")
print(f"folds with new-new < old-old: {(R.new_new < R.old_old).sum()}/30; old-new < new-new: {(R.old_new < R.new_new).sum()}/30")
