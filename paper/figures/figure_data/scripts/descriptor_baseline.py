"""Descriptor baseline on the group-based folds of the manuscript (reference row for Table 1).

Features: six geometric descriptors (Zeo++), metal one-hot (25 most common metals + an Ln/Y/Sc flag),
element counts parsed from the MOFid-v1 linker SMILES, and topology one-hot (15 most common nets).
Training: random forest on train+val structures of each split, weighted by 1/(group, label) size and class.
Evaluation: probabilities averaged over the structures of each (group, label) unit, as for the deep models.
Run from figbuild/:  python3 -I scripts/descriptor_baseline.py
"""
import json, re
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, matthews_corrcoef, recall_score

d = pd.read_csv("data/dataset/fig1_data.csv")
s = pd.read_csv("data/splits/split_assignment_new.csv")[["coreid", "group_id"]]
m = d.merge(s, on="coreid")
geo = ["LCD (Å)", "PLD (Å)", "Density (g/cm3)", "ASA (m2/g)", "PV (cm3/g)", "VF"]
X = m[geo].copy()
metals = m["Metal Types"].fillna("").str.split(",").apply(lambda l: [x.strip() for x in l if x.strip()])
for mt in pd.Series([x for l in metals for x in l]).value_counts().index[:25]:
    X["M_" + mt] = metals.apply(lambda l: int(mt in l))
LN = set("La Ce Pr Nd Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Y Sc".split())
X["M_LnYSc"] = metals.apply(lambda l: int(any(x in LN for x in l)))
smi = m["mofid-v1"].fillna("").str.split(" ").str[0]
pats = {"N": r"N|n", "O": r"O|o", "S": r"S(?!i|c|n|r|b|m)|s", "F": r"F(?!e)", "Cl": r"Cl", "Br": r"Br",
        "Oneg": r"\[O-\]", "OH": r"\[OH\]", "NH": r"\[nH\]|\[NH", "arom_n": r"n", "C": r"C(?!l|o|u|d|e|r|s|a)|c",
        "frag": r"\."}
for k, p in pats.items():
    X["L_" + k] = smi.apply(lambda t: len(re.findall(p, t)))
X["L_none"] = (smi == "").astype(int)
topo = m["topology(SingleNodes)"].fillna("unk")
for t in topo.value_counts().index[:15]:
    X["T_" + t] = (topo == t).astype(int)
y = m["KH_Label_binary"].values

rows = []
for f in range(5):
    sp = json.load(open(f"data/splits/group/split_fold{f}.json"))
    tr = m.coreid.isin(sp["train"] + sp["val"]).values
    te = m.coreid.isin(sp["test"]).values
    gw = 1 / m[tr].groupby(["group_id", "KH_Label_binary"]).coreid.transform("size").values
    cw = np.where(y[tr] == 1, (1 - y[tr].mean()) / y[tr].mean(), 1.0)
    for seed in (0, 1, 2):
        clf = RandomForestClassifier(n_estimators=500, min_samples_leaf=2, n_jobs=-1, random_state=seed)
        clf.fit(X.values[tr], y[tr], sample_weight=gw * cw)
        t = m[te].assign(p=clf.predict_proba(X.values[te])[:, 1])
        u = t.groupby(["group_id", "KH_Label_binary"]).p.mean().reset_index()
        yt, pp = u.KH_Label_binary.values, u.p.values
        yh = (pp >= 0.5).astype(int)
        rows.append(dict(model="Descriptor RF", fold=f, seed=seed, n=len(u), acc=accuracy_score(yt, yh),
                         auc=roc_auc_score(yt, pp), mcc=matthews_corrcoef(yt, yh), rec1=recall_score(yt, yh),
                         f1w=f1_score(yt, yh, average="weighted")))
R = pd.DataFrame(rows)
R.to_csv("out/descriptor_baseline_runs.csv", index=False)
print(R.groupby("fold")[["acc", "auc", "f1w", "mcc", "rec1"]].mean().round(3))
print("mean ± SD over split means:")
sm = R.groupby("fold")[["acc", "auc", "f1w", "mcc", "rec1"]].mean()
print((sm.mean().round(3).astype(str) + " ± " + sm.std(ddof=1).round(3).astype(str)).to_string())
print("run-level mean ± SD:")
print((R[["acc", "auc", "f1w", "mcc", "rec1"]].mean().round(3).astype(str) + " ± " + R[["acc", "auc", "f1w", "mcc", "rec1"]].std(ddof=1).round(3).astype(str)).to_string())
