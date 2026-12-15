#!/usr/bin/env python3
"""Table S4: the Table 1 models under three evaluation units (grouped splits, no retraining).

  structure      : every test structure with its own score and label
  material (MOF) : (group_id, y_true), score = mean over its structures (the unit used in the paper)
  group majority : duplicate group; label = majority label of its structures; score = mean over all its structures.
                   Ties: 'tie excluded' drops them, 'tie = hydrophilic' labels them 1.
Metrics per run, seed mean per split, mean (SD) over the splits; ROC-AUC, accuracy, F1 (weighted), MCC, recall.
Input: analysis/main_results/predictions/predictions_group_cv.csv. Outputs (analysis/data_and_evaluation/evaluation_units/): per_run.csv, units.csv, table.csv
"""
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, recall_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import PR, THR, T1 as MODELS, out_dir   # noqa: E402

H = out_dir('data_and_evaluation/evaluation_units')
P = pd.read_csv(PR / 'predictions_group_cv.csv')
P = P[P.model.isin(MODELS)]


def met(y, p):
    """Metrics of scores p against labels y at the threshold."""
    yh = (p >= THR).astype(int)
    return dict(n=len(y), auc=roc_auc_score(y, p), acc=accuracy_score(y, yh), f1w=f1_score(y, yh, average='weighted'),
                mcc=matthews_corrcoef(y, yh), rec1=recall_score(y, yh))


rows = []
for (m, k, s), g in P.groupby(['model', 'split', 'seed']):
    rows.append(dict(unit='structure', model=m, split=k, seed=s, **met(g.y_true.values, g.score.values)))
    q = g.groupby(['group_id', 'y_true'], as_index=False).score.mean()
    rows.append(dict(unit='material', model=m, split=k, seed=s, **met(q.y_true.values, q.score.values)))
    gg = g.groupby('group_id').agg(p=('score', 'mean'), frac1=('y_true', 'mean')).reset_index()
    t = gg[gg.frac1 != 0.5]
    rows.append(dict(unit='group majority (tie excluded)', model=m, split=k, seed=s, **met((t.frac1 > .5).astype(int).values, t.p.values)))
    rows.append(dict(unit='group majority (tie = hydrophilic)', model=m, split=k, seed=s, **met((gg.frac1 >= .5).astype(int).values, gg.p.values)))
R = pd.DataFrame(rows); R.to_csv(H / 'per_run.csv', index=False)
fm = R.groupby(['unit', 'model', 'split'])[['n', 'auc', 'acc', 'f1w', 'mcc', 'rec1']].mean()
S = fm.groupby(['unit', 'model']).agg(['mean', 'std']); S.columns = [f'{a}_{b}' for a, b in S.columns]
S['n_splits'] = fm.groupby(['unit', 'model']).size()
S = S.reset_index(); S['n_total'] = S.n_mean * S.n_splits
S.round(4).to_csv(H / 'units.csv', index=False)
UNITS = ['structure', 'material', 'group majority (tie excluded)', 'group majority (tie = hydrophilic)']
out = []
for m in MODELS:
    if m not in set(S.model):
        continue
    r = {'Model': m, 'splits': int(S[S.model == m].n_splits.iloc[0])}
    for u in UNITS:
        x = S[(S.unit == u) & (S.model == m)].iloc[0]
        for c, h in (('auc', 'ROC-AUC'), ('acc', 'Acc'), ('mcc', 'MCC'), ('rec1', 'Recall')):
            r[f'{u} | {h}'] = f"{x[c + '_mean']:.2f} ({x[c + '_std']:.2f})"
    out.append(r)
T = pd.DataFrame(out); T.to_csv(H / 'table.csv', index=False)
print(S.groupby('unit').n_total.first())
pd.set_option('display.width', 250)
have = [m for m in MODELS if m in set(S.model)]
print(S.pivot(index='model', columns='unit', values='auc_mean').loc[have, UNITS].round(3))
print(S.pivot(index='model', columns='unit', values='acc_mean').loc[have, UNITS].round(3))
