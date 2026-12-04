#!/usr/bin/env python3
"""R35 (stage B copy of results_revision_v3/evaluation_units/r35_eval_units.py). Changes only: input = stage B
../predictions/predictions_group_cv.csv; score = predicted log10 K_H (structure / material / group mean of the
prediction), hard call >= -3 instead of 0.5; groups_2676; models without runs skipped; SD over the finished splits.
Table 1 models under three evaluation units (group-based nested CV, no retraining):
  structure       : every test structure, its own score and label
  material        : (group_id, y_true), score = mean over its structures (the paper's unit)
  group majority  : CrystalNets group; label = majority label of its structures; score = mean over all its structures.
                    Ties (equal numbers of both labels): 'tie excluded' drops them, 'tie = hydrophilic' labels them 1.
Metrics per run, seed mean per split, mean (SD) over the splits; ROC-AUC, accuracy, F1 (weighted), MCC, hydrophilic recall."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, recall_score, roc_auc_score

sys.path.insert(0, str(legacy('revision/stageB/analysis_gcca')))
from common_B import OUT, THR, T1 as MODELS, out_dir   # noqa: E402

H = out_dir('evaluation_units')
P = pd.read_csv(OUT / 'predictions/predictions_group_cv.csv')
P = P[P.model.isin(MODELS)]
for m in MODELS:
    if m not in set(P.model):
        print(f'[skip] {m}: no finished run')


def met(y, p):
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
R = pd.DataFrame(rows); R.to_csv(H / 'r35_per_run.csv', index=False)
fm = R.groupby(['unit', 'model', 'split'])[['n', 'auc', 'acc', 'f1w', 'mcc', 'rec1']].mean()
S = fm.groupby(['unit', 'model']).agg(['mean', 'std']); S.columns = [f'{a}_{b}' for a, b in S.columns]
S['n_splits'] = fm.groupby(['unit', 'model']).size()
S = S.reset_index(); S['n_total'] = S.n_mean * S.n_splits
S.round(4).to_csv(H / 'r35_units.csv', index=False)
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
T = pd.DataFrame(out); T.to_csv(H / 'r35_table.csv', index=False)
print(S.groupby('unit').n_total.first())
pd.set_option('display.width', 250)
have = [m for m in MODELS if m in set(S.model)]
print(S.pivot(index='model', columns='unit', values='auc_mean').loc[have, UNITS].round(3))
print(S.pivot(index='model', columns='unit', values='acc_mean').loc[have, UNITS].round(3))
