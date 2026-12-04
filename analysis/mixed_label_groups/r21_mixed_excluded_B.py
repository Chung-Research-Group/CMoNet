#!/usr/bin/env python3
"""R21 (stage B copy of results_revision_v3/mixed_label_groups/r21_mixed_excluded.py). Changes only:
  * input: stage B ../predictions/predictions_group_cv.csv; score = predicted log10 K_H, hard call >= -3
  * mixed-label groups from groups_2676 on the 2,674 v3 structures (count printed instead of the v3 assert 33 / 228)
  * Descriptor RF row = stage B RF regression (runs/rf, instruction 25) instead of the R38 rows; models without runs -> 'not run yet'
Tables 1 and 2 with the MOFs of the mixed-label groups removed from evaluation (no retraining). All structures of these
groups are dropped from every test set; material = (group_id, y_true), score = mean over its structures, metrics per run,
mean over seeds per split, then mean (SD) over the splits. Also the full-set values and the change."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, recall_score, roc_auc_score

sys.path.insert(0, str(legacy('revision/stageB/analysis_gcca')))
from common_B import OUT, GA as A, THR, T1_RF as T1, T2, out_dir   # noqa: E402

H = out_dir('mixed_label_groups')
nl = A.groupby('group_id').KH_Label_binary.nunique(); MIX = set(nl[nl > 1].index)
print(f'mixed-label groups: {len(MIX)}, structures {int(A.group_id.isin(MIX).sum())} (paper v3: 33 / 228)')
P = pd.read_csv(OUT / 'predictions/predictions_group_cv.csv')
M = P.groupby(['model', 'split', 'seed', 'group_id', 'y_true'], as_index=False).score.mean().rename(columns={'score': 'p'})


def met(g):
    y, p = g.y_true.values, g.p.values; yh = (p >= THR).astype(int)
    return pd.Series(dict(n=len(g), auc=roc_auc_score(y, p), acc=accuracy_score(y, yh), f1w=f1_score(y, yh, average='weighted'),
                          mcc=matthews_corrcoef(y, yh), rec1=recall_score(y, yh)))


rows = []
for tag, X in (('full', M), ('mixed_excluded', M[~M.group_id.isin(MIX)])):
    r = X.groupby(['model', 'split', 'seed']).apply(met).reset_index(); r['set'] = tag; rows.append(r)
R = pd.concat(rows); R.to_csv(H / 'r21_per_run.csv', index=False)
fm = R.groupby(['set', 'model', 'split'])[['n', 'auc', 'acc', 'f1w', 'mcc', 'rec1']].mean()
S = fm.groupby(['set', 'model']).agg(['mean', 'std'])
S.columns = [f'{a}_{b}' for a, b in S.columns]
W = S.loc['mixed_excluded'].join(S.loc['full'], lsuffix='', rsuffix='_full')
W['n_splits'] = fm.loc['full'].groupby('model').size()
for c in ('auc', 'acc', 'f1w', 'mcc', 'rec1'):
    W[f'{c}_change'] = W[f'{c}_mean'] - W[f'{c}_mean_full']
W['n_materials_total'] = W['n_mean'] * W.n_splits; W['n_materials_total_full'] = W['n_mean_full'] * W.n_splits
W.round(4).to_csv(H / 'r21_numeric.csv')
COLS = [('auc', 'ROC-AUC'), ('acc', 'Accuracy'), ('f1w', 'F1-score'), ('mcc', 'MCC'), ('rec1', 'Recall (hydrophilic)')]
cell = lambda m, c: ('not run yet' if m not in W.index else f"{W.loc[m, c + '_mean']:.2f} ({W.loc[m, c + '_std']:.2f})"
                     + ('' if W.loc[m, 'n_splits'] == 5 else f" [{int(W.loc[m, 'n_splits'])}/5 splits]"))
dl = lambda m: f"{W.loc[m, 'auc_change']:+.3f}" if m in W.index else ''
pd.DataFrame([{'Model': m, **{h: cell(m, c) for c, h in COLS}, 'ΔROC-AUC vs full': dl(m)} for m in T1]).to_csv(H / 'Table1_mixed_excluded.csv', index=False)
pd.DataFrame([{'Model': m, **{h: cell(m, c) for c, h in COLS}, 'ΔROC-AUC vs full': dl(m)} for m, _ in T2]).to_csv(H / 'Table2_mixed_excluded.csv', index=False)
if 'CMoNet (GCCA)' in W.index:
    print('materials per split (mean) full vs excluded:', W.loc['CMoNet (GCCA)', ['n_mean_full', 'n_mean']].values)
print(pd.read_csv(H / 'Table1_mixed_excluded.csv').to_string(index=False)); print(pd.read_csv(H / 'Table2_mixed_excluded.csv').to_string(index=False))
