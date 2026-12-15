#!/usr/bin/env python3
"""Tables 1 and 2 without the MOFs of the duplicate groups that hold both classes (evaluation only, no retraining).

All structures of these groups are removed from every test set; a MOF is a (group_id, y_true) pair with the mean score of
its structures; metrics per run, mean over the seeds of a split, then mean (SD) over the splits; also the values on the
full test sets and the change.
Input: analysis/main_results/predictions/predictions_group_cv.csv. Outputs (analysis/data_and_evaluation/mixed_label_groups/): per_run.csv, numeric.csv,
Table1_mixed_excluded.csv, Table2_mixed_excluded.csv
"""
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, recall_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import GA as A, PR, T1_RF as T1, T2, THR, out_dir  # noqa: E402

H = out_dir('data_and_evaluation/mixed_label_groups')
nl = A.groupby('group_id').KH_Label_binary.nunique()
MIX = set(nl[nl > 1].index)
print(f'groups with both classes: {len(MIX)}, structures {int(A.group_id.isin(MIX).sum())}')
P = pd.read_csv(PR / 'predictions_group_cv.csv')
M = P.groupby(['model', 'split', 'seed', 'group_id', 'y_true'], as_index=False).score.mean().rename(columns={'score': 'p'})


def met(g):
    """Metrics per MOF of one run."""
    y, p = g.y_true.values, g.p.values
    yh = (p >= THR).astype(int)
    return pd.Series(dict(n=len(g), auc=roc_auc_score(y, p), acc=accuracy_score(y, yh), f1w=f1_score(y, yh, average='weighted'),
                          mcc=matthews_corrcoef(y, yh), rec1=recall_score(y, yh)))


rows = []
for tag, X in (('full', M), ('mixed_excluded', M[~M.group_id.isin(MIX)])):
    r = X.groupby(['model', 'split', 'seed']).apply(met).reset_index()
    r['set'] = tag
    rows.append(r)
R = pd.concat(rows)
R.to_csv(H / 'per_run.csv', index=False)
fm = R.groupby(['set', 'model', 'split'])[['n', 'auc', 'acc', 'f1w', 'mcc', 'rec1']].mean()
S = fm.groupby(['set', 'model']).agg(['mean', 'std'])
S.columns = [f'{a}_{b}' for a, b in S.columns]
W = S.loc['mixed_excluded'].join(S.loc['full'], lsuffix='', rsuffix='_full')
W['n_splits'] = fm.loc['full'].groupby('model').size()
for c in ('auc', 'acc', 'f1w', 'mcc', 'rec1'):
    W[f'{c}_change'] = W[f'{c}_mean'] - W[f'{c}_mean_full']
W['n_materials_total'] = W['n_mean'] * W.n_splits
W['n_materials_total_full'] = W['n_mean_full'] * W.n_splits
W.round(4).to_csv(H / 'numeric.csv')
COLS = [('auc', 'ROC-AUC'), ('acc', 'Accuracy'), ('f1w', 'F1-score'), ('mcc', 'MCC'), ('rec1', 'Recall (hydrophilic)')]
cell = lambda m, c: f"{W.loc[m, c + '_mean']:.2f} ({W.loc[m, c + '_std']:.2f})"
dl = lambda m: f"{W.loc[m, 'auc_change']:+.3f}"
pd.DataFrame([{'Model': m, **{h: cell(m, c) for c, h in COLS}, 'ΔROC-AUC vs full': dl(m)} for m in T1]).to_csv(
    H / 'Table1_mixed_excluded.csv', index=False)
pd.DataFrame([{'Model': m, **{h: cell(m, c) for c, h in COLS}, 'ΔROC-AUC vs full': dl(m)} for m, _ in T2]).to_csv(
    H / 'Table2_mixed_excluded.csv', index=False)
print(pd.read_csv(H / 'Table1_mixed_excluded.csv').to_string(index=False))
