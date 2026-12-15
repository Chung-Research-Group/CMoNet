#!/usr/bin/env python3
"""CMoNet (GCCA) against MOFormer on the MOFs that MOFormer can process (grouped splits).

Sets (per split; a MOF is a (group_id, y_true) pair):
  'MOFormer set': MOFs with at least one structure in the MOFormer test predictions; both models are scored on the
                  structures MOFormer predicted
  'common set'  : structures predicted by every model of predictions_group_cv.csv
Per run: MOF score = mean over its structures in the set; ROC-AUC, accuracy, MCC, recall (hydrophilic) at -3.
Test: split averages over the seeds, corrected resampled t-test with 95% interval.
Input: ../predictions/predictions_group_cv.csv. Outputs (analysis/main_results/moformer_subset/): runs.csv, tests.csv, set_sizes.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, matthews_corrcoef, recall_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import PR, THR, out_dir   # noqa: E402

H = out_dir('main_results/moformer_subset')
P = pd.read_csv(PR / 'predictions_group_cv.csv')
ok = {k for k in range(5) if all(P[(P.model == m) & (P.split == k)].seed.nunique() == 3 for m in ('CMoNet (GCCA)', 'MOFormer'))}
assert ok == set(range(5))
mof_ids = P[P.model == 'MOFormer'].groupby('split').mof_id.apply(set)
allm = P.groupby(['model', 'split']).mof_id.apply(set)
common = {k: set.intersection(*[allm[(m, k)] for m in P[P.split == k].model.unique()]) for k in ok}
SETS = {'MOFormer set': mof_ids.to_dict(), 'common set': common}
rows, sizes = [], []
for sname, ids in SETS.items():
    for k in sorted(ok):
        x = P[(P.split == k) & P.mof_id.isin(ids[k])]
        sizes.append(dict(set=sname, split=k, n_structures=len(ids[k]), n_models_in_common=int(P[P.split == k].model.nunique()),
                          n_materials=x[x.model == 'MOFormer'][['group_id', 'y_true']].drop_duplicates().shape[0]))
        for m in ('CMoNet (GCCA)', 'MOFormer'):
            for s, g in x[x.model == m].groupby('seed'):
                q = g.groupby(['group_id', 'y_true'], as_index=False).score.mean()
                y, p = q.y_true.values, q.score.values; yh = (p >= THR).astype(int)
                rows.append(dict(set=sname, model=m, split=k, seed=s, n=len(q), auc=roc_auc_score(y, p),
                                 acc=accuracy_score(y, yh), mcc=matthews_corrcoef(y, yh), rec1=recall_score(y, yh)))
R = pd.DataFrame(rows); R.to_csv(H / 'runs.csv', index=False)
Z = pd.DataFrame(sizes); Z.to_csv(H / 'set_sizes.csv', index=False)
print(Z.groupby('set')[['n_structures', 'n_materials']].sum())
out = []
for sname in SETS:
    fm = R[R.set == sname].groupby(['model', 'split'])[['auc', 'acc', 'mcc', 'rec1']].mean()
    for c in ('auc', 'acc', 'mcc', 'rec1'):
        a, b = fm.loc['CMoNet (GCCA)', c].values, fm.loc['MOFormer', c].values; d = a - b; J = len(d)
        se = np.sqrt((1 / J + .2 / .7) * d.var(ddof=1)) if J > 1 else np.nan
        p = 2 * stats.t.sf(abs(d.mean() / se), J - 1) if J > 1 else np.nan; T975 = stats.t.ppf(.975, J - 1) if J > 1 else np.nan
        out.append(dict(set=sname, n_splits=J, n_materials=int(Z[Z.set == sname].n_materials.sum()), metric=c, cmonet=a.mean(),
                        cmonet_sd=a.std(ddof=1) if J > 1 else np.nan, moformer=b.mean(), moformer_sd=b.std(ddof=1) if J > 1 else np.nan,
                        diff=d.mean(), splits_cmonet_higher=f'{(d > 0).sum()}/{J}', p_nb=p, ci_lo=d.mean() - T975 * se, ci_hi=d.mean() + T975 * se))
O = pd.DataFrame(out); O.round(4).to_csv(H / 'tests.csv', index=False)
print(O.round(4).to_string(index=False))
