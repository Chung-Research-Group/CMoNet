#!/usr/bin/env python3
"""R07 (stage B copy of results_revision_v3/moformer_subset/r07_subset.py). Changes only: input = stage B
../predictions/predictions_group_cv.csv (regression runs); score = predicted log10 K_H (column score) instead of
y_pred_proba, hard call score >= -3; 'common set' = structures predicted by every model present in the file in that split
(13 when complete); splits where either model lacks a finished run are skipped with a note; NB uses 1/J + 0.2/0.7, df J-1.
CMoNet (GCCA) vs MOFormer on the MOFs MOFormer handled, group-based nested CV.
Sets (material = (group_id, y_true), per split):
  'MOFormer set' : materials with >=1 structure in the MOFormer test predictions of that split; both models scored on
                   the MOFormer structures only
  'common set'   : structures predicted by all models of predictions_group_cv.csv
Per run: material score = mean over that run's structures in the set; ROC-AUC, accuracy, MCC, recall at -3.
Test: split-wise seed means, NB-corrected t-test with 95% CI. Output: r07_runs.csv, r07_tests.csv, r07_set_sizes.csv."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, matthews_corrcoef, recall_score, roc_auc_score

sys.path.insert(0, str(legacy('revision/stageB/analysis_gcca')))
from common_B import OUT, THR, out_dir   # noqa: E402

H = out_dir('moformer_subset')
P = pd.read_csv(OUT / 'predictions/predictions_group_cv.csv')
ok = {k for k in range(5) if all(P[(P.model == m) & (P.split == k)].seed.nunique() == 3 for m in ('CMoNet (GCCA)', 'MOFormer'))}
for k in sorted(set(range(5)) - ok):
    print(f'[skip] split {k}: CMoNet (GCCA) or MOFormer not finished (3 seeds)')
if not ok:
    print('[skip] R07: no split with both models finished'); sys.exit(0)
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
R = pd.DataFrame(rows); R.to_csv(H / 'r07_runs.csv', index=False)
Z = pd.DataFrame(sizes); Z.to_csv(H / 'r07_set_sizes.csv', index=False)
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
O = pd.DataFrame(out); O.round(4).to_csv(H / 'r07_tests.csv', index=False)
print(O.round(4).to_string(index=False))
