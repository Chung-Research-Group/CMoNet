#!/usr/bin/env python3
"""[Stage B copy of results_revision_v3/main_comparison/r36_significance.py. Changes only: input = stage B
analysis/nested_paired.csv (stats_cv5_B.py, regression score, threshold -3); pairs not yet computable (runs missing)
are skipped with a note; outputs in $STAGEB_OUT/main_comparison/.]
R25/R29/R36: significance of every nested pair under the old and the new tests.
  old: ROC-AUC uncorrected paired t on split means < 0.05; accuracy McNemar < 0.05; MCC, recall pooled bootstrap CI excludes 0
  new: NB-corrected t-test on split means (p_t_fold) < 0.05 for every metric; and fold-cluster bootstrap CI excludes 0.
Effect = diff_fold (A - B, mean of split differences of seed means)."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(legacy('revision/stageB/analysis_gcca')))
from common_B import OUT as _O   # noqa: E402

H = _O / 'main_comparison'
try:
    T = pd.read_csv(H / 'analysis/nested_paired.csv')
except pd.errors.EmptyDataError:
    T = pd.DataFrame()
if not len(T):
    print('[skip] no pair computable yet (nested_paired.csv empty)'); sys.exit(0)
T = T[T.metric.isin(['auc', 'acc', 'mcc', 'rec1'])].copy()
T['p_mcnemar'] = T.mcnemar.fillna('').str.extract(r'p=([0-9.eE+-]+)')[0].astype(float)
def old(r):
    if r.metric == 'auc':
        return r.p_t_fold_uncorrected < 0.05
    if r.metric == 'acc':
        return r.p_mcnemar < 0.05
    return (r.ci_lo > 0) or (r.ci_hi < 0)
T['sig_old'] = T.apply(old, axis=1)
T['sig_new_nb'] = T.p_t_fold < 0.05
T['sig_new_fc'] = (T.fc_ci_lo > 0) | (T.fc_ci_hi < 0)
cols = ['A', 'B', 'metric', 'n', 'n_splits', 'diff_fold', 'fold_wins', 'p_t_fold_uncorrected', 'p_mcnemar', 'diff_pooled', 'ci_lo', 'ci_hi',
        'sig_old', 'p_t_fold', 'nb_ci_lo', 'nb_ci_hi', 'fc_ci_lo', 'fc_ci_hi', 'sig_new_nb', 'sig_new_fc']
O = T[cols].rename(columns={'p_t_fold': 'p_nb', 'ci_lo': 'pooled_boot_ci_lo', 'ci_hi': 'pooled_boot_ci_hi'})
O.round(4).to_csv(H / 'r36_significance.csv', index=False)
C = O[(O.sig_old != O.sig_new_nb) | (O.sig_old != O.sig_new_fc)]
C.round(4).to_csv(H / 'r36_changed.csv', index=False)
pd.set_option('display.width', 250)
print(C[['A', 'B', 'metric', 'n_splits', 'diff_fold', 'sig_old', 'p_nb', 'fc_ci_lo', 'fc_ci_hi', 'sig_new_nb', 'sig_new_fc']].round(4).to_string(index=False))
print(len(O), 'tests;', len(C), 'changed')

LAB = {'Mean': 'CMoNet (Mean)', 'Gate': 'CMoNet (Gate)', 'GCCA': 'CMoNet (GCCA)', 'PMT': 'PMTransformer'}
PAIRS = [('Mean', 'Gate'), ('GCCA', 'Mean'), ('GCCA', 'Gate'), ('GCCA', 'CGCNN'), ('GCCA', 'PMT'), ('GCCA', 'MOFormer'),
         ('GCCA', 'w/o volume'), ('GCCA', 'w/o charge'), ('GCCA', 'w/o grid'), ('GCCA', 'Graph only'),
         ('GCCA', 'Graph only w/o charge'), ('Graph only', 'Graph only w/o charge'), ('Graph only w/o charge', 'CGCNN'),
         ('GCCA', 'w/o graph'), ('GCCA', 'Grid only'), ('w/o graph', 'Grid only')]
pf = lambda p: 'n/a' if p != p else '< 0.001' if p < 0.001 else f'{p:.3f}'
sg = lambda x: 'n/a' if x != x else f'{x:+.3f}'.replace('-', '−')
rows = []
for a, b in PAIRS:
    t = O[(O.A == a) & (O.B == b)].set_index('metric')
    if len(t) < 4:
        print(f'[skip] Table S6 (R36) {a} vs {b}: runs missing'); continue
    r = dict(Comparison=f'{LAB.get(a, a)} vs {LAB.get(b, b)}')
    for k, h in (('auc', 'dROC_AUC'), ('acc', 'dAccuracy'), ('mcc', 'dMCC'), ('rec1', 'dRecall')):
        x = t.loc[k]
        r[h] = f"{sg(x.diff_fold)} ({x.fold_wins}, p {pf(x.p_nb)}) [{sg(x.fc_ci_lo)}, {sg(x.fc_ci_hi)}]"
    rows.append(r)
(H / 'tables').mkdir(exist_ok=True)
pd.DataFrame(rows).to_csv(H / 'tables/TableS6_R36_nb_foldcluster.csv', index=False)
