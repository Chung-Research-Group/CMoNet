#!/usr/bin/env python3
"""R40 (stage B copy of results_revision_v3/operating_point/r40_operating.py). Changes only:
  * input: stage B ../predictions/predictions_group_cv.csv; score = predicted log10 K_H; operating point = -3
    (instead of 0.5); hydrophobic PR-AUC uses -score (instead of 1 - p)
  * Brier score dropped: it needs a probability; the regression score is a log10 K_H (no calibrated probability)
  * models without runs skipped; split-wise tests on the splits where both models have 3 seeds (NB 1/J + 0.2/0.7, df J-1)
Threshold-free and operating-point metrics, material level (group_id, y_true), group-based nested CV.
Per run: PR-AUC (hydrophilic positive; hydrophobic positive), balanced accuracy at -3, specificity / recall at -3, recall at
specificity 0.80 / 0.90. Recall at the same specificity (CMoNet (GCCA) vs PMTransformer, both directions): target =
specificity of the reference model at -3 (same split and seed); other model: largest recall with specificity >= target."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_curve

sys.path.insert(0, str(legacy('revision/stageB/analysis_gcca')))
from common_B import OUT, THR, T1 as MODELS, out_dir   # noqa: E402

H = out_dir('operating_point')
P = pd.read_csv(OUT / 'predictions/predictions_group_cv.csv')
M = P[P.model.isin(MODELS)].groupby(['model', 'split', 'seed', 'group_id', 'y_true'], as_index=False).score.mean()
MODELS = [m for m in MODELS if m in set(M.model)]


def rec_at_spec(y, p, spec):
    fpr, tpr, _ = roc_curve(y, p)
    ok = (1 - fpr) >= spec - 1e-12
    return float(tpr[ok].max())


rows = []
for (m, k, s), g in M.groupby(['model', 'split', 'seed']):
    y, p = g.y_true.values, g.score.values; yh = (p >= THR).astype(int)
    rows.append(dict(model=m, split=k, seed=s, n=len(g), pr_auc_hydrophilic=average_precision_score(y, p),
                     pr_auc_hydrophobic=average_precision_score(1 - y, -p),
                     balanced_acc=balanced_accuracy_score(y, yh), spec_at_thr=float(((yh == 0) & (y == 0)).sum() / (y == 0).sum()),
                     rec_at_thr=float(((yh == 1) & (y == 1)).sum() / (y == 1).sum()),
                     rec_at_spec80=rec_at_spec(y, p, .8), rec_at_spec90=rec_at_spec(y, p, .9)))
R = pd.DataFrame(rows)
both = 'CMoNet (GCCA)' in MODELS and 'PMTransformer' in MODELS
if both:
    for ref, oth in (('PMTransformer', 'CMoNet (GCCA)'), ('CMoNet (GCCA)', 'PMTransformer')):
        R[f'rec_at_spec_of_{ref}'] = np.nan; R[f'target_spec_{ref}'] = np.nan
        for (k, s), g in M[M.model == oth].groupby(['split', 'seed']):
            t = R[(R.model == ref) & (R.split == k) & (R.seed == s)]
            if not len(t):
                continue
            i = (R.model == oth) & (R.split == k) & (R.seed == s)
            R.loc[i, f'rec_at_spec_of_{ref}'] = rec_at_spec(g.y_true.values, g.score.values, t.spec_at_thr.iloc[0])
            R.loc[i, f'target_spec_{ref}'] = t.spec_at_thr.iloc[0]
else:
    print('[skip] matched-specificity comparison and tests: CMoNet (GCCA) or PMTransformer has no finished run')
R.to_csv(H / 'r40_per_run.csv', index=False)
cols = ['pr_auc_hydrophilic', 'pr_auc_hydrophobic', 'balanced_acc', 'spec_at_thr', 'rec_at_thr', 'rec_at_spec80', 'rec_at_spec90']
c3 = R.groupby(['model', 'split']).seed.nunique(); keep = c3[c3 == 3].index
fm = R.set_index(['model', 'split']).loc[lambda x: x.index.isin(keep)].groupby(['model', 'split'])[cols].mean()
S = fm.groupby('model').agg(['mean', 'std']); S.columns = [f'{a}_{b}' for a, b in S.columns]; S['n_splits'] = fm.groupby('model').size()
S.loc[[m for m in MODELS if m in S.index]].round(4).to_csv(H / 'r40_summary.csv')
def nb(d):
    J = len(d)
    if J < 2:
        return d.mean(), np.nan, np.nan, np.nan
    se = np.sqrt((1 / J + .2 / .7) * d.var(ddof=1)); T975 = stats.t.ppf(.975, J - 1)
    return d.mean(), 2 * stats.t.sf(abs(d.mean() / se), J - 1), d.mean() - T975 * se, d.mean() + T975 * se
tests, ks = [], []
if both and 'CMoNet (GCCA)' in S.index and 'PMTransformer' in S.index:
    ks = sorted(set(fm.loc['CMoNet (GCCA)'].index) & set(fm.loc['PMTransformer'].index))
    if not ks:
        print('[skip] CMoNet (GCCA) - PMTransformer tests: no common split with 3 seeds of both')
    for c in (cols if ks else []):
        a, b = fm.loc['CMoNet (GCCA)', c].loc[ks].values, fm.loc['PMTransformer', c].loc[ks].values
        d, p, lo, hi = nb(a - b); tests.append(dict(comparison='CMoNet (GCCA) - PMTransformer', metric=c, n_splits=len(ks), cmonet=a.mean(), pmt=b.mean(), diff=d, p_nb=p, ci_lo=lo, ci_hi=hi, splits_cmonet_higher=f'{(a > b).sum()}/{len(ks)}'))
if both and 'CMoNet (GCCA)' in S.index and 'PMTransformer' in S.index and ks:
    f2 = R.groupby(['model', 'split'])[['rec_at_spec_of_PMTransformer', 'target_spec_PMTransformer', 'rec_at_spec_of_CMoNet (GCCA)', 'target_spec_CMoNet (GCCA)', 'rec_at_thr', 'spec_at_thr']].mean()
    a = f2.loc['CMoNet (GCCA)', 'rec_at_spec_of_PMTransformer'].loc[ks].values; b = f2.loc['PMTransformer', 'rec_at_thr'].loc[ks].values
    d, p, lo, hi = nb(a - b); tests.append(dict(comparison='recall at PMT specificity (-3): CMoNet - PMT', metric='recall', n_splits=len(ks), cmonet=a.mean(), pmt=b.mean(), diff=d, p_nb=p, ci_lo=lo, ci_hi=hi, splits_cmonet_higher=f'{(a > b).sum()}/{len(ks)}', target_spec=f2.loc['CMoNet (GCCA)', 'target_spec_PMTransformer'].loc[ks].mean()))
    a = f2.loc['CMoNet (GCCA)', 'rec_at_thr'].loc[ks].values; b = f2.loc['PMTransformer', 'rec_at_spec_of_CMoNet (GCCA)'].loc[ks].values
    d, p, lo, hi = nb(a - b); tests.append(dict(comparison='recall at CMoNet specificity (-3): CMoNet - PMT', metric='recall', n_splits=len(ks), cmonet=a.mean(), pmt=b.mean(), diff=d, p_nb=p, ci_lo=lo, ci_hi=hi, splits_cmonet_higher=f'{(a > b).sum()}/{len(ks)}', target_spec=f2.loc['PMTransformer', 'target_spec_CMoNet (GCCA)'].loc[ks].mean()))
T = pd.DataFrame(tests); T.round(4).to_csv(H / 'r40_tests.csv', index=False)
pd.set_option('display.width', 250)
print(S.loc[[m for m in MODELS if m in S.index], [c + '_mean' for c in cols] + ['n_splits']].round(3).to_string()); print(T.round(4).to_string(index=False))
