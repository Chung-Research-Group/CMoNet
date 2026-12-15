#!/usr/bin/env python3
"""Table S20: CMoNet (GCCA) as a pre-filter that discards likely hydrophilic MOFs before simulation.

Score p = predicted log10 K_H. MOFs with p >= t are discarded (predicted hydrophilic); MOFs with p < t are simulated.
Hydrophobic recall = share of the hydrophobic test MOFs that are kept.
(1) For each run (split x seed), t is chosen on its validation set: the smallest t whose validation hydrophobic recall
    reaches the target (0.90, 0.95); t is applied to the stored test predictions of the same run.
(2) Reject option: t_lo = largest validation threshold with precision(hydrophobic | p <= t_lo) >= 0.95, t_hi = smallest
    with precision(hydrophilic | p >= t_hi) >= 0.95 (the loosest thresholds that meet 0.95); MOFs between are simulated.
Aggregation: seed mean per split, then mean (SD) over the five splits.
Normal approximation: equal-variance binormal ROC, d' = sqrt(2) Phi^-1(AUC); at hydrophobic recall r the share
discarded is pi1 (1 - Phi(Phi^-1(r) - d')) + pi0 (1 - r), with the test class shares pi.
Inputs: val_predictions/<run>_{val,test}.csv (repredict_val.py; the re-predicted test sets must match the stored test
predictions within 0.01 log units; the thresholds are applied to the stored test predictions) and the run folders.
Outputs (analysis/screening/prefilter_gas/): recall_target_per_run.csv, recall_target_summary.csv, three_way_per_run.csv,
three_way_summary.csv, reject_option_no_threshold.csv, normal_approx.json
"""
import glob, json, re, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import out_dir, RUNS as _R, THR   # noqa: E402
D = out_dir('screening/prefilter_gas')
RUNS = _R / 'group'


def mat(f):
    """MOF scores (mean over structures) of a prediction file."""
    d = pd.read_csv(f).rename(columns={'log10_KH_pred': 'y_pred_proba'})
    return d.groupby(['group_id', 'y_true'], as_index=False).y_pred_proba.mean()


# sanity check: re-predicted test vs stored test predictions
chk = []
for f in sorted(glob.glob(str(D / 'val_predictions/*_test.csv'))):
    run = Path(f).name[:-9]
    a = pd.read_csv(f).rename(columns={'log10_KH_pred': 'y_pred_proba'}).set_index('mof_id')
    b = pd.read_csv(RUNS / run / 'test_predictions.csv').rename(columns={'log10_KH_pred': 'y_pred_proba'}).set_index('mof_id')
    assert set(a.index) == set(b.index)
    x = (a.y_pred_proba - b.y_pred_proba.loc[a.index]).abs()
    chk.append(dict(run=run, n=len(a), max_abs_diff=x.max(), n_class_flip=int(((a.y_pred_proba >= THR) != (b.y_pred_proba.loc[a.index] >= THR)).sum())))
C = pd.DataFrame(chk)
assert len(C) == 15 and C.max_abs_diff.max() < 0.01, C     # CPU re-prediction against the GPU predictions of training
print(f're-predicted against stored test predictions: max |difference| {C.max_abs_diff.max():.4f} log units, '
      f'{int(C.n_class_flip.sum())} structures change class at -3')

TARGETS = np.round(np.arange(0.50, 1.0001, 0.01), 2)
rows, three, curve = [], [], []
for f in sorted(glob.glob(str(D / 'val_predictions/*_val.csv'))):
    run = Path(f).name[:-8]
    k, s = map(int, re.search(r'_f(\d)_s(\d+)', run).groups())
    V = mat(f)
    T = mat(RUNS / run / 'test_predictions.csv')                  # stored test predictions (as in all tables)
    pv0 = np.sort(V.y_pred_proba[V.y_true == 0].values)
    for r in TARGETS:
        # smallest t with share(pv0 < t) >= r : t = next value above the ceil(r*n0)-th smallest
        n0 = len(pv0); m = int(np.ceil(r * n0 - 1e-9))
        t = np.inf if m >= n0 else (pv0[m - 1] + pv0[m]) / 2 if m > 0 else pv0[0] / 2
        yt, pt = T.y_true.values, T.y_pred_proba.values
        keep = pt < t
        row = dict(run=run, split=k, seed=s, target=r, t=t, test_hydrophobic_recall=keep[yt == 0].mean(),
                   test_skip_fraction=(~keep).mean(), test_hydrophilic_in_skipped=(yt[~keep] == 1).mean() if (~keep).any() else np.nan,
                   test_hydrophilic_removed_share=(~keep)[yt == 1].mean(), test_n=len(yt))
        (rows if r in (0.90, 0.95) else curve).append(row)
        if r in (0.90, 0.95): curve.append(row)
    # three-way
    pv, yv = V.y_pred_proba.values, V.y_true.values; o = np.sort(np.unique(pv))
    lo_ok = [t for t in o if (pv <= t).any() and (yv[pv <= t] == 0).mean() >= .95]
    hi_ok = [t for t in o if (pv >= t).any() and (yv[pv >= t] == 1).mean() >= .95]
    t_lo = max(lo_ok) if lo_ok else -np.inf; t_hi = min(hi_ok) if hi_ok else np.inf
    yt, pt = T.y_true.values, T.y_pred_proba.values
    lo, hi = pt <= t_lo, (pt >= t_hi) & ~(pt <= t_lo)
    three.append(dict(run=run, split=k, seed=s, t_lo=t_lo, t_hi=t_hi, val_cov_lo=(pv <= t_lo).mean(), val_cov_hi=(pv >= t_hi).mean(),
                      test_frac_conf_hydrophobic=lo.mean(), test_frac_conf_hydrophilic=hi.mean(),
                      test_auto_fraction=(lo | hi).mean(), test_deferred_fraction=1 - (lo | hi).mean(),
                      test_precision_conf_hydrophobic=(yt[lo] == 0).mean() if lo.any() else np.nan,
                      test_precision_conf_hydrophilic=(yt[hi] == 1).mean() if hi.any() else np.nan,
                      test_auc=roc_auc_score(yt, pt), test_pi1=yt.mean()))


def agg(df, cols, by=()):
    """Seed mean per split, then mean and SD over the splits."""
    fm = df.groupby(list(by) + ['split'])[cols].mean()
    g = fm.groupby(list(by)) if by else fm
    return (g.agg(['mean', 'std']) if by else fm.agg(['mean', 'std']))


R = pd.DataFrame(rows); R.to_csv(D / 'recall_target_per_run.csv', index=False)
CV = pd.DataFrame(curve).drop_duplicates(['run', 'target'])
S1 = agg(R, ['t', 'test_hydrophobic_recall', 'test_skip_fraction', 'test_hydrophilic_in_skipped', 'test_hydrophilic_removed_share'], by=['target'])
S1.round(4).to_csv(D / 'recall_target_summary.csv')
H = pd.DataFrame(three); H.to_csv(D / 'three_way_per_run.csv', index=False)
S2 = agg(H, ['t_lo', 't_hi', 'test_auto_fraction', 'test_deferred_fraction', 'test_frac_conf_hydrophobic', 'test_frac_conf_hydrophilic',
             'test_precision_conf_hydrophobic', 'test_precision_conf_hydrophilic'])
S2.round(4).to_csv(D / 'three_way_summary.csv')
H.groupby('split').agg(runs=('run', 'size'), t_hi_inf=('t_hi', lambda x: int(np.isinf(x).sum())),
                       t_lo_inf=('t_lo', lambda x: int(np.isinf(x).sum()))).to_csv(D / 'reject_option_no_threshold.csv')

# normal (binormal, equal variance) approximation
auc = H.groupby('split').test_auc.mean().mean(); pi1 = H.test_pi1.mean(); dp = np.sqrt(2) * norm.ppf(auc)
approx = {r: float(pi1 * (1 - norm.cdf(norm.ppf(r) - dp)) + (1 - pi1) * (1 - r)) for r in (0.90, 0.95)}
json.dump(dict(test_auc_mean=auc, pi_hydrophilic=pi1, d_prime=dp, normal_approx_skip=approx), open(D / 'normal_approx.json', 'w'), indent=1)

print(S1.round(4).to_string())
print(S2.round(4).T.to_string())
print('normal approximation', approx)
