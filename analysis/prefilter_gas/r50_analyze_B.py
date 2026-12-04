#!/usr/bin/env python3
"""R50 practicality (stage B copy of results_revision_v3/prefilter_gas/r50_analyze.py). Changes only:
  * runs: stage B CMoNet (GCCA) regression runs (stageB/runs/group/best_gcca_*), val predictions from repredict_val_B.py
  * score p = predicted log10 K_H (column log10_KH_pred renamed to y_pred_proba inside this script only, so that the
    original code runs unchanged); all thresholds t are chosen on the val scores exactly as before (a score threshold in
    log10 K_H units instead of a probability); the class-flip check uses -3 instead of 0.5
  * input / output folder $STAGEB_OUT/prefilter_gas; plot label 'stage B regression'
Original description follows.
p = predicted probability of hydrophilic (y=1); hydrophobic = y=0. Screening for hydrophobic MOFs.
Reading of 'skip' (literal, PI memo R50): MOFs with p >= t are classified hydrophilic and dropped without simulation;
MOFs with p < t are simulated. hydrophobic recall = share of true hydrophobic MOFs kept (p < t).
skippable fraction = share of all test MOFs with p >= t.
(1) per run (split x seed): t from val = largest t whose val hydrophobic recall >= target (i.e. t just above the
    target-quantile of the val hydrophobic p), applied to the test of the same run.
(2) three-way: t_lo = largest val threshold with precision(y=0 | p <= t_lo) >= 0.95, t_hi = smallest with
    precision(y=1 | p >= t_hi) >= 0.95 (scan over the val p values; the loosest thresholds meeting 95%, which
    maximise coverage; if t_lo >= t_hi the middle is empty). Middle = deferred (simulated).
Aggregation: seed mean per split, then mean (SD) over the 5 splits.
PI normal approximation: binormal ROC with equal variance, AUC -> d' = sqrt(2) Phi^-1(AUC); at hydrophobic
recall r, skip = pi1 * (1 - Phi(Phi^-1(r) - d')) + pi0 * (1 - r)   (pi = test class shares)."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import glob, json, re, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import norm
from sklearn.metrics import roc_auc_score
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

sys.path.insert(0, str(legacy('revision/stageB/analysis_gcca')))
from common_B import out_dir, RUNS as _R, THR   # noqa: E402
D = out_dir('prefilter_gas')
RUNS = _R / 'group'
if not glob.glob(str(D / 'val_predictions/*_val.csv')):
    print('[skip] R50: no re-predicted val set (no finished CMoNet (GCCA) run)'); sys.exit(0)


def mat(f):
    d = pd.read_csv(f).rename(columns={'log10_KH_pred': 'y_pred_proba'})
    return d.groupby(['group_id', 'y_true'], as_index=False).y_pred_proba.mean()


# sanity check: re-predicted test vs stored test predictions
chk = []
for f in sorted(glob.glob(str(D / 'val_predictions/*_test.csv'))):
    run = Path(f).name[:-9]
    if not (RUNS / run / 'test_predictions.csv').exists() or Path(f).stat().st_mtime < (RUNS / run / 'best.pt').stat().st_mtime:
        print('[skip] stale or unfinished:', run); continue
    a = pd.read_csv(f).rename(columns={'log10_KH_pred': 'y_pred_proba'}).set_index('mof_id')
    b = pd.read_csv(RUNS / run / 'test_predictions.csv').rename(columns={'log10_KH_pred': 'y_pred_proba'}).set_index('mof_id')
    assert set(a.index) == set(b.index)
    x = (a.y_pred_proba - b.y_pred_proba.loc[a.index]).abs()
    chk.append(dict(run=run, n=len(a), max_abs_diff=x.max(), n_class_flip=int(((a.y_pred_proba >= THR) != (b.y_pred_proba.loc[a.index] >= THR)).sum())))
if not chk:
    print('[skip] R50: no re-predicted run matches a finished run'); sys.exit(0)
C = pd.DataFrame(chk); C.to_csv(D / 'check_test_repredict_vs_stored.csv', index=False)

TARGETS = np.round(np.arange(0.50, 1.0001, 0.01), 2)
rows, three, curve = [], [], []
for f in sorted(glob.glob(str(D / 'val_predictions/*_val.csv'))):
    run = Path(f).name[:-8]
    if not (RUNS / run / 'test_predictions.csv').exists() or Path(f).stat().st_mtime < (RUNS / run / 'best.pt').stat().st_mtime:
        continue
    k, s = map(int, re.search(r'_f(\d)_s(\d+)', run).groups())
    V = mat(f); T = mat(D / f'val_predictions/{run}_test.csv')   # test from the same model (re-predicted)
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
    fm = df.groupby(list(by) + ['split'])[cols].mean()
    g = fm.groupby(list(by)) if by else fm
    return (g.agg(['mean', 'std']) if by else fm.agg(['mean', 'std']))


R = pd.DataFrame(rows); R.to_csv(D / 'recall_target_per_run.csv', index=False)
CV = pd.DataFrame(curve).drop_duplicates(['run', 'target']); CV.to_csv(D / 'skip_curve_per_run.csv', index=False)
S1 = agg(R, ['t', 'test_hydrophobic_recall', 'test_skip_fraction', 'test_hydrophilic_in_skipped', 'test_hydrophilic_removed_share'], by=['target'])
S1.round(4).to_csv(D / 'recall_target_summary.csv')
H = pd.DataFrame(three); H.to_csv(D / 'three_way_per_run.csv', index=False)
S2 = agg(H, ['t_lo', 't_hi', 'test_auto_fraction', 'test_deferred_fraction', 'test_frac_conf_hydrophobic', 'test_frac_conf_hydrophilic',
             'test_precision_conf_hydrophobic', 'test_precision_conf_hydrophilic'])
S2.round(4).to_csv(D / 'three_way_summary.csv')

# normal (binormal, equal variance) approximation
auc = H.groupby('split').test_auc.mean().mean(); pi1 = H.test_pi1.mean(); dp = np.sqrt(2) * norm.ppf(auc)
approx = {r: float(pi1 * (1 - norm.cdf(norm.ppf(r) - dp)) + (1 - pi1) * (1 - r)) for r in (0.90, 0.95)}
SC = CV.groupby(['target', 'split']).test_skip_fraction.mean().groupby('target').agg(['mean', 'std'])
SR = CV.groupby(['target', 'split']).test_hydrophobic_recall.mean().groupby('target').mean()
SC.assign(achieved_hydrophobic_recall=SR, normal_approx=[pi1 * (1 - norm.cdf(norm.ppf(min(r, .9999)) - dp)) + (1 - pi1) * (1 - r) for r in SC.index]).round(4).to_csv(D / 'skip_curve_summary.csv')
json.dump(dict(test_auc_mean=auc, pi_hydrophilic=pi1, d_prime=dp, normal_approx_skip=approx,
               max_abs_diff_test_repredict=float(C.max_abs_diff.max()), n_class_flip_total=int(C.n_class_flip.sum())),
          open(D / 'normal_approx.json', 'w'), indent=1)

fig, ax = plt.subplots(figsize=(4.2, 3.2))
ax.plot(SR.values, SC['mean'].values, color='#2b6cb0', lw=2, label='CMoNet (GCCA) stage B regression, test (val thresholds)')
ax.fill_between(SR.values, SC['mean'] - SC['std'], SC['mean'] + SC['std'], color='#2b6cb0', alpha=.15, lw=0)
rr = np.linspace(.5, .995, 100)
ax.plot(rr, pi1 * (1 - norm.cdf(norm.ppf(rr) - dp)) + (1 - pi1) * (1 - rr), color='#777', lw=1.5, ls='--', label='binormal approximation')
for r in (0.90, 0.95):
    m = SC.loc[r, 'mean']; ax.plot(SR.loc[r], m, 'o', color='#2b6cb0', ms=6, mec='white')
    ax.annotate(f'{m:.0%}', (SR.loc[r], m), textcoords='offset points', xytext=(6, 4), fontsize=8)
ax.set_xlabel('Achieved hydrophobic recall on test'); ax.set_ylabel('Skipped simulations (fraction)')
ax.set_xlim(.5, 1); ax.set_ylim(0, None); ax.grid(alpha=.3, lw=.5); ax.legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(D / 'skip_curve.png', dpi=200)

pd.set_option('display.width', 200)
print(C.describe().round(6).to_string()); print(S1.round(4).to_string()); print(S2.round(4).T.to_string())
print('approx', approx, 'auc', round(auc, 4), 'pi1', round(pi1, 4))
print(SC.loc[[0.8, 0.85, 0.9, 0.95, 0.99]].round(4))
