#!/usr/bin/env python3
"""Figure 4: ROC-AUC of the test MOFs with and without a duplicate in training, ungrouped against grouped splits.

Units: (ungrouped split, group_id, y_true) of the ungrouped test sets; 'with duplicate' (b) = another structure of the
same group is in the training or validation set of that split, 'without duplicate' (a) otherwise. The score of a unit is
the mean over its structures in the ungrouped run; it is paired with the score of the same (group_id, y_true) in the
grouped run of the same seed. ROC-AUC per seed, mean over seeds; delta = ungrouped - grouped.
Intervals: bootstrap over duplicate groups (2,000 draws, default_rng(0)); split-wise values with the corrected t-test.
Look-up baseline: share of hydrophilic same-group structures in training and validation, on the 'with duplicate' units.
Inputs: analysis/main_results/predictions/predictions_{group_cv,ungrouped}.csv, lookup_pairs.csv (lookup_pairs.py),
analysis/main_results/main_comparison/leakage_material.json and ungrouped_vs_grouped.csv (compare_models.py there).
Outputs (analysis/leakage_and_duplicates/leakage/): fig4_delta_ci.csv, fig4_per_split.csv, each_mof_once.csv, lookup_vs_models.csv
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import OUT as RR, GA as A, GSIZE as gsize, out_dir   # noqa: E402

H = out_dir('leakage_and_duplicates/leakage')
G = pd.read_csv(RR / 'main_results/predictions/predictions_group_cv.csv')
U = pd.read_csv(RR / 'main_results/predictions/predictions_ungrouped.csv')
MODELS = [m for m in ['CMoNet (GCCA)', 'PMTransformer', 'CGCNN', 'MOFormer'] if (U.model == m).any() and (G.model == m).any()]
LK = pd.read_csv(H / 'lookup_pairs.csv').rename(columns={'g': 'group_id'}); LK = LK[LK.leak].reset_index(drop=True)
J = {}
for m in MODELS:
    r = U[U.model == m].copy(); first = r.seed.min()
    ok = r.groupby('split').seed.nunique(); r = r[r.split.isin(ok[ok == 3].index)]
    cnt = r[r.seed == first].groupby(['split', 'group_id']).size()
    r['leak'] = [gsize[g] - cnt[(f, g)] > 0 for f, g in zip(r.split, r.group_id)]
    rm = r.groupby(['seed', 'split', 'group_id', 'y_true', 'leak'], as_index=False).score.mean()
    gm = G[G.model == m].groupby(['seed', 'group_id', 'y_true'], as_index=False).score.mean()
    J[m] = rm.merge(gm, on=['seed', 'group_id', 'y_true'], suffixes=('_r', '_g'))
    print(f'{m}: ungrouped splits {sorted(J[m].split.unique())}, units paired with a group-based run {len(J[m]) // 3}')
LM = json.load(open(RR / 'main_results/main_comparison/leakage_material.json'))


def aucs(j):
    """ROC-AUC (ungrouped, grouped) of the units without (a) and with (b) a duplicate in training, mean over seeds."""
    out = {}
    for lv, nm in ((False, 'a'), (True, 'b')):
        x = j[j.leak == lv]
        out[nm] = [np.mean([roc_auc_score(z.y_true, z[c]) for _, z in x.groupby('seed')]) for c in ('score_r', 'score_g')]
    return out


rows, rob = [], []
for m in MODELS:
    o = aucs(J[m])
    for nm, key in (('a', 'without_duplicate'), ('b', 'with_duplicate')):
        assert abs(o[nm][0] - LM[m][key]['ungrouped']) < 1e-9 and abs(o[nm][1] - LM[m][key]['group_based']) < 1e-9, (m, nm)
    rows.append(dict(model=m, n_a=int((J[m].leak == False).sum() / 3), n_b=int(J[m].leak.sum() / 3),
                     auc_ungrouped_a=o['a'][0], auc_group_a=o['a'][1], delta_a=o['a'][0] - o['a'][1],
                     auc_ungrouped_b=o['b'][0], auc_group_b=o['b'][1], delta_b=o['b'][0] - o['b'][1],
                     delta_b_minus_a=(o['b'][0] - o['b'][1]) - (o['a'][0] - o['a'][1])))
    per = []
    for k in sorted(J[m].split.unique()):
        ok = aucs(J[m][J[m].split == k])
        per.append(dict(model=m, split=k, delta_a=ok['a'][0] - ok['a'][1], delta_b=ok['b'][0] - ok['b'][1],
                        auc_ungrouped_a=ok['a'][0], auc_group_a=ok['a'][1], auc_ungrouped_b=ok['b'][0], auc_group_b=ok['b'][1]))
    per = pd.DataFrame(per); per['delta_b_minus_a'] = per.delta_b - per.delta_a; rob.append(per)
R = pd.DataFrame(rows)
ROB = pd.concat(rob); ROB.round(5).to_csv(H / 'fig4_per_split.csv', index=False)

rng = np.random.default_rng(0); B = 2000
groups = np.array(sorted(set(A.group_id)))
boot = {m: np.empty((B, 3)) for m in MODELS}; bl = np.empty(B)
seed_frames = {m: {s: z.reset_index(drop=True) for s, z in J[m].groupby('seed')} for m in MODELS}
pre = {m: {s: z.groupby('group_id').indices for s, z in seed_frames[m].items()} for m in MODELS}
LK = LK[LK.fold.isin(set().union(*[set(J[m].split) for m in MODELS]))].reset_index(drop=True)   # ungrouped splits with runs
lk_idx = LK.groupby('group_id').indices
LKY, LKP = LK.y_true.values, LK.lookup_frac_hydrophilic.values
def auc(y, p):
    """ROC-AUC, or NaN when only one class is present."""
    return roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan
for t in range(B):
    draw = rng.choice(groups, len(groups), replace=True)
    for m in MODELS:
        acc = {('a', 0): [], ('a', 1): [], ('b', 0): [], ('b', 1): []}
        for s, z in seed_frames[m].items():
            idx = np.concatenate([pre[m][s][g] for g in draw if g in pre[m][s]])
            x = z.iloc[idx]
            for lv, nm in ((False, 'a'), (True, 'b')):
                xx = x[x.leak == lv]; y = xx.y_true.values
                acc[(nm, 0)].append(auc(y, xx.score_r.values)); acc[(nm, 1)].append(auc(y, xx.score_g.values))
        da = np.nanmean(acc[('a', 0)]) - np.nanmean(acc[('a', 1)]); db = np.nanmean(acc[('b', 0)]) - np.nanmean(acc[('b', 1)])
        boot[m][t] = (da, db, db - da)
    li = np.concatenate([lk_idx[g] for g in draw if g in lk_idx]); bl[t] = auc(LKY[li], LKP[li])
    if t % 500 == 0:
        print('boot', t, flush=True)
for m in MODELS:
    lo, hi = np.nanpercentile(boot[m], [2.5, 97.5], axis=0)
    i = R.model == m
    for c, l, h in zip(('delta_a', 'delta_b', 'delta_b_minus_a'), lo, hi):
        R.loc[i, c + '_ci_lo'] = l; R.loc[i, c + '_ci_hi'] = h
    R.loc[i, 'p_boot_b_minus_a'] = min(1, 2 * min((boot[m][:, 2] <= 0).mean(), (boot[m][:, 2] >= 0).mean()))
for m in MODELS:
    p = ROB[ROB.model == m]; i = R.model == m
    for c in ('delta_a', 'delta_b', 'delta_b_minus_a'):
        d = p[c].values; Jn = len(d)
        R.loc[i, c + '_splitmean'] = d.mean(); R.loc[i, c + '_splits_positive'] = f'{(d > 0).sum()}/{Jn}'
        if Jn > 1:
            se = np.sqrt((1 / Jn + .2 / .7) * d.var(ddof=1)); T975 = stats.t.ppf(.975, Jn - 1)
            R.loc[i, c + '_splitmean_p_nb'] = 2 * stats.t.sf(abs(d.mean() / se), Jn - 1)
            R.loc[i, c + '_splitmean_ci_lo'] = d.mean() - T975 * se; R.loc[i, c + '_splitmean_ci_hi'] = d.mean() + T975 * se
R.round(4).to_csv(H / 'fig4_delta_ci.csv', index=False)
pd.set_option('display.width', 250)
print(R[['model', 'n_a', 'n_b', 'delta_a', 'delta_a_ci_lo', 'delta_a_ci_hi', 'delta_b', 'delta_b_ci_lo', 'delta_b_ci_hi',
         'delta_b_minus_a', 'delta_b_minus_a_ci_lo', 'delta_b_minus_a_ci_hi']].round(3).to_string(index=False))

# each MOF counted once (pooled over the ungrouped splits)
try:
    S = pd.read_csv(RR / 'main_results/main_comparison/ungrouped_vs_grouped.csv'); S = S[(S.set == 'material') & (S.metric == 'auc')]
    once = pd.DataFrame(dict(model=S.A.str.split(' | ', regex=False).str[0], n_mof=S.n, n_splits=S.n_splits, auc_ungrouped_split_mean=S.fold_mean_a,
                            auc_group_split_mean=S.fold_mean_b, diff_split_mean=S.diff_fold, p_nb_split_mean=S.p_t_fold,
                            diff_each_MOF_once=S.diff_pooled, ci_lo=S.ci_lo, ci_hi=S.ci_hi, p_boot=S.p_boot))
    once.round(4).to_csv(H / 'each_mof_once.csv', index=False); print(once.round(3).to_string(index=False))
except (pd.errors.EmptyDataError, FileNotFoundError):
    print('ungrouped_vs_grouped.csv missing: run main_results/main_comparison/compare_models.py first')

# look-up baseline
lo, hi = np.nanpercentile(bl, [2.5, 97.5])
rows = [dict(model='Look-up (same-group train+val hydrophilic fraction)', n_units=len(LK), auc=roc_auc_score(LKY, LKP), ci_lo=lo, ci_hi=hi)]
for m in MODELS:
    j = J[m][J[m].leak]
    rows.append(dict(model=f'{m}, ungrouped', n_units=int(len(j) / 3), auc=float(np.mean([roc_auc_score(z.y_true, z.score_r) for _, z in j.groupby('seed')]))))
    rows.append(dict(model=f'{m}, group-based', n_units=int(len(j) / 3), auc=float(np.mean([roc_auc_score(z.y_true, z.score_g) for _, z in j.groupby('seed')]))))
pd.DataFrame(rows).round(4).to_csv(H / 'lookup_vs_models.csv', index=False)
print(pd.DataFrame(rows).round(4).to_string(index=False))
