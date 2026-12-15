#!/usr/bin/env python3
"""Table S12 rows "Grid with the accessibility mask only": mask-grid models against w/o charge (GCCA) and Graph only
w/o charge.

Runs: results/runs/mask_grid/maskgrid_f<k>_s<seed> (patch target: mean over the accessible points, i.e. 1) and
results/runs/mask_grid_all_points/maskgrid_allpoints_f<k>_s<seed> (patch target: mean over all 125 points).
A MOF is a (group_id, y_true) pair with the mean predicted log10 K_H of its structures (hydrophilic if >= -3); per run
metrics -> seed mean per split -> mean (SD) over the splits. Comparisons: mean difference of the split values, splits in
which the first model is higher, corrected resampled t-test, bootstrap over splits and MOFs (common.boot_metrics; 2,000
draws, rng 0).
Outputs (analysis/model_choices/mask_grid/): per_run.csv, summary.csv, table_s12_rows.csv
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import common as C  # noqa: E402

O = C.out_dir('model_choices/mask_grid')
MET = ['auc', 'acc', 'mcc', 'rec1']
NAME = {'auc': 'ROC-AUC', 'acc': 'Accuracy', 'mcc': 'MCC', 'rec1': 'Recall (hydrophilic)'}
M1, M2, BA, BB = 'Mask-only grid', 'Mask-only grid (all points)', 'w/o charge (GCCA)', 'Graph only w/o charge'
LONG = {M1: 'Mask-only grid (patch target: accessible mean = 1)', M2: 'Mask-only grid (all points; patch target: 125-point mean)'}
M = {M1: C.collect('../mask_grid', 'maskgrid')[0], M2: C.collect('../mask_grid_all_points', 'maskgrid_allpoints')[0],
     BA: C.collect('group', 'abl_nochg_gcca')[0], BB: C.collect('group', 'abl_graphonly_nochg')[0]}
assert all(len(g) == 15 for g in M.values())
PR = []
for m, g in M.items():
    for (k, s), d in sorted(g.items()):
        q = C.mat(d)
        x = C.metrics(q.y_true, q.score, None, thr=C.THR)
        PR.append(dict(model=m, split=k + 1, seed=s, n_mof=len(q), **{c: x[c] for c in MET},
                       pred_hydrophilic_pct=100 * x['pred_hydrophilic_frac']))
PR = pd.DataFrame(PR)
PR.to_csv(O / 'per_run.csv', index=False)
SP = PR.groupby(['model', 'split'])[MET].mean()
rows, s12 = [], []
for m in M:
    x = SP.loc[m]
    rows.append(dict(row='summary', model=LONG.get(m, m), **{c: f'{x[c].mean():.3f} ({x[c].std(ddof=1):.3f})' for c in MET},
                     **{f'auc_split{k}': round(x.auc[k + 1], 4) for k in C.FOLDS}))
for a, b in [(M1, BA), (M2, BA), (M1, BB), (M2, BB), (M2, M1)]:
    ci = C.boot_metrics(C.mat_scores(M[a]), C.mat_scores(M[b]), C.THR, C.THR)
    for c in MET:
        t = C.nb(SP.loc[a][c], SP.loc[b][c], a, b)
        d = [round(t[f'diff_fold{k + 1}'], 4) for k in C.FOLDS]
        rows.append(dict(row='comparison', model=f'{a} - {b}', metric=c, mean_diff=round(t['mean_diff'], 4),
                         splits_first_higher=t['n_A_better'], nb_p=round(t['nb_p'], 4), boot_ci95=f'{ci[c][0]:+.3f} to {ci[c][1]:+.3f}',
                         nb_ci95=f'{t["ci95_lo"]:+.3f} to {t["ci95_hi"]:+.3f}', **{f'diff_split{k}': d[k] for k in C.FOLDS}))
        if b != M1:
            s12.append(dict(A=a, B=b, metric=NAME[c], mean_A=round(t['mean_A'], 4), mean_B=round(t['mean_B'], 4),
                            mean_diff=round(t['mean_diff'], 4), splits_A_higher=t['n_A_better'], nb_p=round(t['nb_p'], 4),
                            boot_ci95_lo=round(ci[c][0], 4), boot_ci95_hi=round(ci[c][1], 4),
                            cell=f"{t['mean_diff']:+.3f} ({t['n_A_better'].split('/')[0]}; {t['nb_p']:.3f}) [{ci[c][0]:+.3f}, {ci[c][1]:+.3f}]",
                            **{f'diff_split{k + 1}': d[k] for k in C.FOLDS}))
pd.DataFrame(rows).to_csv(O / 'summary.csv', index=False)
S12 = pd.DataFrame(s12)
S12['o'] = S12.A.map({M1: 0, M2: 1}) * 2 + S12.B.map({BA: 0, BB: 1})
S12 = S12.sort_values('o', kind='stable').drop(columns='o')
S12.to_csv(O / 'table_s12_rows.csv', index=False)
print(S12[['A', 'B', 'metric', 'cell']].to_string(index=False))
