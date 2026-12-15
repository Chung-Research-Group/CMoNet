#!/usr/bin/env python3
"""Graph only trained on log10 K_H clipped to [-6, 0] (results/runs/regression/clip6_0, data/target_clip6_0.csv) against
the Graph only of the grouped splits (results/runs/regression/group/abl_graphonly).
Per MOF, score = predicted log10 K_H; ROC-AUC per run -> seed mean per split; difference per split and corrected t-test
(for information). MAE, RMSE and Spearman against the unclipped log10 K_H for both (the stored log10_KH_true of the
clipped runs is the clipped target); MAE against the clipped target as well.
Outputs (analysis/model_choices/clipping/): per_run.csv, auc_per_split.csv, summary_numeric.csv
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import KH, collect, complete_folds, mat_metrics, nb, out_dir   # noqa: E402

O = out_dir('model_choices/clipping')
clip, _ = collect('clip6_0', 'graphonly_clip', label='Graph only, clipped [-6, 0]')
norm, _ = collect('group', 'abl_graphonly', label='Graph only')
ks = sorted(set(complete_folds(clip)) & set(complete_folds(norm)))
assert len(ks) == 5
rows = []
for lab, got in (('clip [-6, 0]', clip), ('normal', norm)):
    for (k, s), d in got.items():
        if k in ks:
            r = mat_metrics(d.assign(log10_KH_true=d.mof_id.map(KH)))
            rows.append(dict(model=lab, fold=k, seed=s, auc=r['auc'], acc=r['acc'], mcc=r['mcc'], mae_unclipped=r['mae'],
                             rmse_unclipped=r['rmse'], spearman_unclipped=r['spearman'], mae_stored_target=mat_metrics(d)['mae']))
R = pd.DataFrame(rows); R.to_csv(O / 'per_run.csv', index=False)
fm = R.groupby(['model', 'fold']).mean(numeric_only=True).drop(columns='seed')
a, b = fm.loc['clip [-6, 0]'], fm.loc['normal']
t = nb(a['auc'], b['auc'], 'Graph only clip [-6, 0]', 'Graph only')
per = pd.DataFrame({'clip [-6, 0]': a['auc'], 'normal': b['auc'], 'diff (clip - normal)': a['auc'] - b['auc']})
per.index = [f'Split {k + 1}' for k in per.index]
per.loc['mean'] = per.mean(); per.loc['SD'] = per.iloc[:-1].std()
S = fm.groupby('model').agg(['mean', 'std']); S.columns = [f'{x}_{y}' for x, y in S.columns]
S.round(4).to_csv(O / 'summary_numeric.csv')
per.round(4).to_csv(O / 'auc_per_split.csv')
print(per.round(4).to_string())
print(f"clip - normal: {t['mean_diff']:+.4f} ({t['n_A_better']}, p {t['nb_p']:.4f})")
