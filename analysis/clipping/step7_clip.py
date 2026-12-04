#!/usr/bin/env python3
"""Instruction 20 step 7 summary: Graph only trained on log10 K_H clipped to [-6, 0] (stageB/runs/clip6_0/
graphonly_clip_f<k>_s<seed>, target_v3_clip6_0.csv, T4 params) vs the normal stage B Graph only (runs/group/abl_graphonly).
Material level (groups_2676, y_true at -3), score = predicted log10 K_H, ROC-AUC per run -> seed mean per split; table of
the split values, mean (SD), difference clip - normal per split and mean, splits won, NB p (1/J + 0.2/0.7, df J-1; for
information only, no rule). MAE / RMSE are computed against the UNclipped true log10 K_H (target_v3.csv) for both
(the stored log10_KH_true of the clip runs is the clipped target); MAE vs the clipped target is given as well.
Splits enter only when both have 3 seeds."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(legacy('revision/stageB/analysis_gcca')))
from common_B import KH, collect, complete_folds, mat_metrics, nb, out_dir   # noqa: E402

O = out_dir('clipping')
clip, _ = collect('clip6_0', 'graphonly_clip', label='Graph only, clipped [-6, 0]')
norm, _ = collect('group', 'abl_graphonly', label='Graph only')
ks = sorted(set(complete_folds(clip)) & set(complete_folds(norm)))
if not ks:
    msg = 'step 7: no split with all 3 seeds of both the clipped and the normal Graph only'
    (O / 'step7_summary.md').write_text(msg + '\n'); print(msg); sys.exit(0)
rows = []
for lab, got in (('clip [-6, 0]', clip), ('normal', norm)):
    for (k, s), d in got.items():
        if k in ks:
            r = mat_metrics(d.assign(log10_KH_true=d.mof_id.map(KH)))
            rows.append(dict(model=lab, fold=k, seed=s, auc=r['auc'], acc=r['acc'], mcc=r['mcc'], mae_unclipped=r['mae'],
                             rmse_unclipped=r['rmse'], spearman_unclipped=r['spearman'], mae_stored_target=mat_metrics(d)['mae']))
R = pd.DataFrame(rows); R.to_csv(O / 'step7_per_run.csv', index=False)
fm = R.groupby(['model', 'fold']).mean(numeric_only=True).drop(columns='seed')
a, b = fm.loc['clip [-6, 0]'], fm.loc['normal']
t = nb(a['auc'], b['auc'], 'Graph only clip [-6, 0]', 'Graph only')
per = pd.DataFrame({'clip [-6, 0]': a['auc'], 'normal': b['auc'], 'diff (clip - normal)': a['auc'] - b['auc']})
per.index = [f'Split {k + 1}' for k in per.index]
per.loc['mean'] = per.mean(); per.loc['SD'] = per.iloc[:-1].std()
S = fm.groupby('model').agg(['mean', 'std']); S.columns = [f'{x}_{y}' for x, y in S.columns]
S.round(4).to_csv(O / 'step7_summary_numeric.csv'); per.round(4).to_csv(O / 'step7_auc_per_split.csv')
md = ['# Step 7: Graph only, log10 K_H clipped to [-6, 0] vs normal Graph only (stage B regression)', '',
      f'Splits used: {", ".join(str(k + 1) for k in ks)} ({len(ks)}/5).', '', '## ROC-AUC per split (seed mean)', '', per.round(4).to_markdown(), '',
      f"Difference clip - normal: {t['mean_diff']:+.4f}, clip higher in {t['n_A_better']} splits, NB p {t['nb_p']:.4f} (information only).", '',
      '## Other metrics (mean (SD) over splits; MAE / RMSE / Spearman vs the unclipped log10 K_H)', '',
      S[[c for c in S.columns if c.split('_')[0] in ('acc', 'mcc', 'mae', 'rmse', 'spearman')]].round(3).reset_index().to_markdown(index=False)]
(O / 'step7_summary.md').write_text('\n'.join(md) + '\n'); print('\n'.join(md))
