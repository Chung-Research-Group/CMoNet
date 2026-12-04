#!/usr/bin/env python3
"""Instruction 36 R74 (b): which calculation gives 'group CV - time split' ROC-AUC ranges 0.05-0.13 and 0.04-0.11.
Read-only recalculation with stageB/analysis_gcca/common_B.py (material = (group_id, y_true), mean score over structures).
Per model (R49 time-split models; group-CV counterpart from GROUP_MODELS):
  A  table method: group CV (seed mean per split, mean over 5 splits) - time (mean over 3 seeds of the per-seed AUC)
  B  group CV as A - time AUC of the seed-mean (3-seed ensemble) material score
  C  group CV pooled (seed-mean scores, 5 test splits pooled, one AUC) - time ensemble (B)
  D  per seed: group CV for that seed (mean over 5 splits) - time AUC of that seed (min .. max over seeds)
  F  ungrouped CV (as A) - time (as A), models with ungrouped runs
  E  R64 (instr33/r64/old_old_vs_old_new.csv, old->old - old->new, seed mean) and the same with seed-mean scores
Output r74_timesplit.csv (per model) and r74_timesplit_ranges.csv (range of each method over model sets)."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(legacy('revision/stageB/analysis_gcca')))
import common_B as C
from sklearn.metrics import roc_auc_score
O = legacy('revision/stageB_final_gcca/instr36')
G = {'Graph only (PACMAN)': 'Graph only'}
rows = []
for m, (e, p) in C.TIME_MODELS.items():
    tg, tm = C.collect(e, p + '_time', folds=[None], quiet=True)
    gg, gm = C.collect(*C.GROUP_MODELS[G.get(m, m)], quiet=True)
    assert not tm and not gm, (m, tm, gm)
    tps = {s: C.metrics(C.mat(d).y_true, C.mat(d).score)['auc'] for (_, s), d in tg.items()}
    tq = pd.concat([C.mat(d).assign(seed=s) for (_, s), d in tg.items()]).groupby(['group_id', 'y_true'], as_index=False).score.mean()
    t_ens = roc_auc_score(tq.y_true, tq.score)
    per = pd.DataFrame([dict(k=k, s=s, auc=C.metrics(C.mat(d).y_true, C.mat(d).score)['auc']) for (k, s), d in gg.items()])
    g_tab = per.groupby('k').auc.mean().mean(); g_seed = per.groupby('s').auc.mean()
    gq = pd.concat([C.mat(d).assign(k=k) for (k, s), d in gg.items()]).groupby(['k', 'group_id', 'y_true'], as_index=False).score.mean()
    g_pool = roc_auc_score(gq.y_true, gq.score)
    dseed = [g_seed[s] - tps[s] for s in sorted(tps)]
    rows.append(dict(model=m, time_auc_seedmean=np.mean(list(tps.values())), time_auc_ensemble=t_ens, group_cv_auc=g_tab, group_cv_pooled=g_pool,
                     A_table=g_tab - np.mean(list(tps.values())), B_group_minus_time_ensemble=g_tab - t_ens,
                     C_pooled_minus_ensemble=g_pool - t_ens, D_per_seed_min=min(dseed), D_per_seed_max=max(dseed)))
T = pd.DataFrame(rows)
r64 = pd.read_csv(legacy('revision/stageB_final_gcca/instr33/r64/old_old_vs_old_new.csv')).set_index('model')
T['E_R64_old_old_minus_old_new'] = T.model.map(lambda m: r64.diff_old_minus_new.get(G.get(m, m) if G.get(m, m) in r64.index else m, np.nan))
def _ung(m):
    if m not in C.UNG_MODELS:
        return np.nan
    g, miss = C.collect(*C.UNG_MODELS[m], quiet=True); assert not miss
    per = pd.DataFrame([dict(k=k, s=s, auc=C.metrics(C.mat(d).y_true, C.mat(d).score)['auc']) for (k, s), d in g.items()])
    return per.groupby('k').auc.mean().mean()
T['ungrouped_cv_auc'] = T.model.map(_ung); T['F_ungrouped_minus_time'] = T.ungrouped_cv_auc - T.time_auc_seedmean
T.to_csv(O / 'r74_timesplit.csv', index=False)
sets = {'all 7 time-split models': list(T.model), 'without Descriptor RF and CMoNet (Mean) (5 graph/benchmark models)': [m for m in T.model if m not in ('Descriptor RF', 'CMoNet (Mean)')],
        'without Descriptor RF': [m for m in T.model if m != 'Descriptor RF']}
cols = ['A_table', 'B_group_minus_time_ensemble', 'C_pooled_minus_ensemble', 'E_R64_old_old_minus_old_new', 'F_ungrouped_minus_time']
R = []
for sn, ms in sets.items():
    x = T[T.model.isin(ms)]
    for c in cols:
        v = x[c].dropna()
        if len(v):
            R.append(dict(model_set=sn, method=c, n_models=len(v), lo=round(v.min(), 4), hi=round(v.max(), 4), range_2dp=f'{v.min():.2f}-{v.max():.2f}'))
    R.append(dict(model_set=sn, method='D_per_seed (min..max over seeds and models)', n_models=len(x), lo=round(x.D_per_seed_min.min(), 4),
                  hi=round(x.D_per_seed_max.max(), 4), range_2dp=f'{x.D_per_seed_min.min():.2f}-{x.D_per_seed_max.max():.2f}'))
pd.DataFrame(R).to_csv(O / 'r74_timesplit_ranges.csv', index=False)
pd.set_option('display.width', 250); print(T.round(4).to_string(index=False)); print(pd.DataFrame(R).to_string(index=False))
