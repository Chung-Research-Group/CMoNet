#!/usr/bin/env python3
"""Instruction 33 R64 evaluation (material unit = (group_id, y_true) inside each evaluation set, mean predicted log10 K_H;
ROC-AUC with y_true = log10 K_H > -3).
old->old : runs/old/<model>/r64old_<model>_s<seed>, test structures of split_old.json test_old (old held-out)
old->new : same runs, test structures test_new (= R49 test, 591 structures / 454 units)
Per model: AUC per seed, seed mean; difference old->old minus old->new; bootstrap 95 % CI of the difference: 2,000
resamples (rng 0) of the materials of each evaluation set independently (same draw for the 3 seeds), per seed AUC, seed
mean, difference; percentile interval.
new->new : Graph only, runs/new/graphonly/r64new{k}_graphonly_s<seed>, its own test fold; fold value = seed mean;
mean (SD) over 5 folds and, for reference, the pooled AUC over the 5 test folds (seed-mean material score)."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
H = legacy('revision/stageB_final_gcca/instr33') / 'r64'
sp = json.loads((H / 'splits/split_old.json').read_text()); SETS = {'old': set(sp['test_old']), 'new': set(sp['test_new'])}
MOD = {'CMoNet (GCCA)': 'gcca', 'Graph only': 'graphonly', 'Graph only w/o charge': 'graphonly_nochg', 'CGCNN': 'cgcnn', 'PMTransformer': 'pmt'}
SEEDS = (22, 32, 42); rng = np.random.default_rng(0); NB = 2000


def mat(d):
    d = d.assign(y_true=(d.log10_KH_true > -3).astype(int))
    return d.groupby(['group_id', 'y_true'], as_index=False).log10_KH_pred.mean()


def auc_fast(y, s):
    from scipy.stats import rankdata
    r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1; return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


rows, per = [], []
for lab, m in MOD.items():
    P = {}
    for s in SEEDS:
        f = H / f'runs/old/{m}/r64old_{m}_s{s}/test_predictions.csv'
        if not f.exists():
            print('[missing]', f); continue
        d = pd.read_csv(f); P[s] = {k: mat(d[d.mof_id.isin(v)]) for k, v in SETS.items()}
        per.append(dict(model=lab, seed=s, **{f'auc_{k}': roc_auc_score(x.y_true, x.log10_KH_pred) for k, x in P[s].items()},
                        **{f'n_units_{k}': len(x) for k, x in P[s].items()}, **{f'n_struct_{k}': int(d.mof_id.isin(v).sum()) for k, v in SETS.items()}))
    if len(P) < 3:
        rows.append(dict(model=lab, n_seeds=len(P), note='incomplete')); continue
    A = {k: np.mean([roc_auc_score(P[s][k].y_true, P[s][k].log10_KH_pred) for s in SEEDS]) for k in SETS}
    piv = {k: pd.concat([P[s][k].set_index(['group_id', 'y_true']).log10_KH_pred.rename(s) for s in SEEDS], axis=1) for k in SETS}
    assert all(not v.isna().any().any() for v in piv.values())
    bd = []
    for _ in range(NB):
        a = {}
        for k, v in piv.items():
            i = rng.integers(0, len(v), len(v)); y = v.index.get_level_values('y_true').values[i]; X = v.values[i]
            a[k] = np.mean([auc_fast(y, X[:, j]) for j in range(3)])
        bd.append(a['old'] - a['new'])
    rows.append(dict(model=lab, n_seeds=3, auc_old_old=A['old'], auc_old_new=A['new'], diff_old_minus_new=A['old'] - A['new'],
                     boot_ci95_lo=np.percentile(bd, 2.5), boot_ci95_hi=np.percentile(bd, 97.5), n_units_old=len(piv['old']), n_units_new=len(piv['new'])))
R = pd.DataFrame(rows); R.to_csv(H / 'old_old_vs_old_new.csv', index=False); pd.DataFrame(per).to_csv(H / 'old_per_seed.csv', index=False)
print(R.round(4).to_string(index=False))
nn, pool = [], []
for k in range(5):
    a = []
    for s in SEEDS:
        f = H / f'runs/new/graphonly/r64new{k}_graphonly_s{s}/test_predictions.csv'
        if f.exists():
            x = mat(pd.read_csv(f)); a.append(roc_auc_score(x.y_true, x.log10_KH_pred)); pool.append(x.assign(fold=k, seed=s))
    nn.append(dict(fold=k, n_seeds=len(a), auc_seed_mean=np.mean(a) if a else np.nan, **{f'auc_s{s}': v for s, v in zip(SEEDS, a)}))
N = pd.DataFrame(nn); N.to_csv(H / 'new_new_graphonly_per_fold.csv', index=False); print(N.round(4).to_string(index=False))
if pool:
    Q = pd.concat(pool).groupby(['fold', 'group_id', 'y_true'], as_index=False).log10_KH_pred.mean()
    s = dict(mean=N.auc_seed_mean.mean(), sd=N.auc_seed_mean.std(), pooled=roc_auc_score(Q.y_true, Q.log10_KH_pred), n_units_pooled=len(Q))
    (H / 'new_new_graphonly_summary.json').write_text(json.dumps(s, indent=1)); print(s)
