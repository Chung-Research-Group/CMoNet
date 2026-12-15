#!/usr/bin/env python3
"""Table S22 control: models trained on the older MOFs and tested on held-out older MOFs (old -> old) and on the newer
MOFs of the deposition-year split (old -> new); Graph only trained and tested on the newer MOFs (new -> new).

A MOF is a (group_id, y_true) pair within each evaluation set; score = mean predicted log10 K_H.
old -> old / old -> new: runs results/runs/time_split_control/old/<model>/old_<model>_s<seed>, test structures test_old /
test_new of split_old.json; ROC-AUC per seed, seed mean, difference with a bootstrap 95% interval (2,000 draws, rng 0,
the MOFs of each evaluation set drawn independently, the same draw for the three seeds).
new -> new: results/runs/time_split_control/new/graphonly/new{k}_graphonly_s<seed>; fold value = seed mean; mean (SD) over
the five folds and the ROC-AUC pooled over the five test folds (seed-mean scores).
Outputs (analysis/generalization/time_split_control/): old_old_vs_old_new.csv, old_per_seed.csv, new_new_graphonly_per_fold.csv,
new_new_graphonly_summary.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import DATA, ROOT, auc_fast, out_dir  # noqa: E402

H = out_dir('generalization/time_split_control')
RT = ROOT / 'results/runs/time_split_control'
sp = json.loads((DATA / 'splits/time_split_control/split_old.json').read_text())
SETS = {'old': set(sp['test_old']), 'new': set(sp['test_new'])}
MOD = {'CMoNet (GCCA)': 'gcca', 'Graph only': 'graphonly', 'Graph only w/o charge': 'graphonly_nochg', 'CGCNN': 'cgcnn',
       'PMTransformer': 'pmt'}
SEEDS = (22, 32, 42)
rng = np.random.default_rng(0)
NB = 2000


def mat(d):
    """MOF scores of one evaluation set."""
    d = d.assign(y_true=(d.log10_KH_true > -3).astype(int))
    return d.groupby(['group_id', 'y_true'], as_index=False).log10_KH_pred.mean()


rows, per = [], []
for lab, m in MOD.items():
    P = {}
    for s in SEEDS:
        d = pd.read_csv(RT / f'old/{m}/old_{m}_s{s}/test_predictions.csv')
        P[s] = {k: mat(d[d.mof_id.isin(v)]) for k, v in SETS.items()}
        per.append(dict(model=lab, seed=s, **{f'auc_{k}': roc_auc_score(x.y_true, x.log10_KH_pred) for k, x in P[s].items()},
                        **{f'n_units_{k}': len(x) for k, x in P[s].items()},
                        **{f'n_struct_{k}': int(d.mof_id.isin(v).sum()) for k, v in SETS.items()}))
    A = {k: np.mean([roc_auc_score(P[s][k].y_true, P[s][k].log10_KH_pred) for s in SEEDS]) for k in SETS}
    piv = {k: pd.concat([P[s][k].set_index(['group_id', 'y_true']).log10_KH_pred.rename(s) for s in SEEDS], axis=1) for k in SETS}
    assert all(not v.isna().any().any() for v in piv.values())
    bd = []
    for _ in range(NB):
        a = {}
        for k, v in piv.items():
            i = rng.integers(0, len(v), len(v))
            y = v.index.get_level_values('y_true').values[i]
            X = v.values[i]
            a[k] = np.mean([auc_fast(y, X[:, j]) for j in range(3)])
        bd.append(a['old'] - a['new'])
    rows.append(dict(model=lab, n_seeds=3, auc_old_old=A['old'], auc_old_new=A['new'], diff_old_minus_new=A['old'] - A['new'],
                     boot_ci95_lo=np.percentile(bd, 2.5), boot_ci95_hi=np.percentile(bd, 97.5),
                     n_units_old=len(piv['old']), n_units_new=len(piv['new'])))
pd.DataFrame(rows).to_csv(H / 'old_old_vs_old_new.csv', index=False)
pd.DataFrame(per).to_csv(H / 'old_per_seed.csv', index=False)
nn, pool = [], []
for k in range(5):
    a = []
    for s in SEEDS:
        x = mat(pd.read_csv(RT / f'new/graphonly/new{k}_graphonly_s{s}/test_predictions.csv'))
        a.append(roc_auc_score(x.y_true, x.log10_KH_pred))
        pool.append(x.assign(fold=k, seed=s))
    nn.append(dict(fold=k, n_seeds=len(a), auc_seed_mean=np.mean(a), **{f'auc_s{s}': v for s, v in zip(SEEDS, a)}))
N = pd.DataFrame(nn)
N.to_csv(H / 'new_new_graphonly_per_fold.csv', index=False)
Q = pd.concat(pool).groupby(['fold', 'group_id', 'y_true'], as_index=False).log10_KH_pred.mean()
s = dict(mean=N.auc_seed_mean.mean(), sd=N.auc_seed_mean.std(), pooled=roc_auc_score(Q.y_true, Q.log10_KH_pred), n_units_pooled=len(Q))
(H / 'new_new_graphonly_summary.json').write_text(json.dumps(s, indent=1))
print(pd.DataFrame(rows).round(4).to_string(index=False))
print(s)
