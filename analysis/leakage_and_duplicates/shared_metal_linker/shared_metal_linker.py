#!/usr/bin/env python3
"""Test MOFs that share the metal and linkers (MOFid-v1 SMILES part) with a training structure, against those that do not.

Key = SMILES part of MOFid-v1 (text before ' MOFid-v1'), split at '.', sorted. A test MOF (a (group_id, y_true) pair of
split k) is 'with' when any of its structures has a key that occurs among the training structures of split k ('train';
variant 'train+val' also counts validation). ROC-AUC per seed pooled over the splits, mean over seeds; intervals by the
bootstrap over duplicate groups (2,000 draws, default_rng(0)); with - without.
Inputs: analysis/main_results/predictions/predictions_group_cv.csv, data/filtered/mofid.csv. Outputs (analysis/leakage_and_duplicates/shared_metal_linker/):
material_flags.csv, auc.csv
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import PR, MOFID, CVD, GA, out_dir   # noqa: E402

H = out_dir('leakage_and_duplicates/shared_metal_linker')
F = pd.read_csv(MOFID, usecols=['coreid', 'mofid-v1'])
KEY = {c: '.'.join(sorted(str(v).split(' MOFid-v1')[0].strip().split('.'))) for c, v in zip(F.coreid, F['mofid-v1'])}
P = pd.read_csv(PR / 'predictions_group_cv.csv')
MODELS = [m for m in ['CMoNet (GCCA)', 'PMTransformer', 'CGCNN', 'MOFormer'] if (P.model == m).any()]
P = P[P.model.isin(MODELS)].copy(); P['key'] = P.mof_id.map(KEY); assert P.key.notna().all()
c3 = P.groupby(['model', 'split']).seed.nunique(); P = P.set_index(['model', 'split']).loc[lambda x: x.index.isin(c3[c3 == 3].index)].reset_index()
A = GA.set_index('coreid')
flags = []
for k in range(5):
    sp = json.load(open(CVD / f'split_fold{k}.json'))
    ktr = {KEY[c] for c in sp['train']}; ktv = ktr | {KEY[c] for c in sp['val']}
    t = pd.DataFrame(dict(mof_id=sp['test'])); t['key'] = t.mof_id.map(KEY)
    t['group_id'] = t.mof_id.map(A.group_id); t['y_true'] = t.mof_id.map(A.KH_Label_binary)
    t['in_train'] = t.key.isin(ktr); t['in_trainval'] = t.key.isin(ktv)
    m = t.groupby(['group_id', 'y_true']).agg(with_train=('in_train', 'any'), with_trainval=('in_trainval', 'any'), n_structures=('mof_id', 'size')).reset_index()
    m['split'] = k; flags.append(m)
FL = pd.concat(flags); FL.to_csv(H / 'material_flags.csv', index=False)
M = P.groupby(['model', 'split', 'seed', 'group_id', 'y_true'], as_index=False).score.mean().merge(FL, on=['split', 'group_id', 'y_true'])
rng = np.random.default_rng(0); B = 2000
groups = np.array(sorted(FL.group_id.unique()))
draws = [rng.choice(groups, len(groups), replace=True) for _ in range(B)]
out = []
for var in ('with_train', 'with_trainval'):
    for m in MODELS:
        x = M[M.model == m]
        if not len(x):
            continue
        frames = {s: z.reset_index(drop=True) for s, z in x.groupby('seed')}
        idx = {s: z.groupby('group_id').indices for s, z in frames.items()}
        def est(sel):
            """ROC-AUC of the MOFs with and without a shared metal and linker, and the difference (sel: bootstrap draw)."""
            r = {}
            for lv in (True, False):
                v = []
                for s, z in frames.items():
                    zz = z.iloc[sel[s]] if sel is not None else z
                    zz = zz[zz[var] == lv]; v.append(roc_auc_score(zz.y_true, zz.score))
                r[lv] = np.mean(v)
            return r[True], r[False], r[True] - r[False]
        obs = est(None)
        bt = np.array([est({s: np.concatenate([idx[s][g] for g in d if g in idx[s]]) for s in frames}) for d in draws])
        lo, hi = np.percentile(bt, [2.5, 97.5], axis=0)
        n1 = int(x[(x.seed == 22) & x[var]].shape[0]); n0 = int(x[(x.seed == 22) & ~x[var]].shape[0])
        out.append(dict(variant=var, model=m, splits=','.join(map(str, sorted(x.split.unique()))), n_with=n1, n_without=n0,
                        auc_with=obs[0], ci_with=f'[{lo[0]:.3f}, {hi[0]:.3f}]',
                        auc_without=obs[1], ci_without=f'[{lo[1]:.3f}, {hi[1]:.3f}]', diff_with_minus_without=obs[2],
                        diff_ci_lo=lo[2], diff_ci_hi=hi[2], hydrophilic_share_with=float(x[(x.seed == 22) & x[var]].y_true.mean()),
                        hydrophilic_share_without=float(x[(x.seed == 22) & ~x[var]].y_true.mean())))
pd.DataFrame(out).round(4).to_csv(H / 'auc.csv', index=False)
