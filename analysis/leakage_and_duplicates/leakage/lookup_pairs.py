#!/usr/bin/env python3
"""Test MOFs of the ungrouped splits and their duplicates in training (input of the look-up baseline of Figure 4).

For each ungrouped split f and test MOF (f, group_id g, y_true): leak = group g has structures outside the test set of
split f (in training or validation); lookup_frac_hydrophilic = share of hydrophilic structures of group g in the training
and validation sets of split f. Output: analysis/leakage_and_duplicates/leakage/lookup_pairs.csv
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import GID as gid, GSIZE as gsize, LAB as lab, UNGD, out_dir   # noqa: E402

OUT = out_dir('leakage_and_duplicates/leakage')
look = []
for f in range(5):
    sp = json.loads((UNGD / f'split_fold{f}.json').read_text())
    seen = pd.DataFrame({'mof_id': sp['train'] + sp['val']}); seen['g'] = seen.mof_id.map(gid); seen['y'] = seen.mof_id.map(lab)
    frac = seen.groupby('g').y.agg(['mean', 'size'])
    te = pd.DataFrame({'mof_id': sp['test']}); te['g'] = te.mof_id.map(gid); te['y_true'] = te.mof_id.map(lab)
    assert te.g.notna().all() and te.y_true.notna().all()
    cnt = te.groupby('g').size()
    u = te.groupby(['g', 'y_true'], as_index=False).size().rename(columns={'size': 'n_test_structures'})
    u['fold'] = f
    u['leak'] = [gsize[g] - cnt[g] > 0 for g in u.g]
    u['lookup_frac_hydrophilic'] = [frac.loc[g, 'mean'] if g in frac.index else np.nan for g in u.g]
    u['n_trainval_same_group'] = [int(frac.loc[g, 'size']) if g in frac.index else 0 for g in u.g]
    look.append(u)
L = pd.concat(look, ignore_index=True)
assert (L.leak == L.lookup_frac_hydrophilic.notna()).all()
L.to_csv(OUT / 'lookup_pairs.csv', index=False)
print(len(L), 'pairs,', int(L.leak.sum()), 'with a same-group duplicate in train+val')
