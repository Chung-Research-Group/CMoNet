#!/usr/bin/env python3
"""R53 look-up pairs (stage B copy of the look-up part of revision/code/r53_lookup.py, which wrote
revision/R53_lookup/lookup_pairs.csv used by the v3 R15 and R47 scripts). Changes only: stage B ungrouped splits
(stageB_input/split_other/ungrouped), groups_2676 on the 2,674 structures (group size = dataset structures), labels_v3.
For each ungrouped split f, test material-split pairs (f, group_id g, y_true); 'leak' = group g has structures outside the
test set of split f (in train or val); look-up score = hydrophilic fraction of the group-g structures in train + val of split f.
Output: $STAGEB_OUT/leakage/lookup_pairs.csv (columns as the original: g, y_true, n_test_structures, fold,
leak, lookup_frac_hydrophilic, n_trainval_same_group)."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(legacy('revision/stageB/analysis_gcca')))
from common_B import GID as gid, GSIZE as gsize, LAB as lab, UNGD, out_dir   # noqa: E402

OUT = out_dir('leakage')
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
