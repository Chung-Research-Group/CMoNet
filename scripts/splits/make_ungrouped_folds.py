#!/usr/bin/env python3
"""Random (group-ignoring) 5-fold CV for section 3.4. Same as cv5/make_folds.py except
StratifiedGroupKFold -> StratifiedKFold (y = structure label, groups ignored), shuffle=True, random_state=42.
Test fold: n_splits=5. Validation: n_splits=8 on the remaining structures, first piece. Same row order and output format.
Also writes group_overlap.csv: test structures whose group_id also appears in train (or val) of the same fold.
Usage: make_ungrouped_folds.py [outdir]   (default data/splits/rebuild/ungrouped; paper splits: data/splits/ungrouped)
group_overlap.csv uses the previous groups (data/splits/legacy); leakage_ungrouped.py gives the overlap under the new groups."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, sklearn
from sklearn.model_selection import StratifiedKFold

PKG = legacy('MEFNet_package')
SRC = PKG / 'data/splits/legacy'
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else PKG / 'data/splits/rebuild/ungrouped'
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42

a = pd.read_csv(SRC / 'split_assignment_old.csv')   # row order (and previous group ids for group_overlap.csv)
base = json.loads((SRC / 'split.json').read_text())
ids, y, g = a['coreid'].to_numpy(), a['KH_Label_binary'].to_numpy(), a['group_id'].to_numpy()
grp = dict(zip(ids, g))
rows = []
outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
for k, (rest, test) in enumerate(outer.split(np.zeros(len(y)), y)):
    inner = StratifiedKFold(n_splits=8, shuffle=True, random_state=SEED)
    tr, va = next(inner.split(np.zeros(len(rest)), y[rest]))
    s = {'train': ids[rest[tr]].tolist(), 'val': ids[rest[va]].tolist(), 'test': ids[test].tolist()}
    meta = {key: base[key] for key in ('seed', 'label_cols', 'group_key', 'topology_unknown',
                                       'n_structures', 'n_groups', 'n_duplicates')}
    meta.update(ratio='70:10:20 (5-fold test; 1/8 of the rest as val)', stratify='structure_label',
                stratify_on='KH_Label_binary', grouping='none (random StratifiedKFold)', fold=k, n_folds=5,
                sklearn_version=sklearn.__version__, counts={n: len(v) for n, v in s.items()})
    (OUT / f'split_fold{k}.json').write_text(json.dumps({**meta, **s}, indent=1))
    gtr = {grp[m] for m in s['train']}; gtv = gtr | {grp[m] for m in s['val']}
    te = s['test']; tg = {grp[m] for m in te}
    rows.append(dict(fold=k, n_test=len(te), n_test_groups=len(tg),
        test_struct_group_in_train=sum(grp[m] in gtr for m in te),
        test_struct_group_in_trainval=sum(grp[m] in gtv for m in te),
        test_groups_in_train=len(tg & gtr)))
    print(k, meta['counts'])
d = pd.DataFrame(rows)
d['frac_struct_in_train'] = (d.test_struct_group_in_train / d.n_test).round(4)
d['frac_struct_in_trainval'] = (d.test_struct_group_in_trainval / d.n_test).round(4)
d['frac_groups_in_train'] = (d.test_groups_in_train / d.n_test_groups).round(4)
d.to_csv(OUT / 'group_overlap.csv', index=False)
print(d.to_string(index=False))
t = d.sum(numeric_only=True)
print(f"all folds: test structures whose group is in train = {int(t.test_struct_group_in_train)}/{int(t.n_test)} "
      f"({t.test_struct_group_in_train/t.n_test:.4f}); in train+val = {t.test_struct_group_in_trainval/t.n_test:.4f}")
