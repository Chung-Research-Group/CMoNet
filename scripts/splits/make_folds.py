#!/usr/bin/env python3
"""Group-based 5-fold CV splits, built the way split_dataset.py built split.json:
StratifiedGroupKFold on structure rows (y = structure label, groups = group_id), shuffle=True, random_state=42.
Test fold: n_splits=5. Validation: n_splits=8 on the remaining structures, first piece. Output format follows split.json.
Package copy of cv5_new/make_folds_new.py: groups from data/splits/split_assignment_new.csv.
Usage: make_folds.py [outdir]   (default data/splits/rebuild/group; the paper splits are data/splits/group)"""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, sklearn
from sklearn.model_selection import StratifiedGroupKFold

PKG = legacy('MEFNet_package')
SRC = PKG / 'data/splits/legacy'      # split.json of the previous grouping: only its metadata fields are copied
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else PKG / 'data/splits/rebuild/group'
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42

a = pd.read_csv(PKG / 'data/splits/split_assignment_new.csv')     # same row order as the previous group file
base = json.loads((SRC / 'split.json').read_text())
ids, y, g = a['coreid'].to_numpy(), a['KH_Label_binary'].to_numpy(), a['group_id'].to_numpy()

outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
for k, (rest, test) in enumerate(outer.split(np.zeros(len(y)), y, groups=g)):
    inner = StratifiedGroupKFold(n_splits=8, shuffle=True, random_state=SEED)
    tr, va = next(inner.split(np.zeros(len(rest)), y[rest], groups=g[rest]))
    s = {'train': ids[rest[tr]].tolist(), 'val': ids[rest[va]].tolist(), 'test': ids[test].tolist()}
    meta = {key: base[key] for key in ('seed', 'label_cols', 'group_key', 'topology_unknown',
                                       'n_structures', 'n_groups', 'n_duplicates')}
    meta.update(group_key='metal|MOFid-v1 linker / MOFid-v2 linker / reduced formula|CrystalNets 1.2.0 SingleNodes (crystalnets/final)',
                topology_unknown='none (CrystalNets for all)', group_file='cv5_new/split_assignment_new.csv',
                n_groups=int(a['group_id'].nunique()), n_duplicates=int(len(a) - a['group_id'].nunique()))
    meta.update(ratio='70:10:20 (5-fold test; 1/8 of the rest as val)', stratify='structure_label',
                stratify_on='KH_Label_binary', fold=k, n_folds=5,
                sklearn_version=sklearn.__version__, counts={n: len(v) for n, v in s.items()})
    (OUT / f'split_fold{k}.json').write_text(json.dumps({**meta, **s}, indent=1))
    print(k, meta['counts'])
