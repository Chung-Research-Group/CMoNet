#!/usr/bin/env python3
"""withOMS step 3 check: 5 of the 65 rebuilt from the withOMS bundle CIFs (make_graphs_B.py, generate_grids_fixed05.py,
same settings as code/b3_make65.sh) vs features_65/{graphs,grids_fixed05}: all npz arrays (timing fields
gen_seconds/cpu_seconds excluded, as code/b2_compare_repro3.py), max |diff| and exact equality.
Output: withOMS_check/c3_repro5.csv"""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
from pathlib import Path
import numpy as np, pandas as pd
S = legacy('revision/stageB_input'); D = S / 'withOMS_check/repro5'
IDS = (D / 'ids5.txt').read_text().split(); SKIP = {'gen_seconds', 'cpu_seconds'}; rows = []
for i in IDS:
    for kind, ref, new in (('graph', S / 'features_65/graphs', D / 'graphs'), ('grid', S / 'features_65/grids_fixed05', D / 'grids_fixed05')):
        za, zb = np.load(ref / f'{i}.npz', allow_pickle=True), np.load(new / f'{i}.npz', allow_pickle=True)
        ka, kb = set(za.files) - SKIP, set(zb.files) - SKIP
        if ka != kb:
            rows.append(dict(kind=kind, id=i, key='KEYS', equal=False, max_abs_diff=f'{sorted(ka ^ kb)}')); continue
        for k in sorted(ka):
            a, b = np.asarray(za[k]), np.asarray(zb[k])
            if a.shape != b.shape:
                rows.append(dict(kind=kind, id=i, key=k, equal=False, max_abs_diff='shape differs')); continue
            eq = bool(np.array_equal(a, b, equal_nan=a.dtype.kind == 'f'))
            d = float(np.nanmax(np.abs(a.astype(np.float64) - b.astype(np.float64)))) if a.dtype.kind in 'fiub' and a.size else (0.0 if eq else 'differs')
            rows.append(dict(kind=kind, id=i, key=k, shape=a.shape, equal=eq, max_abs_diff=d))
R = pd.DataFrame(rows); R.to_csv(S / 'withOMS_check/c3_repro5.csv', index=False)
print(R.to_string(index=False)); print('ALL EQUAL' if R.equal.all() else 'MISMATCH')
