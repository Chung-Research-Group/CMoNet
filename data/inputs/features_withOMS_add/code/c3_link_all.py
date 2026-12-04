#!/usr/bin/env python3
"""withOMS step 3b: combined symlink dirs for the 5,132: graphs_all/, grids_all/ (features_withOMS_add/).
  4,904 paper kept -> revision/R33_oms/{graphs,grids_fixed05}/<id>.npz (the R33 training dirs; themselves symlinks)
  65 noOMS added   -> features_65/{graphs,grids_fixed05}
  163 OMS added    -> features_withOMS_add/{graphs,grids_fixed05}
Checks: every link resolves; settings of the new grids (max spacing 0.5, probe, radii_source, ewald_config without the per-structure k-vector fields) and graph array
widths equal those of the R33 OMS grids/graphs (all 2,295 R33 OMS + all new). Output: withOMS_check/c3_link_summary.json"""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import json, os
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd
ROOT = legacy(''); S = ROOT / 'revision/stageB_input'; F = S / 'features_withOMS_add'; R33 = ROOT / 'revision/R33_oms'
W = S / 'withOMS_bundle/mefnet_v3_withOMS_add_20261126'
a = pd.read_csv(W / 'lists/added_228_withOMS_vs_paper.csv').set_index('coreid')
ids = pd.read_csv(F / 'labels_withOMS_5132.csv').mof_id.tolist(); assert len(ids) == 5132
src = {}
for i in ids:
    if i not in a.index:
        src[i] = ('paper', R33)
    elif a.in_v3_noOMS[i] == 1:
        src[i] = ('added65', S / 'features_65')
    else:
        src[i] = ('added163', F)
out = dict(sources=Counter(v[0] for v in src.values()))
for sub, rsub in (('graphs_all', 'graphs'), ('grids_all', 'grids_fixed05')):
    (F / sub).mkdir(exist_ok=True); n = 0
    for i in ids:
        s = src[i][1] / rsub / f'{i}.npz'; d = F / sub / f'{i}.npz'
        assert s.exists(), s
        if d.is_symlink():
            assert os.readlink(d) == str(s), d
        else:
            os.symlink(s, d)
        n += 1
    out[f'{sub}_n'] = len(list((F / sub).glob('*.npz'))); out[f'{sub}_all_resolve'] = all((F / sub / f'{i}.npz').resolve().is_file() for i in ids)
KEYS = ('spacing', 'probe', 'radii_source', 'ewald_config')
def gset(p):  # per-structure fields (spacing values, recip_hmax_used, n_kvectors) reduced to settings
    z = np.load(p, allow_pickle=True); e = json.loads(str(z['ewald_config'])); e.pop('recip_hmax_used'); e.pop('n_kvectors')
    return (f"spacing<=0.5:{bool((z['spacing'] <= 0.5 + 1e-9).all())}", float(z['probe']), str(z['radii_source']), json.dumps(e, sort_keys=True))
def gw(p):
    z = np.load(p); return (z['atom_fea'].shape[1], z['nbr_fea'].shape[1:], tuple(sorted(z.files)))
oms = sorted(p.stem for p in (R33 / 'grids_oms').glob('*.npz')); new = sorted(p.stem for p in (F / 'grids_fixed05').glob('*.npz'))
out['grid_settings_R33_oms'] = sorted(map(str, Counter(gset(R33 / 'grids_oms' / f'{i}.npz') for i in oms).items()))
out['grid_settings_new163'] = sorted(map(str, Counter(gset(F / 'grids_fixed05' / f'{i}.npz') for i in new).items()))
out['graph_widths_R33_oms'] = sorted(map(str, Counter(gw(R33 / 'graphs_oms' / f'{i}.npz') for i in oms).items()))
out['graph_widths_new163'] = sorted(map(str, Counter(gw(F / 'graphs' / f'{i}.npz') for i in new).items()))
out['grid_spacing_keys'] = list(KEYS)
json.dump(out, open(S / 'withOMS_check/c3_link_summary.json', 'w'), indent=1, default=str); print(json.dumps(out, indent=1, default=str))
