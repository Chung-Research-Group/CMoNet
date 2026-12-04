"""Compare regenerated grids with data/grids for every structure and check data/grids/_meta (phase 2).
Run from the package root:
  python -I code/3_features/check_all_grids.py <regen_dir_original_code> <regen_dir_cleaned_code> > results/analysis/check_all_grids.json
1. every .npy in each regenerated folder vs data/grids/<id>.npy: max |difference| (all 2,611; exact equality counted).
2. data/grids/_meta/<id>.json (made by the original grid code, so it records charge_source and include_lj):
   channel_names == [phi, Ex, Ey, Ez], charge_source == "cif", include_lj == false, recip_hmax == "auto",
   normalization present with 4 means and 4 stds; the stored (z-scored) .npy has channel mean ~0 and std ~1.
3. for 3 structures (fewest, median, most atoms) the raw grid (normalize=False, cleaned code) is recomputed and its
   channel means/stds are compared with the normalization values in _meta, and z-scoring it reproduces the .npy."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import json
import sys
from pathlib import Path

import numpy as np

PKG = legacy('MEFNet_package')
sys.path.insert(0, str(PKG / 'code/3_features'))
from physics.ewald_grid_generator import EwaldGridConfig, generate_grid_from_structure  # noqa: E402
from physics.cif_utils import load_structure_and_charges                                # noqa: E402

G = PKG / 'data/grids'; M = G / '_meta'
ids = sorted(p.stem for p in (PKG / 'data/cifs').glob('*.cif'))
out = {'n_structures': len(ids)}
for tag, d in (('original_code', Path(sys.argv[1])), ('cleaned_code', Path(sys.argv[2]))):
    diffs = {}
    for i in ids:
        f = d / f'{i}.npy'
        diffs[i] = float(np.abs(np.load(f) - np.load(G / f'{i}.npy')).max()) if f.exists() else None
    v = [x for x in diffs.values() if x is not None]
    out[tag] = dict(n_regenerated=len(v), n_missing=sum(x is None for x in diffs.values()), n_identical=sum(x == 0.0 for x in v),
                    max_abs_diff=max(v) if v else None, worst=sorted(((x, k) for k, x in diffs.items() if x), reverse=True)[:5])
bad, ch_mean, ch_std, vals = [], [], [], {}
for i in ids:
    m = json.loads((M / f'{i}.json').read_text())
    for k in ('charge_source', 'include_lj', 'recip_hmax'):
        vals.setdefault(k, {}).setdefault(str(m.get(k)), 0); vals[k][str(m.get(k))] += 1
    ok = (m.get('channel_names') == ['phi', 'Ex', 'Ey', 'Ez'] and m.get('charge_source') == 'cif' and m.get('include_lj') is False
          and len(m.get('normalization', {}).get('mean', [])) == 4 and len(m['normalization'].get('std', [])) == 4)
    g = np.load(G / f'{i}.npy')
    ch_mean.append(float(np.abs(g.reshape(4, -1).mean(1)).max())); ch_std.append(float(np.abs(g.reshape(4, -1).std(1) - 1).max()))
    if not ok:
        bad.append(i)
out['meta'] = dict(n_meta=len(list(M.glob('*.json'))), values=vals, structures_failing_checks=bad,
                   npy_max_abs_channel_mean=max(ch_mean), npy_max_abs_channel_std_minus_1=max(ch_std))
nat = {i: json.loads((M / f'{i}.json').read_text())['n_atoms'] for i in ids}
order = sorted(ids, key=lambda i: (nat[i], i))
samples = []
for i in (order[0], order[len(order) // 2], order[-1]):
    s, q = load_structure_and_charges(str(PKG / 'data/cifs' / f'{i}.cif'))
    raw, _ = generate_grid_from_structure(s, q, EwaldGridConfig(grid_size=30, alpha=0.25, real_nmax=1, recip_hmax='auto', normalize=False))
    m = json.loads((M / f'{i}.json').read_text())['normalization']
    mu, sd = raw.reshape(4, -1).mean(1), raw.reshape(4, -1).std(1)
    z = (raw - np.array(m['mean'])[:, None, None, None]) / np.array(m['std'])[:, None, None, None]
    samples.append(dict(id=i, n_atoms=nat[i], max_abs_diff_mean_in_std_units=float(np.max(np.abs(mu - m['mean']) / np.array(m['std']))),
                        max_rel_diff_std=float(np.max(np.abs(sd - m['std']) / np.array(m['std']))),
                        zscored_raw_vs_npy_max_abs=float(np.abs(z.astype(np.float32) - np.load(G / f'{i}.npy')).max())))
out['normalization_samples'] = samples
print(json.dumps(out, indent=1))
