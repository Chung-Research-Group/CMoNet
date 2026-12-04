"""30 structures spread over cell-volume quantiles: the 13 structures with no accessible grid point
(R03_R09_R54_grid/zero_accessible_structures.csv) are removed; the remaining 2,598 are sorted by unit-cell volume
(from the CIF cell parameters), cut into 30 equal-count bins (numpy array_split of the sorted order) and one structure
is drawn from each bin with numpy default_rng(0). Output sample_30.csv (mof_id, volume_A3, n_atoms, perpendicular widths,
bin, n_points, n_accessible, stored grid gen_seconds)."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
from pathlib import Path
import numpy as np, pandas as pd
ROOT = legacy(''); REV = ROOT / 'revision'; CIF = ROOT / 'MEFNet_package/data/cifs'
def cell(f):
    v = {}
    for l in open(f):
        t = l.split()
        if t and t[0] in ('_cell_length_a', '_cell_length_b', '_cell_length_c', '_cell_angle_alpha', '_cell_angle_beta', '_cell_angle_gamma'):
            v[t[0]] = float(t[1].split('(')[0])
    a, b, c = v['_cell_length_a'], v['_cell_length_b'], v['_cell_length_c']
    al, be, ga = np.radians([v['_cell_angle_alpha'], v['_cell_angle_beta'], v['_cell_angle_gamma']])
    M = np.array([[a, 0, 0], [b * np.cos(ga), b * np.sin(ga), 0],
                  [c * np.cos(be), c * (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga), 0]])
    M[2, 2] = np.sqrt(c * c - M[2, 0] ** 2 - M[2, 1] ** 2)
    V = abs(np.linalg.det(M)); w = [V / np.linalg.norm(np.cross(M[(i + 1) % 3], M[(i + 2) % 3])) for i in range(3)]
    return V, w
G = pd.read_csv(REV / 'results_revision/R31_R37_inventory/grid_time_stored_all.csv')
Z = set(pd.read_csv(REV / 'R03_R09_R54_grid/zero_accessible_structures.csv').mof_id)
assert len(Z) == 13 and set(G[G.n_accessible == 0].mof_id) == Z
G = G[~G.mof_id.isin(Z)].copy()
vw = [cell(CIF / f'{m}.cif') for m in G.mof_id]
G['volume_A3'] = [x[0] for x in vw]
for i, k in enumerate('abc'):
    G[f'width_{k}'] = [x[1][i] for x in vw]
G = G.sort_values(['volume_A3', 'mof_id']).reset_index(drop=True)
rng = np.random.default_rng(0); rows = []
for b, idx in enumerate(np.array_split(np.arange(len(G)), 30)):
    r = G.iloc[idx[rng.integers(0, len(idx))]].to_dict(); r['bin'] = b; rows.append(r)
S = pd.DataFrame(rows); S.to_csv('sample_30.csv', index=False)
print(len(G), 'candidates'); print(S[['bin', 'mof_id', 'n_atoms', 'volume_A3', 'n_accessible', 'gen_seconds']].round(1).to_string(index=False))
