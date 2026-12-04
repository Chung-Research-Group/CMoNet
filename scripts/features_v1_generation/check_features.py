"""Rebuild a few structures' features with the package code and compare with data/graphs and data/grids.
Run from the package root:  python -I code/3_features/check_features.py [n=3] > results/analysis/check_features.txt
Samples: the smallest, the median and the largest CIF by atom count (deterministic). Grids: 30^3, alpha 0.25,
real_nmax 1, recip_hmax auto, min distance 0.75 A, per-structure channel z-score (generate_grids_parallel.py defaults);
recip_hmax 4 is also tried, to show which setting the stored grids used. Graphs: 12 neighbours, 8 A, Gaussian 0-8 A step 0.2."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import sys
import tempfile
from pathlib import Path
import numpy as np

PKG = legacy('MEFNet_package')
sys.path.insert(0, str(PKG / 'code/3_features'))
from physics.ewald_grid_generator import EwaldGridConfig, generate_grid_from_files  # noqa: E402
from generate_graphs import AtomInitializer, GaussianDistance, process_cif             # noqa: E402

n = int(sys.argv[1]) if len(sys.argv) > 1 else 3
cifs = sorted((PKG / 'data/cifs').glob('*.cif'))
natoms = {c: np.load(PKG / 'data/graphs' / f'{c.stem}.npz')['atom_fea'].shape[0] for c in cifs}
order = sorted(cifs, key=lambda c: (natoms[c], c.name))
pick = [order[0], order[len(order) // 2], order[-1]][:n]
ari = AtomInitializer(str(PKG / 'code/3_features/atom_init.json'))
gdf = GaussianDistance(dmin=0, dmax=8.0, step=0.2)
ok = True
with tempfile.TemporaryDirectory() as tmp:
    for c in pick:
        print(f'== {c.stem} ({natoms[c]} atoms)')
        old = np.load(PKG / 'data/grids' / f'{c.stem}.npy')
        for h in ('auto', 4):
            g, meta = generate_grid_from_files(str(c), f'{tmp}/g.npy', config=EwaldGridConfig(grid_size=30, alpha=0.25, real_nmax=1, recip_hmax=h))
            d = float(np.abs(g - old).max())
            print(f'   grid recip_hmax={h!s:4s} hmax_used={meta["recip_hmax_used"]}  max|new-stored| = {d:.3e}  channels {meta["channel_names"]}')
            if h == 'auto':
                ok &= d <= 1e-4
        gr = process_cif(str(c), ari, gdf, 12, 8.0)
        st = np.load(PKG / 'data/graphs' / f'{c.stem}.npz')
        for k in ('atom_fea', 'charges', 'nbr_fea', 'nbr_fea_idx', 'volume'):
            same = st[k].shape == np.shape(gr[k]) and np.allclose(st[k], gr[k], atol=1e-6)
            print(f'   graph {k:12s} shape {st[k].shape} same={same}')
            ok &= bool(same)
print('ALL MATCH' if ok else 'MISMATCH (see above)')
