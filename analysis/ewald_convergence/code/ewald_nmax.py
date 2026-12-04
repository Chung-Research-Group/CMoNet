#!/usr/bin/env python3
"""R18: Ewald real-space images real_nmax = 1 (used) vs 3 on selected structures, old and new grid methods.
old : copy of MEFNet_package/code/3_features/physics/ewald_grid_generator.py (code/old_ewald_grid_generator.py),
      30^3 points (k+0.5)/30, all points, recip_hmax 'auto' (RASPA2), alpha 0.25, min_distance 0.75, as the package grids
      (generate_grids_parallel.py defaults); per-structure z-score = the package normalisation.
new : copy of revision/code/features/grid_core.py (0.5 A fixed spacing, Zeo++ radii + 1.4 A probe mask; only accessible
      points are computed, inaccessible = 0), same Ewald settings. Standardisation here: z-score over accessible points
      of the structure (training uses dataset-wide norm_stats; both are linear, so correlations are the same).
Charges: PACMAN from the CIF, attached by coordinate pairing (R18 fix, grid_core.load_structure_and_charges).
Metrics per channel (phi in V; Ex,Ey,Ez in V/A) over the evaluated points: max|d|, mean|d|, SD(d), SD of the nmax=1
grid, Pearson r(nmax1, nmax3) (= r of standardised grids), max |z1 - z3| after standardisation.
Usage: ewald_nmax.py <mof_id> <method old|new> <nmax_ref> [<nmax_ref2> ...]  -> ../raw/<mof>_<method>_n<k>.npy"""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import os
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[v] = '1'
import sys, time, json
from pathlib import Path
import numpy as np
HERE = legacy('revision/results_revision/R18_ewald_convergence/code'); sys.path.insert(0, str(HERE))
import grid_core as G
import old_ewald_grid_generator as O
import warnings; warnings.filterwarnings('ignore')
CIF = legacy('MEFNet_package/data/cifs')
RAW = HERE.parent / 'raw'; RAW.mkdir(exist_ok=True)

def run(m, method, nmax):
    f = RAW / f'{m}_{method}_n{nmax}.npy'
    if f.exists(): return
    t = time.time()
    s, q = G.load_structure_and_charges(str(CIF / f'{m}.cif'))
    if method == 'old':
        g, meta = O.generate_grid_from_structure(s, q, O.EwaldGridConfig(grid_size=30, real_nmax=nmax, recip_hmax='auto', normalize=False))
        vals = g.reshape(4, -1).astype(np.float64)      # float32 as stored by the package
    else:
        radii, _ = G.load_radii()
        n, _ = G.grid_shape(s, 0.5); fp = G.fixed_fractional_points(n)
        acc, _ = G.accessibility_mask(s, fp, radii, 1.4)
        v, _ = G.ewald_at_points(s, q, fp[acc], G.EwaldGridConfig(grid_size=-1, real_nmax=nmax, recip_hmax='auto', normalize=False))
        vals = v.astype(np.float32).astype(np.float64)  # stored as float32
    np.save(f, vals); print(m, method, nmax, vals.shape, f'{time.time() - t:.0f}s', flush=True)

if __name__ == '__main__':
    m, method = sys.argv[1:3]
    for k in sys.argv[3:]: run(m, method, int(k))
