#!/usr/bin/env python3
"""Table S2: electrostatic grid of one structure with nmax real-space images along each axis (Ewald sum).

Same grid as scripts/generate_grids.py (cmonet/features/grid_core.py): 0.5 A spacing, Zeo++ radii + 1.4 A probe mask,
only accessible points computed; reciprocal space 'auto' (RASPA), alpha 0.25 A^-1; PACMAN charges from the CIF, attached
to the sites by their coordinates. Values per accessible point: phi (V), Ex, Ey, Ez (V/A), stored as float32.
Usage: python ewald_nmax.py <cif_dir> <mof_id> <nmax> [<nmax> ...]   -> raw/<mof_id>_n<nmax>.npy (4 x points)
The four structures of Table S2 were run with nmax 1 and 3, and the narrowest cell also with nmax 5.
"""
import os

for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[v] = '1'
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'cmonet/features'))
import grid_core as G  # noqa: E402

warnings.filterwarnings('ignore')
RAW = Path(__file__).resolve().parent / 'raw'
RAW.mkdir(exist_ok=True)


def run(cif_dir, m, nmax):
    """Compute and save the grid of structure m with nmax real-space images."""
    f = RAW / f'{m}_n{nmax}.npy'
    if f.exists():
        return
    t = time.time()
    s, q = G.load_structure_and_charges(str(Path(cif_dir) / f'{m}.cif'))
    radii, _ = G.load_radii()
    n, _ = G.grid_shape(s, 0.5)
    fp = G.fixed_fractional_points(n)
    acc, _ = G.accessibility_mask(s, fp, radii, 1.4)
    v, _ = G.ewald_at_points(s, q, fp[acc], G.EwaldGridConfig(grid_size=-1, real_nmax=nmax, recip_hmax='auto', normalize=False))
    np.save(f, v.astype(np.float32).astype(np.float64))
    print(m, nmax, v.shape, f'{time.time() - t:.0f}s', flush=True)


if __name__ == '__main__':
    cif_dir, m = sys.argv[1:3]
    for k in sys.argv[3:]:
        run(cif_dir, m, int(k))
