#!/usr/bin/env python3
"""Electrostatic grids of IRMOF-1 for SI Figure S7, Scheme 1 and the TOC graphic.

  python -I make_irmof1_grid.py <out.npz>          (CPU only)

IRMOF-1 (MOF-5) = CoRE MOF 2024 1999[Zn][pcu]3[ASR]2 (primitive rhombohedral cell, 106 atoms, PACMAN charges in the CIF;
the CIF is app/examples/1999[Zn][pcu]3[ASR]2.cif).
<out.npz>: potential on 30 x 30 x 30 points at (k+0.5)/30 (Ewald, alpha 0.25 A^-1, +-1 real-space images, automatic
k-vectors, 0.75 A clamp; cmonet/features/grid_core.py); keys phi (27000, C order a, b, c), d (distance of each point to
the nearest atom, periodic, A), lat, frac (atoms), q (charges), el (elements).
<out>_fixed05.npz: the 0.5 A grid used by the models (data/inputs/grids_v3_all, from download_data.sh), channel phi,
with d for its points and the accessibility mask.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'cmonet/features'))
import grid_core as G  # noqa: E402

CIF = ROOT / 'app/examples/1999[Zn][pcu]3[ASR]2.cif'
GRID = ROOT / 'data/inputs/grids_v3_all/1999[Zn][pcu]3[ASR]2.npz'
OUT = Path(sys.argv[1])


def nearest(frac_pts, frac_atoms, lat):
    sh = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)], float)
    out = np.empty(len(frac_pts))
    for s in range(0, len(frac_pts), 500):
        df = frac_pts[s:s + 500, None, None, :] - (frac_atoms[None, :, None, :] + sh[None, None, :, :])
        out[s:s + 500] = np.linalg.norm(df @ lat, axis=-1).min(axis=(1, 2))
    return out


st, q = G.load_structure_and_charges(str(CIF))
lat = np.asarray(st.lattice.matrix, float); frac = np.asarray(st.frac_coords, float) % 1.0
el = np.array([s.specie.symbol for s in st])
pts = G.legacy_fractional_grid_points(30).astype(float)
phi = G.ewald_at_points(st, q, pts, G.EwaldGridConfig())[0][0]   # returns (out (4, N), info)
d = nearest(pts, frac, lat)
OUT.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(OUT, phi=phi, d=d, lat=lat, frac=frac, q=np.asarray(q, float), el=el,
                    source=str(CIF), settings='EwaldGridConfig defaults (30^3, (k+0.5)/30, alpha 0.25, +-1, auto, 0.75 A)')
print('atoms', len(st), 'net charge', float(np.sum(q)), 'phi mean/std', phi.mean(), phi.std(), 'd max', d.max())

g = np.load(GRID)
n = g['n']; acc = g['accessible'].ravel()
ii = np.stack(np.meshgrid(*[np.arange(k) / k for k in n], indexing='ij'), -1).reshape(-1, 3)
assert np.allclose(g['lattice'], lat, atol=1e-3), 'grid lattice differs from the CIF lattice'
np.savez_compressed(OUT.with_name(OUT.stem + '_fixed05.npz'), phi=g['grid'][0].ravel().astype(float), d=nearest(ii, frac, lat),
                    accessible=acc, n=n, lat=lat, source=str(GRID))
print('fixed05 grid', n.tolist(), 'accessible share', acc.mean())
