#!/usr/bin/env python3
"""Electrostatic grid of IRMOF-1 for Figure S7, Scheme 1 and the TOC graphic.

  python -I make_irmof1_grid.py <out.npz>          (CPU only, about a minute)

IRMOF-1 (MOF-5) = CoRE MOF 2024 1999[Zn][pcu]3[ASR]2 (primitive rhombohedral cell, 106 atoms, PACMAN charges in the CIF;
the CIF is app/examples/1999[Zn][pcu]3[ASR]2.cif). The grid is made exactly as for the models
(cmonet/features/grid_builder.py: 0.5 A spacing, 37 x 37 x 37 points, accessibility mask).
<out.npz> keys:
  lat (3, 3), frac (atoms, 3), q (charges), el (elements)   the structure
  n (3,), phi (n1*n2*n3,)                                    grid shape and potential (V; 0 at inaccessible points)
  accessible (n1*n2*n3,)                                     accessibility mask
  d (n1*n2*n3,)                                              distance of each grid point to the nearest atom (A)
Points are in C order of the fractional coordinates k / n_i.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'cmonet/features'))
import grid_builder as B  # noqa: E402
import grid_core as G  # noqa: E402

CIF = ROOT / 'app/examples/1999[Zn][pcu]3[ASR]2.cif'


def nearest(frac_pts, frac_atoms, lat):
    """Distance (A) from each fractional point to the nearest atom, over the 27 neighbouring periodic images."""
    sh = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)], float)
    out = np.empty(len(frac_pts))
    for s in range(0, len(frac_pts), 500):
        df = frac_pts[s:s + 500, None, None, :] - (frac_atoms[None, :, None, :] + sh[None, None, :, :])
        out[s:s + 500] = np.linalg.norm(df @ lat, axis=-1).min(axis=(1, 2))
    return out


def main():
    """Write the IRMOF-1 structure and grid."""
    out = Path(sys.argv[1])
    st, q = G.load_structure_and_charges(str(CIF))
    lat = np.asarray(st.lattice.matrix, float)
    frac = np.asarray(st.frac_coords, float) % 1.0
    el = np.array([s.specie.symbol for s in st])
    grid, acc, _ = B.build_one(str(CIF), None)
    n = np.array(acc.shape)
    pts = G.fixed_fractional_points(n)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, lat=lat, frac=frac, q=np.asarray(q, float), el=el, n=n,
                        phi=grid[0].ravel().astype(float), accessible=acc.ravel(), d=nearest(pts, frac, lat))
    print('atoms', len(st), 'net charge', float(np.sum(q)), 'grid', n.tolist(), 'accessible share', acc.mean())


if __name__ == '__main__':
    main()
