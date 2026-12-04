#!/usr/bin/env python3
"""Figure S8 input: data/irmof1/irmof1_grid.npz (absent in v2 / v3; make_si.py s8() and render_irmof1.py read it).

  python -I make_irmof1_grid.py <out.npz>          (CPU only)

IRMOF-1 = MOF-5, CoRE MOF 2024 SAHYOQ_ASR_pacman = coreid 1999[Zn][pcu]3[ASR]2 (primitive rhombohedral cell, 106 atoms,
PACMAN DDEC6 charges in the CIF; in the paper and in the v3 noOMS data set). CIF: MEFNet_package/data/cifs/.
Potential: revision/code/features/grid_core.py (the R18-fixed copy of the package ewald_grid_generator.py, Ewald arithmetic
line for line; charges paired to sites by coordinates), evaluated with the paper settings (EwaldGridConfig defaults:
30 x 30 x 30 points at (k+0.5)/30, alpha 0.25, +-1 images, RASPA2 auto k-vectors, 0.75 A clamp) = the grid described in
rev2 Section 2.2 and the S8 caption ("30x30x30 points").
Keys written (the ones read by make_si.py s8() and render_irmof1.py): phi (27000, raw potential, C order (a, b, c)),
d (distance of each grid point to the nearest atom, periodic, A), lat (3x3), frac (atoms), q (charges), el (elements).
Second file <out>_fixed05.npz: the grid actually used by the stage B models (stageB_input/grids_v3_all, fixed 0.5 A spacing,
k/n points, inaccessible points stored as 0), channel phi, with d for its points (used by the S8 variant, see NOTES)."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import sys
from pathlib import Path

import numpy as np

ROOT = legacy('')
sys.path.insert(0, str(ROOT / 'revision/code/features'))
import grid_core as G  # noqa: E402

CIF = ROOT / 'MEFNet_package/data/cifs/1999[Zn][pcu]3[ASR]2.cif'
GRID_B = ROOT / 'revision/stageB_input/grids_v3_all/1999[Zn][pcu]3[ASR]2.npz'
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

g = np.load(GRID_B)
n = g['n']; acc = g['accessible'].ravel()
ii = np.stack(np.meshgrid(*[np.arange(k) / k for k in n], indexing='ij'), -1).reshape(-1, 3)
assert np.allclose(g['lattice'], lat, atol=1e-3), 'stage B grid lattice differs from the CIF lattice'
np.savez_compressed(OUT.with_name(OUT.stem + '_fixed05.npz'), phi=g['grid'][0].ravel().astype(float), d=nearest(ii, frac, lat),
                    accessible=acc, n=n, lat=lat, source=str(GRID_B))
print('fixed05 grid', n.tolist(), 'accessible share', acc.mean())
