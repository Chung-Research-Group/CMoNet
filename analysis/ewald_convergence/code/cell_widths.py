#!/usr/bin/env python3
"""Cell geometry of all 2,611 structures (lattice from the package CIFs via pymatgen, primitive=False).
width_i = V / |a_j x a_k| (perpendicular distance between opposite faces); length_i = |a_i|.
Output: ../cell_widths.csv and printed shares below 12 A."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import sys
from pathlib import Path
import numpy as np, pandas as pd
from pymatgen.io.cif import CifParser
import warnings; warnings.filterwarnings('ignore')
CIF = legacy('MEFNet_package/data/cifs')
OUT = legacy('revision/results_revision/R18_ewald_convergence')
rows = []
for f in sorted(CIF.glob('*.cif')):
    s = CifParser(str(f)).parse_structures(primitive=False)[0]
    A = np.asarray(s.lattice.matrix); V = abs(np.linalg.det(A))
    w = [V / np.linalg.norm(np.cross(A[(i + 1) % 3], A[(i + 2) % 3])) for i in range(3)]
    rows.append(dict(mof_id=f.stem, n_atoms=len(s), volume=V, a=s.lattice.a, b=s.lattice.b, c=s.lattice.c,
                     min_length=min(s.lattice.abc), min_width=min(w), w1=w[0], w2=w[1], w3=w[2]))
D = pd.DataFrame(rows); assert len(D) == 2611
D.to_csv(OUT / 'cell_widths.csv', index=False)
for c in ('min_width', 'min_length'):
    print(c, 'share < 12 A: %.4f (%d)' % ((D[c] < 12).mean(), (D[c] < 12).sum()),
          'p2 %.2f min %.2f median %.2f' % (D[c].quantile(.02), D[c].min(), D[c].median()))
