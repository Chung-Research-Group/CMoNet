#!/usr/bin/env python3
"""Unit-cell geometry used to choose the four structures of Table S2: lattice lengths and perpendicular widths
(width_i = V / |a_j x a_k|) from the CIFs (pymatgen, primitive=False).
The four structures were chosen among the structures of an earlier version of the data set (2,611 structures); the stored
cell_widths.csv lists the 2,609 of them that are in the final data set.
Usage: python cell_widths.py <cif_dir> [id list file, one id per line; default: the ids of cell_widths.csv]
Output: cell_widths.csv
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from pymatgen.io.cif import CifParser

warnings.filterwarnings('ignore')
HERE = Path(__file__).resolve().parent
cif_dir = Path(sys.argv[1])
ids = (Path(sys.argv[2]).read_text().split() if len(sys.argv) > 2 else pd.read_csv(HERE / 'cell_widths.csv').mof_id.tolist())
rows = []
for m in ids:
    s = CifParser(str(cif_dir / f'{m}.cif')).parse_structures(primitive=False)[0]
    A = np.asarray(s.lattice.matrix)
    V = abs(np.linalg.det(A))
    w = [V / np.linalg.norm(np.cross(A[(i + 1) % 3], A[(i + 2) % 3])) for i in range(3)]
    rows.append(dict(mof_id=m, n_atoms=len(s), volume=V, a=s.lattice.a, b=s.lattice.b, c=s.lattice.c,
                     min_length=min(s.lattice.abc), min_width=min(w), w1=w[0], w2=w[1], w3=w[2]))
D = pd.DataFrame(rows)
D.to_csv(HERE / 'cell_widths.csv', index=False)
for c in ('min_width', 'min_length'):
    print(c, 'share < 12 A: %.4f (%d)' % ((D[c] < 12).mean(), (D[c] < 12).sum()),
          '2nd percentile %.2f, min %.2f, median %.2f' % (D[c].quantile(.02), D[c].min(), D[c].median()))
