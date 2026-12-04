"""Per-structure wall time (CPU), one process, BLAS/torch threads = 1, for the 30 sample structures (copy of R31_R37_inventory/scripts, sample file changed):
  graph   : revision/code/features/generate_graphs.py process_cif (R18-fixed charge pairing)
  grid    : revision/code/features/generate_grids_fixed05.py build_one (0.5 A + 1.4 A probe mask), not saved
Each step timed once per structure (first a warm-up on the smallest structure). Output: time_features.csv"""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import os
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[v] = '1'
import sys, time
from pathlib import Path
import pandas as pd
import torch
torch.set_num_threads(1)
ROOT = legacy('')
sys.path.insert(0, str(ROOT / 'revision/code/features'))
import generate_graphs as GG            # noqa: E402
import generate_grids_fixed05 as GF     # noqa: E402
CIF = ROOT / 'MEFNet_package/data/cifs'
S = pd.read_csv('sample_30.csv')
ari = GG.AtomInitializer(str(ROOT / 'revision/code/features/atom_init.json'))
gdf = GG.GaussianDistance(dmin=0, dmax=8, step=0.2)
GG.process_cif(str(CIF / f'{S.mof_id[0]}.cif'), ari, gdf); GF.build_one(str(CIF / f'{S.mof_id[0]}.cif'), None)
rows = []
for m in S.mof_id:
    c = str(CIF / f'{m}.cif')
    t = time.perf_counter(); GG.process_cif(c, ari, gdf); tg = time.perf_counter() - t
    t = time.perf_counter(); _, _, st = GF.build_one(c, None); tr = time.perf_counter() - t
    rows.append(dict(mof_id=m, n_atoms=st['n_atoms'], n_points=st['n_points'], graph_s=tg, grid_s=tr,
                     grid_mask_s=st['mask_seconds']))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv('time_features.csv', index=False)
