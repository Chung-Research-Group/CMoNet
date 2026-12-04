"""PACMAN-charge 1.3.9 (env pacman) DDEC6 prediction time per structure: PACMANCharge.pmcharge.predict(cif,
charge_type='DDEC6', digits=10, atom_type=True, neutral=True, keep_connect=True) on a copy of the CIF
(it writes <name>_pacman.cif next to the input). The model is re-loaded inside every predict() call (package behaviour),
so the time is the per-structure time of the package CLI-equivalent call. One warm-up call first.
Usage: time_pacman.py <workdir> <tag>   (device chosen by CUDA_VISIBLE_DEVICES; torch threads 1)
Note: installed version is 1.3.9; the dataset CIFs were made with v1.1 (inventory.md section 2)."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import contextlib, io, os, shutil, sys, time
from pathlib import Path
import pandas as pd
import torch
torch.set_num_threads(1)
from PACMANCharge import pmcharge
W, TAG = Path(sys.argv[1]), sys.argv[2]; W.mkdir(parents=True, exist_ok=True)
CIF = legacy('MEFNet_package/data/cifs')
S = pd.read_csv('sample_30.csv')
def run(m):
    c = W / f'{m}.cif'; shutil.copy(CIF / f'{m}.cif', c)
    buf = io.StringIO()
    t = time.perf_counter()
    with contextlib.redirect_stdout(buf):
        pmcharge.predict(str(c), charge_type='DDEC6', digits=10, atom_type=True, neutral=True, keep_connect=True)
    dt = time.perf_counter() - t
    ok = (W / f'{m}_pacman.cif').exists()
    return dt, ok, buf.getvalue().strip().splitlines()[-1][:120]
run(S.mof_id[0])
rows = []
for m, n in zip(S.mof_id, S.n_atoms):
    dt, ok, last = run(m)
    rows.append(dict(mof_id=m, n_atoms=n, device=TAG, pacman_s=dt, output_written=ok, last_line=last))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(f'time_pacman_{TAG}.csv', index=False)
