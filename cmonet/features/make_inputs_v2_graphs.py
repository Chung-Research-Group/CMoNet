#!/usr/bin/env python3
"""Instruction 5 step 2: rebuild all 2,611 graphs with the fixed generate_graphs.process_cif (same settings as the
package: atom_init.json, max_num_nbr 12, radius 8, Gaussian step 0.2, strict charges) -> revision/inputs_v2/graphs/,
in parallel; np.savez as generate_graphs.main. Failures are listed, never skipped silently."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(legacy('revision/code/features')))
ROOT = legacy('')
CIF = ROOT / 'MEFNet_package/data/cifs'
OUT = ROOT / 'revision/inputs_v2/graphs'


def one(cif):
    import warnings
    warnings.filterwarnings('ignore')
    from generate_graphs import AtomInitializer, GaussianDistance, process_cif
    try:
        d = process_cif(str(cif), AtomInitializer(str(legacy('revision/code/features') / 'atom_init.json')),
                        GaussianDistance(dmin=0, dmax=8.0, step=0.2), 12, 8.0, strict=True)
        np.savez(OUT / f'{cif.stem}.npz', **d)
        return cif.stem, None
    except Exception as e:  # noqa: BLE001
        return cif.stem, f'{type(e).__name__}: {e}\n{traceback.format_exc()}'


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    cifs = sorted(CIF.glob('*.cif')); assert len(cifs) == 2611
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 16) as ex:
        res = list(ex.map(one, cifs, chunksize=4))
    bad = [(m, e) for m, e in res if e]
    print('ok', len(res) - len(bad), 'failed', len(bad))
    for m, e in bad:
        print('FAIL', m, e)
