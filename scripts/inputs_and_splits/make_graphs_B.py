#!/usr/bin/env python3
"""[Instruction 17 copy of revision/code/features/make_inputs_v2_graphs.py: CIF dir, output dir and the expected
count are arguments (were fixed: MEFNet_package/data/cifs, revision/inputs_v2/graphs, 2611); generate_graphs and
atom_init.json are imported from revision/code/features (unchanged). Usage: make_graphs_B.py CIF_DIR OUT_DIR N_EXPECTED
[WORKERS] [--only ID ...]]
Instruction 5 step 2: rebuild all 2,611 graphs with the fixed generate_graphs.process_cif (same settings as the
package: atom_init.json, max_num_nbr 12, radius 8, Gaussian step 0.2, strict charges) -> revision/inputs_v2/graphs/,
in parallel; np.savez as generate_graphs.main. Failures are listed, never skipped silently."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

FEAT = legacy('revision/code/features')
sys.path.insert(0, str(FEAT))
ROOT = legacy('')
A_ = [x for x in sys.argv[1:] if x != '--only']
ONLY = sys.argv[sys.argv.index('--only') + 1:] if '--only' in sys.argv else None
if ONLY:
    A_ = sys.argv[1:sys.argv.index('--only')]
CIF, OUT, NEXP = Path(A_[0]), Path(A_[1]), int(A_[2])


def one(cif):
    import warnings
    warnings.filterwarnings('ignore')
    from generate_graphs import AtomInitializer, GaussianDistance, process_cif
    try:
        d = process_cif(str(cif), AtomInitializer(str(FEAT / 'atom_init.json')),
                        GaussianDistance(dmin=0, dmax=8.0, step=0.2), 12, 8.0, strict=True)
        np.savez(OUT / f'{cif.stem}.npz', **d)
        return cif.stem, None
    except Exception as e:  # noqa: BLE001
        return cif.stem, f'{type(e).__name__}: {e}\n{traceback.format_exc()}'


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    cifs = sorted(CIF.glob('*.cif'))
    if ONLY:
        cifs = [c for c in cifs if c.stem in set(ONLY)]
    assert len(cifs) == NEXP, (len(cifs), NEXP)
    with ProcessPoolExecutor(int(A_[3]) if len(A_) > 3 else 16) as ex:
        res = list(ex.map(one, cifs, chunksize=4))
    bad = [(m, e) for m, e in res if e]
    print('ok', len(res) - len(bad), 'failed', len(bad))
    for m, e in bad:
        print('FAIL', m, e)
