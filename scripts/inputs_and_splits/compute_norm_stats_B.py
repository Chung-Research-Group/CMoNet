#!/usr/bin/env python3
"""[Instruction 17 copy of revision/code/compute_norm_stats.py: the split files are given as --split_files (each ->
<out>/<name>.json, name = --names) instead of <split_root>/{group,ungrouped}/split_fold{k}.json; data.dataset is
imported from revision/code (unchanged). Statistics code unchanged.]
Decision 3: split-wise global grid normalisation statistics.
For every split (group fold 0-4, ungrouped fold 0-4): channel mean / std (population) over ALL accessible points
of that split's TRAIN structures only (val and test excluded). Written to <out>/<kind>_fold<k>.json together with
the train id list and its sha256 (checked by data.dataset.load_norm_stats; test T5).
Per-structure moments (n, mean, M2) are combined exactly (Chan et al.) in float64."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import argparse, json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0, str(legacy('revision/code')))
from data.dataset import load_split, ids_sha256   # noqa: E402


def moments(path):
    z = np.load(path)
    v = z['grid'][:, z['accessible']].astype(np.float64)      # (4, n_acc)
    n = v.shape[1]
    if n == 0:
        return 0, np.zeros(4), np.zeros(4)
    m = v.mean(axis=1)
    return n, m, ((v - m[:, None]) ** 2).sum(axis=1)


def combine(items):
    N, M, S = 0, np.zeros(4), np.zeros(4)
    for n, m, s in items:
        if n == 0:
            continue
        d = m - M
        tot = N + n
        M = M + d * n / tot
        S = S + s + d ** 2 * N * n / tot
        N = tot
    return N, M, np.sqrt(S / N)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--grid_dir', required=True)
    ap.add_argument('--split_files', nargs='+', required=True)
    ap.add_argument('--names', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=16)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ids = sorted(p[:-4] for p in os.listdir(a.grid_dir) if p.endswith('.npz'))
    with ProcessPoolExecutor(a.workers) as ex:
        mom = dict(zip(ids, ex.map(moments, [os.path.join(a.grid_dir, f'{i}.npz') for i in ids], chunksize=16)))
    assert len(a.split_files) == len(a.names)
    for sf, name in zip(a.split_files, a.names):
        kind, k = name, None
        if True:
            sp = load_split(sf)
            tr = list(sp.train_ids)
            assert not (set(tr) & set(sp.val_ids)) and not (set(tr) & set(sp.test_ids))
            missing = [m for m in tr if m not in mom]
            assert not missing, missing[:3]
            N, M, SD = combine(mom[m] for m in tr)
            out = dict(kind=kind, fold=k, split_file=os.path.abspath(sf), channels=['phi', 'Ex', 'Ey', 'Ez'],
                       mean=M.tolist(), std=SD.tolist(), n_points=int(N), n_train=len(tr),
                       n_train_zero_accessible=int(sum(mom[m][0] == 0 for m in tr)),
                       grid_dir=os.path.abspath(a.grid_dir), train_ids_sha256=ids_sha256(tr),
                       note='population std over accessible points of train structures only (val/test excluded)',
                       train_ids=sorted(tr))
            json.dump(out, open(os.path.join(a.out, f'{name}.json'), 'w'), indent=1)
            print(kind, k, 'n_train', len(tr), 'n_points', N, 'mean', np.round(M, 4), 'std', np.round(SD, 4))


if __name__ == '__main__':
    main()
