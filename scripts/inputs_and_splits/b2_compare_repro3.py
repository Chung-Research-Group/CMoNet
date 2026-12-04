#!/usr/bin/env python3
"""Instruction 17, step 2: 3 existing structures rebuilt with the stage B scripts vs the files used in training.
graph: revision/inputs_v2/graphs/<id>.npz (all arrays); grid: revision/inputs_v2/grids_fixed05/<id>.npz (grid,
accessible, lattice, n, spacing; timing fields excluded); CGCNN: cv5_work/.../1_CGCNN/data/cgcnn_root/_graph_cache/<id>.npz;
PMT: MEFNet_package/data/benchmark/pmt_prepared/total/<id>.{graphdata,grid,griddata16} (graphdata pickle arrays, grid
text values, griddata16 array); MOFormer: string in cv5_new/splits/moformer/fold*/ {train,val,test}.csv via id_map.csv.
PMT files are also compared byte for byte (cmp). Output: checks/b2_repro3.csv (max |diff| per array; shape/key mismatches as text)."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import pickle, json
from pathlib import Path
import numpy as np, pandas as pd

ROOT = legacy(''); S = ROOT / 'revision/stageB_input'; D = S / 'checks/repro3'
IDS = D.joinpath('ids.txt').read_text().split()
REF = dict(graph=ROOT / 'revision/inputs_v2/graphs', grid=ROOT / 'revision/inputs_v2/grids_fixed05',
           cgcnn=ROOT / 'cv5_work/MEFNet_classifier/3_Benchmark/1_CGCNN/data/cgcnn_root/_graph_cache',
           pmt=ROOT / 'MEFNet_package/data/benchmark/pmt_prepared/total')
NEW = dict(graph=D / 'graphs', grid=D / 'grids', cgcnn=D / 'cgcnn_root/_graph_cache', pmt=D / 'pmt_prepared/total')
SKIP = {'gen_seconds', 'cpu_seconds'}
rows = []


def cmp(kind, i, key, a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        rows.append(dict(kind=kind, id=i, key=key, shape_ref=a.shape, shape_new=b.shape, max_abs_diff='shape differs')); return
    if a.dtype.kind in 'fiub' and b.dtype.kind in 'fiub':
        fa, fb = a.astype(np.float64), b.astype(np.float64)
        if not np.array_equal(np.isnan(fa), np.isnan(fb)):
            d = 'NaN positions differ'
        else:                                           # NaN at the same places (PMT griddata16) -> compare the rest
            m = ~np.isnan(fa); d = float(np.max(np.abs(fa[m] - fb[m]))) if m.any() else 0.0
    else:
        d = 0.0 if np.array_equal(a, b) else 'differs'
    rows.append(dict(kind=kind, id=i, key=key, shape_ref=a.shape, shape_new=b.shape, dtype=str(a.dtype), max_abs_diff=d))


for i in IDS:
    for kind in ('graph', 'grid', 'cgcnn'):
        za, zb = np.load(REF[kind] / f'{i}.npz', allow_pickle=True), np.load(NEW[kind] / f'{i}.npz', allow_pickle=True)
        ka, kb = set(za.files) - SKIP, set(zb.files) - SKIP
        if ka != kb:
            rows.append(dict(kind=kind, id=i, key='KEYS', max_abs_diff=f'ref only {sorted(ka - kb)}, new only {sorted(kb - ka)}'))
        for k in sorted(ka & kb):
            if kind == 'grid' and k == 'ewald_config':
                ea, eb = json.loads(str(za[k])), json.loads(str(zb[k]))
                rows.append(dict(kind=kind, id=i, key=k, max_abs_diff=0.0 if ea == eb else f'differs: {[x for x in ea if ea.get(x) != eb.get(x)]}'))
                continue
            cmp(kind, i, k, za[k], zb[k])
    ga, gb = pickle.load(open(REF['pmt'] / f'{i}.graphdata', 'rb')), pickle.load(open(NEW['pmt'] / f'{i}.graphdata', 'rb'))
    for j, (a, b) in enumerate(zip(ga, gb)):
        try:
            cmp('pmt', i, f'graphdata[{j}]', a, b)
        except ValueError:                                  # ragged element (list of arrays)
            rows.pop() if rows and rows[-1].get('key') == f'graphdata[{j}]' else None
            ok = len(a) == len(b) and all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(a, b))
            rows.append(dict(kind='pmt', id=i, key=f'graphdata[{j}] (ragged, {len(a)} items)', max_abs_diff=0.0 if ok else 'differs'))
    if len(ga) != len(gb):
        rows.append(dict(kind='pmt', id=i, key='graphdata len', max_abs_diff=f'{len(ga)} vs {len(gb)}'))
    ta, tb = (REF['pmt'] / f'{i}.grid').read_text().split(), (NEW['pmt'] / f'{i}.grid').read_text().split()
    rows.append(dict(kind='pmt', id=i, key='grid (text)', max_abs_diff=0.0 if ta == tb else f'differs ({len(ta)} vs {len(tb)} tokens)'))
    cmp('pmt', i, 'griddata16', np.fromfile(REF['pmt'] / f'{i}.griddata16', dtype=np.float16), np.fromfile(NEW['pmt'] / f'{i}.griddata16', dtype=np.float16))
# MOFormer: string of each id in the training CSVs (id_map: split,row,coreid -> row of <split>.csv)
mf = ROOT / 'cv5_work/cv5_new/splits/moformer'


def strings(folder):
    m = pd.read_csv(folder / 'id_map.csv'); out = {}
    for sp, g in m.groupby('split'):
        t = pd.read_csv(folder / f'{sp}.csv', header=None)
        out.update({c: t.iloc[r, 0] for r, c in zip(g.row, g.coreid)})
    return out


ref = {}
for f in sorted(mf.glob('fold*')):
    ref.update(strings(f))
new = strings(D / 'moformer')
for i in IDS:
    a, b = ref.get(i), new.get(i)
    rows.append(dict(kind='moformer', id=i, key='mofid string', max_abs_diff=0.0 if a == b else f'differs: ref {a!r} new {b!r}'))
import filecmp
for i in IDS:
    for e in ('graphdata', 'grid', 'griddata16'):
        rows.append(dict(kind='pmt', id=i, key=f'{e} bytes', max_abs_diff=0.0 if filecmp.cmp(REF['pmt'] / f'{i}.{e}', NEW['pmt'] / f'{i}.{e}', shallow=False) else 'bytes differ'))
R = pd.DataFrame(rows); R.to_csv(S / 'checks/b2_repro3.csv', index=False)
num = pd.to_numeric(R.max_abs_diff, errors='coerce')
print(R.assign(max_abs_diff=R.max_abs_diff.astype(str)).to_string(index=False, max_colwidth=60))
print('max numeric diff per kind:', R.assign(d=num).groupby('kind').d.max().to_dict(), ' non-numeric:', int(num.isna().sum()))
