#!/usr/bin/env python3
"""Instruction 24: PMTransformer and MOFormer inputs of stage B (v3 noOMS, split_v2keep_cn cv5 folds).
PMT: stageB/data/pmt_src/fold{k}/{train,val,test}/<coreid>.{cif,graphdata,grid,griddata16} = symlinks to the paper PMT
files (MEFNet_package/data/splits/group/pmt/fold0/*) or to stageB_input/features_65/pmt_prepared/total (65 added);
{split}_hydrophobicity.json = v3 labels. Structures without PMT files are left out (2017[Al][fon]3[ASR]7, as the paper).
MOFormer: stageB/data/moformer/fold{k}/{train,val,test}.csv (mofid,label) + id_map.csv (split,row,coreid); MOFid strings
from the paper MOFormer folds (cv5_work/cv5_new/splits/moformer/fold0) and features_65/moformer; structures without a
MOFid are left out (same rule as the paper). Summary: stageB/data/bench_data_summary.json"""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import csv, json
from pathlib import Path
ROOT = legacy(''); REV = ROOT / 'revision'; B = REV / 'stageB'; I = REV / 'stageB_input'
lab = {r['mof_id']: int(r['label']) for r in csv.DictReader(open(B / 'data/labels_v3.csv'))}
EXT = ('cif', 'graphdata', 'grid', 'griddata16')
src = {}
for s in ('train', 'val', 'test'):
    for f in (ROOT / f'MEFNet_package/data/splits/group/pmt/fold0/{s}').glob('*.cif'):
        src[f.stem] = f.parent
for f in (I / 'features_65/pmt_prepared/total').glob('*.cif'):
    src.setdefault(f.stem, f.parent)
mof = {}
def read_mof(d):
    for s in ('train', 'val', 'test'):
        ids = [r['coreid'] for r in csv.DictReader(open(d / 'id_map.csv')) if r['split'] == s]
        rows = list(csv.reader(open(d / f'{s}.csv')))
        if rows and not rows[0][-1].lstrip('-').isdigit():
            rows = rows[1:]
        assert len(ids) == len(rows), (d, s, len(ids), len(rows))
        for i, r in zip(ids, rows):
            mof.setdefault(i, ','.join(r[:-1]))
read_mof(ROOT / 'cv5_work/cv5_new/splits/moformer/fold0'); read_mof(I / 'features_65/moformer')
summ = {}
for k in range(5):
    sp = json.loads((I / f'split_v2keep_cn/cv5_folds/split_fold{k}.json').read_text())
    P = B / f'data/pmt_src/fold{k}'; M = B / f'data/moformer/fold{k}'; M.mkdir(parents=True, exist_ok=True)
    idm = [('split', 'row', 'coreid')]; summ[k] = {}
    for s in ('train', 'val', 'test'):
        ids = [i for i in sp[s]]; assert all(i in lab for i in ids)
        (P / s).mkdir(parents=True, exist_ok=True); have = [i for i in ids if i in src]
        for i in have:
            for e in EXT:
                t = P / s / f'{i}.{e}'
                if not t.exists():
                    assert (src[i] / f'{i}.{e}').exists(), (i, e); t.symlink_to(src[i] / f'{i}.{e}')
        (P / f'{s}_hydrophobicity.json').write_text(json.dumps({i: lab[i] for i in have}))
        hm = [i for i in ids if i in mof]
        with open(M / f'{s}.csv', 'w', newline='') as f:
            w = csv.writer(f)
            for i in hm:
                w.writerow([mof[i], lab[i]])
        idm += [(s, j, i) for j, i in enumerate(hm)]
        summ[k][s] = dict(n=len(ids), pmt=len(have), pmt_missing=sorted(set(ids) - set(have)), moformer=len(hm))
    with open(M / 'id_map.csv', 'w', newline='') as f:
        csv.writer(f).writerows(idm)
(B / 'data/bench_data_summary.json').write_text(json.dumps(summ, indent=1))
print(json.dumps({k: {s: {x: (v if x != 'pmt_missing' else v[:3]) for x, v in d.items()} for s, d in summ[k].items()} for k in summ}, indent=0)[:3000])
