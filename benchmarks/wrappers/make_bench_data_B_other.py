#!/usr/bin/env python3
"""Stage B extra benchmarks: PMTransformer and MOFormer inputs for the ungrouped folds and the time split.
Same construction as make_bench_data_B.py (instruction 24), only the split files and output folders differ:
  splits: stageB_input/split_other/ungrouped/split_fold{0..4}.json, stageB_input/split_other/time/split_time.json
  PMT:      stageB/data/bench_other/pmt_src/{ungrouped_fold{k},time}/{train,val,test}/<coreid>.{cif,graphdata,grid,griddata16}
            = symlinks to the paper PMT files (MEFNet_package/data/splits/group/pmt/fold0/*) or to
            stageB_input/features_65/pmt_prepared/total (65 added); {split}_hydrophobicity.json = v3 labels.
            Structures without PMT files are left out (2017[Al][fon]3[ASR]7, as the paper).
            (pmt_reg_B.py train builds the root folder stageB/data/bench_other/pmt/<name> from this src folder.)
  MOFormer: stageB/data/bench_other/moformer/ungrouped_fold{k}/{train,val,test}.csv (mofid,label) + id_map.csv;
            MOFid strings from the paper MOFormer folds and features_65/moformer; structures without a MOFid left out.
  (the time split needs PMT only, the ungrouped folds need PMT and MOFormer)
Summary: stageB/data/bench_other/bench_other_data_summary.json. Existing files are never rewritten (assert equal)."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import csv, io, json
from pathlib import Path
ROOT = legacy(''); REV = ROOT / 'revision'; B = REV / 'stageB'; I = REV / 'stageB_input'
O = B / 'data/bench_other'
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


def put(path, text):
    if path.exists():
        assert path.read_text() == text, f'{path} exists with other content'
    else:
        path.write_text(text)


def csv_text(rows):
    b = io.StringIO(); csv.writer(b).writerows(rows); return b.getvalue()


SO = I / 'split_other'
JOBS = [(f'ungrouped_fold{k}', SO / f'ungrouped/split_fold{k}.json', True) for k in range(5)] + [('time', SO / 'time/split_time.json', False)]
summ = {}
for name, sf, do_mof in JOBS:
    sp = json.loads(sf.read_text())
    P = O / f'pmt_src/{name}'; summ[name] = {'split_file': str(sf)}
    idm = [('split', 'row', 'coreid')]; mrows = {}
    for s in ('train', 'val', 'test'):
        ids = list(sp[s]); assert all(i in lab for i in ids)
        (P / s).mkdir(parents=True, exist_ok=True); have = [i for i in ids if i in src]
        for i in have:
            for e in EXT:
                t = P / s / f'{i}.{e}'
                if t.is_symlink() or t.exists():
                    assert t.resolve() == (src[i] / f'{i}.{e}').resolve(), t
                else:
                    assert (src[i] / f'{i}.{e}').exists(), (i, e); t.symlink_to(src[i] / f'{i}.{e}')
        put(P / f'{s}_hydrophobicity.json', json.dumps({i: lab[i] for i in have}))
        d = dict(n=len(ids), pmt=len(have), pmt_missing=sorted(set(ids) - set(have)))
        if do_mof:
            hm = [i for i in ids if i in mof]; mrows[s] = [[mof[i], lab[i]] for i in hm]
            idm += [(s, j, i) for j, i in enumerate(hm)]; d['moformer'] = len(hm)
        summ[name][s] = d
    if do_mof:
        M = O / f'moformer/{name}'; M.mkdir(parents=True, exist_ok=True)
        for s, r in mrows.items():
            put(M / f'{s}.csv', csv_text(r))
        put(M / 'id_map.csv', csv_text(idm))
(O / 'bench_other_data_summary.json').write_text(json.dumps(summ, indent=1))
for n, d in summ.items():
    print(n, {s: {x: (v if x != 'pmt_missing' else v[:3]) for x, v in d[s].items()} for s in ('train', 'val', 'test')})
