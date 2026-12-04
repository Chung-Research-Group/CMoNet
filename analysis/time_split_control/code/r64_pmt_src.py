#!/usr/bin/env python3
"""Instruction 33 R64: PMT source folder for split_old.json, built as stageB/code/make_bench_data_B_other.py (symlinks to
the paper PMT files or features_65; {split}_hydrophobicity.json = v3 labels; structures without PMT files left out)."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import csv, json
from pathlib import Path
ROOT = legacy(''); REV = ROOT / 'revision'; B = REV / 'stageB'; I = REV / 'stageB_input'
H = legacy('revision/stageB_final_gcca/instr33') / 'r64'
lab = {r['mof_id']: int(r['label']) for r in csv.DictReader(open(B / 'data/labels_v3.csv'))}
EXT = ('cif', 'graphdata', 'grid', 'griddata16'); src = {}
for s in ('train', 'val', 'test'):
    for f in (ROOT / f'MEFNet_package/data/splits/group/pmt/fold0/{s}').glob('*.cif'):
        src[f.stem] = f.parent
for f in (I / 'features_65/pmt_prepared/total').glob('*.cif'):
    src.setdefault(f.stem, f.parent)
sp = json.loads((H / 'splits/split_old.json').read_text()); P = H / 'pmt_src/old'
for s in ('train', 'val', 'test'):
    (P / s).mkdir(parents=True, exist_ok=True); have = [i for i in sp[s] if i in src]
    for i in have:
        for e in EXT:
            (P / s / f'{i}.{e}').symlink_to(src[i] / f'{i}.{e}')
    (P / f'{s}_hydrophobicity.json').write_text(json.dumps({i: lab[i] for i in have}))
    print(s, len(sp[s]), 'pmt', len(have), 'missing', sorted(set(sp[s]) - set(have)))
