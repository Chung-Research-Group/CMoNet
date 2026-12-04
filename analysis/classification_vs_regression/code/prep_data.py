#!/usr/bin/env python3
"""Instruction 35: inputs of the v3 classification runs, all inside instr35/data (stage B files read only).
  class_counts.json : n_strong / n_weak of each split's train structures (labels_v3.csv, split_v2keep_cn)
  pmt/fold{k}       : symlink tree to the files that stageB/data/pmt_src/fold{k} points to + copied {split}_hydrophobicity.json
                      (v3 binary labels; checked against labels_v3.csv)
  moformer/fold{k}  : copies of stageB/data/moformer/fold{k}/*.csv (MOFid-v1 string, binary label; checked)"""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import csv, json, os, shutil
from pathlib import Path
REV = legacy('revision'); B = REV / 'stageB'; I = REV / 'stageB_input'
H = legacy('revision/stageB_final_gcca/instr35'); D = H / 'data'; D.mkdir(exist_ok=True)
lab = {r['mof_id']: int(r['label']) for r in csv.DictReader(open(B / 'data/labels_v3.csv'))}
assert len(lab) == 2674
cc = {}
for k in range(5):
    sp = json.loads((I / f'split_v2keep_cn/cv5_folds/split_fold{k}.json').read_text())
    tr = sp['train']; s = sum(lab[i] for i in tr)
    cc[k] = dict(n_strong=s, n_weak=len(tr) - s, n_train=len(tr), n_val=len(sp['val']), n_test=len(sp['test']))
    assert not (set(sp['train']) & set(sp['test'])) and not (set(sp['val']) & set(sp['test']))
    # PMT
    src = B / f'data/pmt_src/fold{k}'; dst = D / f'pmt/fold{k}'
    for spl in ('train', 'val', 'test'):
        j = json.loads((src / f'{spl}_hydrophobicity.json').read_text())
        assert all(lab[i] == v for i, v in j.items()) and set(j) <= set(sp[spl])
        (dst / spl).mkdir(parents=True, exist_ok=True)
        for f in sorted((src / spl).iterdir()):
            t = dst / spl / f.name
            if not t.is_symlink():
                t.symlink_to(os.path.realpath(f))
        shutil.copyfile(src / f'{spl}_hydrophobicity.json', dst / f'{spl}_hydrophobicity.json')
        cc[k][f'pmt_{spl}'] = len(j)
    # MOFormer
    ms, md = B / f'data/moformer/fold{k}', D / f'moformer/fold{k}'; md.mkdir(parents=True, exist_ok=True)
    idm = list(csv.DictReader(open(ms / 'id_map.csv')))
    for spl in ('train', 'val', 'test'):
        rows = list(csv.reader(open(ms / f'{spl}.csv'))); ids = [r['coreid'] for r in idm if r['split'] == spl]
        assert len(rows) == len(ids) and all(lab[i] == int(r[-1]) for i, r in zip(ids, rows)) and set(ids) <= set(sp[spl])
        cc[k][f'moformer_{spl}'] = len(ids)
    for f in ('train.csv', 'val.csv', 'test.csv', 'id_map.csv'):
        shutil.copyfile(ms / f, md / f)
(D / 'class_counts.json').write_text(json.dumps(cc, indent=1)); print(json.dumps(cc, indent=1))
