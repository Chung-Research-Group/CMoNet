#!/usr/bin/env python3
"""R33 2-2b (Ln/Y/Sc excluded) for stage B: Ln/Y/Sc list and Ln/Y/Sc-free cv5 folds on the v3 noOMS 2,674 dataset.
Same rule as revision/code/instr8_prep.py (v3, instruction 8):
  Ln/Y/Sc structure: 'Metal Types' contains one of La Ce Pr Nd Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Y Sc
    (column of the v3 bundle ASR table stageB_input/mefnet_v3_stageB_20261125/dataset/ASR_data_without_error_unlabeled.csv,
    identical to fig1_data.csv on the 2,609 common structures; v3 used fig1_data.csv).
  split_fold{k}.json = stage B group cv5 fold k (stageB_input/split_v2keep_cn/cv5_folds/split_fold{k}.json) with every
    Ln/Y/Sc structure removed from train, val AND test (the v3 rule; the test set equals the 2-2a test set, i.e. the stage B
    base fold test minus Ln/Y/Sc).
Outputs: stageB_input/split_lnysc/{lnysc_structures_2674.txt, split_fold{k}.json, summary.json}. Never overwrites.
Usage: python3 make_split_lnysc_B.py"""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import json
from pathlib import Path
import pandas as pd

REV = legacy('revision'); B = REV / 'stageB'; I = REV / 'stageB_input'
OUT = I / 'split_lnysc'
LN = set('La Ce Pr Nd Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Y Sc'.split())

lab = pd.read_csv(B / 'data/labels_v3.csv'); LAB = dict(zip(lab.mof_id, lab.label.astype(int)))
a = pd.read_csv(I / 'mefnet_v3_stageB_20261125/dataset/ASR_data_without_error_unlabeled.csv')
d = a[a.coreid.isin(LAB)].set_index('coreid'); assert len(d) == 2674
lnm = d['Metal Types'].fillna('').apply(lambda t: any(x.strip() in LN for x in t.split(',')))
LNS = set(lnm.index[lnm])

# cross-check with the v3 list on the common structures
v3 = set(open(REV / 'R33_oms/lnysc/lnysc_structures.txt').read().split())
pkg = set(pd.read_csv(REV.parent / 'MEFNet_package/data/dataset/fig1_data.csv', usecols=['coreid']).coreid)
common = set(d.index) & pkg
assert LNS & common == v3 & common, (sorted((LNS ^ v3) & common))[:5]
added = sorted(LNS - pkg)

OUT.mkdir(exist_ok=True)
lf = OUT / 'lnysc_structures_2674.txt'
txt = '\n'.join(sorted(LNS)) + '\n'
if lf.exists():
    assert lf.read_text() == txt
else:
    lf.write_text(txt)
summ = dict(n_structures=2674, n_lnysc=len(LNS), n_lnysc_hydrophilic=int(sum(LAB[m] for m in LNS)),
            n_lnysc_common_2609=len(LNS & common), n_lnysc_added65=len(added), lnysc_added65=added,
            v3_list_n=len(v3), v3_list_not_in_2674=sorted(v3 - set(d.index)), folds={})
for k in range(5):
    src_f = I / f'split_v2keep_cn/cv5_folds/split_fold{k}.json'
    src = json.loads(src_f.read_text())
    out = {**{kk: v for kk, v in src.items() if kk not in ('train', 'val', 'test', 'counts')},
           **{n: [m for m in src[n] if m not in LNS] for n in ('train', 'val', 'test')}}
    out['name'] = 'split_lnysc'; out['source'] = str(src_f.relative_to(REV.parent))
    out['note'] = ('stage B group cv5 fold (split_v2keep_cn) with Ln/Y/Sc structures removed from train, val and test '
                   '(R33 2-2b, rule of revision/code/instr8_prep.py)')
    out['counts'] = {n: len(out[n]) for n in ('train', 'val', 'test')}
    out['removed'] = {n: len(src[n]) - len(out[n]) for n in ('train', 'val', 'test')}
    out['n_structures'] = sum(out['counts'].values())
    out['hydrophilic'] = {n: sum(LAB[m] for m in out[n]) for n in ('train', 'val', 'test')}
    assert not (set(out['train']) & set(out['val'])) and not (set(out['train']) | set(out['val'])) & set(out['test'])
    sf = OUT / f'split_fold{k}.json'; s = json.dumps(out, indent=1)
    if sf.exists():
        assert sf.read_text() == s, sf
    else:
        sf.write_text(s)
    summ['folds'][k] = dict(counts=out['counts'], removed=out['removed'], hydrophilic=out['hydrophilic'])
    print('fold', k, out['counts'], 'removed', out['removed'], 'hydrophilic', out['hydrophilic'])
sm = OUT / 'summary.json'
if not sm.exists():
    sm.write_text(json.dumps(summ, indent=1))
print({k: v for k, v in summ.items() if k != 'folds'})
