#!/usr/bin/env python3
"""Instruction 33 item 2 (R64, graph models): splits.
Source: R49 time split (stageB_input/split_other/time/time_assignment.csv, split_time.json): structure year = coreid
year (0000 = unknown), group year = earliest known year of the CrystalNets group; old = R49 train+val (group year < 2019),
new = R49 test (group year >= 2019; 591 structures, 454 (group, label) units).
Structures with unknown year (0000) are dropped from the old pool and from the new-new pool; the R49 test used for the
old->new evaluation is kept unchanged (591 / 454 units, as instructed).
  old split : StratifiedGroupKFold(5, shuffle, random_state=0) over old structures (y = label, groups = CN group);
              fold 0 test part = old held-out; the remaining 4/5 -> StratifiedGroupKFold(8, shuffle, random_state=0)
              first test piece = validation, rest = train.
              split_old.json: train, val, test = old held-out + R49 test (evaluation only), test_old, test_new.
  new-new   : StratifiedGroupKFold(5, shuffle, random_state=0) over new structures with known year; for each fold
              the training part -> StratifiedGroupKFold(8, ...) first piece = val. split_new_fold{k}.json."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
R = legacy('revision'); I = R / 'stageB_input'
O = legacy('revision/stageB_final_gcca/instr33') / 'r64/splits'
T = pd.read_csv(I / 'split_other/time/time_assignment.csv')
sp = json.loads((I / 'split_other/time/split_time.json').read_text())
assert set(T[T.part.isin(['train', 'val'])].coreid) == set(sp['train']) | set(sp['val']) and set(T[T.part == 'test'].coreid) == set(sp['test'])


def sgkf(df, n):
    return list(StratifiedGroupKFold(n, shuffle=True, random_state=0).split(df, df.KH_Label_binary, df.cn_group_id))


def tv(df):
    a, b = sgkf(df, 8)[0]; return df.iloc[a], df.iloc[b]


old = T[T.part.isin(['train', 'val']) & (T.yr > 0)].reset_index(drop=True)
new_all = T[T.part == 'test'].reset_index(drop=True); new = new_all[new_all.yr > 0].reset_index(drop=True)
rest_i, ho_i = sgkf(old, 5)[0]; ho = old.iloc[ho_i]; tr, va = tv(old.iloc[rest_i].reset_index(drop=True))
d = dict(rule=__doc__, train=list(tr.coreid), val=list(va.coreid), test=list(ho.coreid) + list(new_all.coreid),
         test_old=list(ho.coreid), test_new=list(new_all.coreid))
(O / 'split_old.json').write_text(json.dumps(d, indent=0))
rows = [dict(split='old', part=p, structures=len(x), groups=x.cn_group_id.nunique(), hydrophilic=int(x.KH_Label_binary.sum()))
        for p, x in (('train', tr), ('val', va), ('test_old', ho), ('test_new', new_all))]
assert not (set(tr.cn_group_id) | set(va.cn_group_id)) & set(ho.cn_group_id) and not set(tr.cn_group_id) & set(va.cn_group_id)
for k, (a, b) in enumerate(sgkf(new, 5)):
    te = new.iloc[b]; tr2, va2 = tv(new.iloc[a].reset_index(drop=True))
    assert not set(te.cn_group_id) & (set(tr2.cn_group_id) | set(va2.cn_group_id))
    (O / f'split_new_fold{k}.json').write_text(json.dumps(dict(train=list(tr2.coreid), val=list(va2.coreid), test=list(te.coreid)), indent=0))
    rows += [dict(split=f'new_fold{k}', part=p, structures=len(x), groups=x.cn_group_id.nunique(), hydrophilic=int(x.KH_Label_binary.sum()))
             for p, x in (('train', tr2), ('val', va2), ('test', te))]
S = pd.DataFrame(rows); S.to_csv(O / 'split_sizes.csv', index=False); print(S.to_string(index=False))
print('old pool', len(old), 'dropped unknown-year old', int(((T.part.isin(['train', 'val'])) & (T.yr == 0)).sum()), 'new', len(new_all), 'new known', len(new))
