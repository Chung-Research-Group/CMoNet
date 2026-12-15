#!/usr/bin/env python3
"""Splits of the control of the deposition-year split (data/splits/time_split_control/).

Source: the deposition-year split (data/splits/split_other/time/: time_assignment.csv, split_time.json); structure year =
year of the CoRE MOF id (0000 = unknown), group year = earliest known year of the duplicate group; old = training and
validation of the deposition-year split (group year < 2019), new = its test set (group year >= 2019; 591 structures,
454 MOFs). Structures of unknown year are left out of the old pool and of the new-new pool; the test set used for
old -> new is the unchanged deposition-year test set.
  split_old.json: StratifiedGroupKFold(5, shuffle, random_state=0) over the old structures (y = label, groups =
      duplicate groups); part 0 = old held-out (test_old); the rest -> StratifiedGroupKFold(8, ...), first part =
      validation, the others = training; test = test_old + test_new (deposition-year test set).
  split_new_fold{k}.json: StratifiedGroupKFold(5, ...) over the new structures with known year; in each fold the
      training part -> StratifiedGroupKFold(8, ...), first part = validation.
Usage: python make_splits.py [output folder] (default data/splits/time_split_control)
"""
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import DATA, TIMED  # noqa: E402

O = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA / 'splits/time_split_control'
O.mkdir(parents=True, exist_ok=True)
T = pd.read_csv(TIMED / 'time_assignment.csv')
sp = json.loads((TIMED / 'split_time.json').read_text())
assert set(T[T.part.isin(['train', 'val'])].coreid) == set(sp['train']) | set(sp['val'])
assert set(T[T.part == 'test'].coreid) == set(sp['test'])


def sgkf(df, n):
    """Stratified grouped folds (shuffled, random_state 0)."""
    return list(StratifiedGroupKFold(n, shuffle=True, random_state=0).split(df, df.KH_Label_binary, df.cn_group_id))


def tv(df):
    """Training and validation parts (7:1)."""
    a, b = sgkf(df, 8)[0]
    return df.iloc[a], df.iloc[b]


def write(name, d, desc):
    """Write one split file with its description and counts."""
    keys = [k for k in ('train', 'val', 'test', 'test_old', 'test_new') if k in d]
    out = dict(name='time_split_control', description=desc, counts={k: len(d[k]) for k in ('train', 'val', 'test')},
               **{k: d[k] for k in keys})
    (O / name).write_text(json.dumps(out, indent=0))


old = T[T.part.isin(['train', 'val']) & (T.yr > 0)].reset_index(drop=True)
new_all = T[T.part == 'test'].reset_index(drop=True)
new = new_all[new_all.yr > 0].reset_index(drop=True)
rest_i, ho_i = sgkf(old, 5)[0]
ho = old.iloc[ho_i]
tr, va = tv(old.iloc[rest_i].reset_index(drop=True))
assert not (set(tr.cn_group_id) | set(va.cn_group_id)) & set(ho.cn_group_id) and not set(tr.cn_group_id) & set(va.cn_group_id)
write('split_old.json', dict(train=list(tr.coreid), val=list(va.coreid), test=list(ho.coreid) + list(new_all.coreid),
                             test_old=list(ho.coreid), test_new=list(new_all.coreid)),
      'Control of the deposition-year split: the older structures (group year < 2019) split into five parts stratified '
      'by label and grouped (StratifiedGroupKFold, shuffle, random_state 0); one part is held out (test_old), the rest is '
      'split 7:1 into training and validation; test_new = test set of the deposition-year split.')
rows = [dict(split='old', part=p, structures=len(x), groups=x.cn_group_id.nunique(), hydrophilic=int(x.KH_Label_binary.sum()))
        for p, x in (('train', tr), ('val', va), ('test_old', ho), ('test_new', new_all))]
for k, (a, b) in enumerate(sgkf(new, 5)):
    te = new.iloc[b]
    tr2, va2 = tv(new.iloc[a].reset_index(drop=True))
    assert not set(te.cn_group_id) & (set(tr2.cn_group_id) | set(va2.cn_group_id))
    write(f'split_new_fold{k}.json', dict(train=list(tr2.coreid), val=list(va2.coreid), test=list(te.coreid)),
          'Five-fold grouped cross-validation over the newer structures (group year >= 2019, known year), '
          'StratifiedGroupKFold(5, shuffle, random_state 0); validation = 1/8 of the rest.')
    rows += [dict(split=f'new_fold{k}', part=p, structures=len(x), groups=x.cn_group_id.nunique(),
                  hydrophilic=int(x.KH_Label_binary.sum())) for p, x in (('train', tr2), ('val', va2), ('test', te))]
pd.DataFrame(rows).to_csv(O / 'split_sizes.csv', index=False)
print(pd.DataFrame(rows).to_string(index=False))
