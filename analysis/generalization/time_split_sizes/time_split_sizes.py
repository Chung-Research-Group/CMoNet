#!/usr/bin/env python3
"""Sizes of the deposition-year split (data/splits/split_other/time/split_time.json; Table S22).

Per set: structures, MOFs ((group_id, label) within the set), hydrophilic share of both, and the year range of the
structures (year = first four digits of the CoRE MOF id; 0000 = unknown, counted separately). Also the number of test
MOFs of each model run on this split.
Outputs (analysis/generalization/time_split_sizes/): time_split_sizes.csv, time_test_units_per_model.csv
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import GID, LAB, RUNS, TIMED, TIME_MODELS, mat, out_dir, read_pred  # noqa: E402

O = out_dir('generalization/time_split_sizes')
sp = json.loads((TIMED / 'split_time.json').read_text())
rows = []
for s in ('train', 'val', 'test'):
    ids = sp[s]
    yr = pd.Series([int(c[:4]) for c in ids])
    kn = yr[yr > 0]
    u = pd.DataFrame({'g': [GID[c] for c in ids], 'y': [LAB[c] for c in ids]}).drop_duplicates()
    rows.append(dict(set=s, structures=len(ids), units=len(u), hydrophilic_structures=sum(LAB[c] for c in ids),
                     hydrophilic_frac_structures=round(sum(LAB[c] for c in ids) / len(ids), 4),
                     hydrophilic_units=int(u.y.sum()), hydrophilic_frac_units=round(u.y.mean(), 4),
                     year_min=int(kn.min()), year_max=int(kn.max()), structures_year_unknown=int((yr == 0).sum())))
pd.DataFrame(rows).to_csv(O / 'time_split_sizes.csv', index=False)
mr = []
for lab, (exp, pre) in TIME_MODELS.items():
    for s in (22, 32, 42):
        x = read_pred(RUNS / exp / f'{pre}_time_s{s}')
        mr.append(dict(model=lab, seed=s, test_structures=len(x), test_units=len(mat(x))))
pd.DataFrame(mr).to_csv(O / 'time_test_units_per_model.csv', index=False)
print(pd.DataFrame(rows).to_string(index=False))
