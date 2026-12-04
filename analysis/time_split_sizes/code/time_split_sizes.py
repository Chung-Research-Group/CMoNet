#!/usr/bin/env python3
"""Instruction 31 item 3: R49 time split (stageB_input/split_other/time/split_time.json) set sizes.
Per set: structures, MOFs (evaluation units = (CrystalNets group_id, label) inside the set), hydrophilic share (structures
and units), year range of the structures (year = first 4 digits of coreid; 0000 = unknown, counted separately) and of the
group years (time_assignment.csv). Also the number of test evaluation units of each time-split model run."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import json, sys
from pathlib import Path
import pandas as pd
R = legacy('revision'); B = R / 'stageB'; I = R / 'stageB_input'
O = legacy('revision/stageB_final_gcca/instr31') / '3_time_split'
sys.path.insert(0, str(B / 'analysis_gcca'))
from common_B import LAB, GID, TIME_MODELS, RUNS, read_pred, mat   # noqa: E402
sp = json.loads((I / 'split_other/time/split_time.json').read_text())
TA = pd.read_csv(I / 'split_other/time/time_assignment.csv')
rows = []
for s in ('train', 'val', 'test'):
    ids = sp[s]; yr = pd.Series([int(c[:4]) for c in ids]); kn = yr[yr > 0]
    u = pd.DataFrame({'g': [GID[c] for c in ids], 'y': [LAB[c] for c in ids]}).drop_duplicates()
    rows.append(dict(set=s, structures=len(ids), units=len(u), hydrophilic_structures=sum(LAB[c] for c in ids),
                     hydrophilic_frac_structures=round(sum(LAB[c] for c in ids) / len(ids), 4),
                     hydrophilic_units=int(u.y.sum()), hydrophilic_frac_units=round(u.y.mean(), 4),
                     year_min=int(kn.min()), year_max=int(kn.max()), structures_year_unknown=int((yr == 0).sum())))
T = pd.DataFrame(rows); T.to_csv(O / 'time_split_sizes.csv', index=False); print(T.to_string(index=False))
print('excluded', sp['excluded']); print(TA.columns.tolist())
mr = []
for lab, (exp, pre) in TIME_MODELS.items():
    for s in (22, 32, 42):
        d = RUNS / exp / f'{pre}_time_s{s}'
        if (d / 'test_predictions.csv').exists():
            x = read_pred(d); mr.append(dict(model=lab, seed=s, test_structures=len(x), test_units=len(mat(x))))
M = pd.DataFrame(mr); M.to_csv(O / 'time_test_units_per_model.csv', index=False); print(M.to_string(index=False))
