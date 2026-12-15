#!/usr/bin/env python3
"""Test MOFs (group_id, label) of each grouped split that MOFormer did not process, and whether the same MOFid occurs among
the training or validation structures of that split.

Not processed = no structure of the MOF in moformer_f{k}_s{22,32,42}/test_predictions.csv (the same set for the three
seeds, checked). The structures MOFormer cannot use have mofid-v1 = 'unknown', so the MOFid is taken from mofid-v2
(data/filtered/mofid.csv), key = the part before ';'. Two keys: full (SMILES + topology) and SMILES only. MOFs whose
structures all have mofid-v2 = 'unknown' cannot be checked and are counted separately.
Outputs (analysis/main_results/moformer_unhandled_units/): moformer_unhandled_summary.csv, moformer_unhandled_units.csv
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import GID as G, LAB as L, MOFID, RUNS, out_dir, split_json  # noqa: E402

O = out_dir('main_results/moformer_unhandled_units')
M = pd.read_csv(MOFID)
v2 = M['mofid-v2'].fillna('unknown').astype(str)
full = dict(zip(M.coreid, v2.str.split(';').str[0].str.strip()))
smi = dict(zip(M.coreid, v2.str.split(' ').str[0]))
unk = {c for c, v in zip(M.coreid, v2) if v.strip().lower() in ('unknown', '', 'nan') or v.upper().startswith('ERROR')}
rows, det = [], []
for k in range(5):
    sp = split_json(k)
    sets = [set(pd.read_csv(RUNS / f'moformer/moformer_f{k}_s{s}/test_predictions.csv').mof_id) for s in (22, 32, 42)]
    assert sets[0] == sets[1] == sets[2]
    done = sets[0]
    trv = [c for c in sp['train'] + sp['val'] if c not in unk]
    kf, ks = {full[c] for c in trv}, {smi[c] for c in trv}
    units = {}
    for c in sp['test']:
        units.setdefault((G[c], L[c]), []).append(c)
    nh = {u: cs for u, cs in units.items() if not any(c in done for c in cs)}
    for u, cs in nh.items():
        known = [c for c in cs if c not in unk]
        det.append(dict(split=k, group_id=u[0], label=u[1], n_structures=len(cs), n_with_mofid_v2=len(known),
                        same_full_in_trainval=any(full[c] in kf for c in known),
                        same_smiles_in_trainval=any(smi[c] in ks for c in known), structures=';'.join(cs)))
    d = pd.DataFrame([x for x in det if x['split'] == k])
    ck = d[d.n_with_mofid_v2 > 0]
    rows.append(dict(split=k, test_units=len(units), unhandled_units=len(nh), unhandled_structures=int(d.n_structures.sum()),
                     checkable_units=len(ck), same_full=int(ck.same_full_in_trainval.sum()),
                     same_smiles=int(ck.same_smiles_in_trainval.sum()), unknown_v2_units=len(d) - len(ck)))
T = pd.DataFrame(rows)
s = T.drop(columns='split').sum()
s['split'] = 'total'
T = pd.concat([T, s.to_frame().T])
for c in ('same_full', 'same_smiles'):
    T[f'{c}_frac_of_checkable'] = (T[c] / T.checkable_units).astype(float).round(4)
    T[f'{c}_frac_of_unhandled'] = (T[c] / T.unhandled_units).astype(float).round(4)
T.to_csv(O / 'moformer_unhandled_summary.csv', index=False)
pd.DataFrame(det).to_csv(O / 'moformer_unhandled_units.csv', index=False)
print(T.to_string(index=False))
