#!/usr/bin/env python3
"""Instruction 31 item 2: test evaluation units (group_id, label) that MOFormer did not handle in each group-cv5 split,
and whether the same MOFid occurs in that split's train or val structures.
Not handled = no structure of the unit in moformer_f{k}_s{22,32,42}/test_predictions.csv (same set for the 3 seeds, checked).
All 404 structures MOFormer could not use have mofid-v1 = 'unknown', so the MOFid is taken from mofid-v2
(mofid_v3_noOMS.csv), key = the part before ';' (name suffix removed). Two keys: full (SMILES + topology/cat) and SMILES only.
A unit 'has the same MOFid in train/val' if any of its structures' key equals the key of any train or val structure.
Units whose structures all have mofid-v2 = 'unknown' cannot be checked and are counted separately."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import json, sys
from pathlib import Path
import pandas as pd
R = legacy('revision'); B = R / 'stageB'; I = R / 'stageB_input'
O = legacy('revision/stageB_final_gcca/instr31') / '2_moformer_subset'
M = pd.read_csv(I / 'mefnet_v3_stageB_20261125/mofid/mofid_v3_noOMS.csv')
v2 = M['mofid-v2'].fillna('unknown').astype(str)
full = dict(zip(M.coreid, v2.str.split(';').str[0].str.strip()))
smi = dict(zip(M.coreid, v2.str.split(' ').str[0]))
unk = {c for c, v in zip(M.coreid, v2) if v.strip().lower() in ('unknown', '', 'nan') or v.upper().startswith('ERROR')}
G = pd.read_csv(I / 'grouping_cn/groups_2676/split_assignment_new.csv', usecols=['coreid', 'group_id']); G = dict(zip(G.coreid, G.group_id))
L = pd.read_csv(B / 'data/labels_v3.csv'); L = dict(zip(L.mof_id, L.label.astype(int)))
rows, det = [], []
for k in range(5):
    sp = json.loads((I / f'split_v2keep_cn/cv5_folds/split_fold{k}.json').read_text())
    sets = [set(pd.read_csv(B / f'runs/moformer/moformer_f{k}_s{s}/test_predictions.csv').mof_id) for s in (22, 32, 42)]
    assert sets[0] == sets[1] == sets[2]; done = sets[0]
    trv = [c for c in sp['train'] + sp['val'] if c not in unk]
    kf, ks = {full[c] for c in trv}, {smi[c] for c in trv}
    units = {}
    for c in sp['test']:
        units.setdefault((G[c], L[c]), []).append(c)
    nh = {u: cs for u, cs in units.items() if not any(c in done for c in cs)}
    for u, cs in nh.items():
        known = [c for c in cs if c not in unk]
        det.append(dict(split=k, group_id=u[0], label=u[1], n_structures=len(cs), n_with_mofid_v2=len(known),
                        same_full_in_trainval=any(full[c] in kf for c in known), same_smiles_in_trainval=any(smi[c] in ks for c in known),
                        structures=';'.join(cs)))
    d = pd.DataFrame([x for x in det if x['split'] == k])
    ck = d[d.n_with_mofid_v2 > 0]
    rows.append(dict(split=k, test_units=len(units), unhandled_units=len(nh), unhandled_structures=int(d.n_structures.sum()),
                     checkable_units=len(ck), same_full=int(ck.same_full_in_trainval.sum()), same_smiles=int(ck.same_smiles_in_trainval.sum()),
                     unknown_v2_units=len(d) - len(ck)))
T = pd.DataFrame(rows); s = T.drop(columns='split').sum(); s['split'] = 'total'; T = pd.concat([T, s.to_frame().T])
for c in ('same_full', 'same_smiles'):
    T[f'{c}_frac_of_checkable'] = (T[c] / T.checkable_units).astype(float).round(4)
    T[f'{c}_frac_of_unhandled'] = (T[c] / T.unhandled_units).astype(float).round(4)
T.to_csv(O / 'moformer_unhandled_summary.csv', index=False); pd.DataFrame(det).to_csv(O / 'moformer_unhandled_units.csv', index=False)
print(T.to_string(index=False))
