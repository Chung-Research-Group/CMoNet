#!/usr/bin/env python3
"""Instruction 33 R64 descriptive statistics (structure level).
(i)  share of structures with |log10 K_H + 3| < 0.5: pre-2019 (R49 train+val, known year) vs post-2019 (R49 test, all 591;
     and the 589 with known year).
(ii) linker combination = SMILES part of mofid-v2 (before the first space; mofid_v3_noOMS.csv); reference set = the
     pre-2019 training part of split_old.json (train + val = 4/5). Share of post-2019 structures (R49 test) and of old
     held-out structures whose linker combination occurs in the reference set. Structures with mofid-v2 'unknown' are
     reported separately (excluded from the 'known' denominator; counted as not found in the 'all' denominator)."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import json
from pathlib import Path
import numpy as np, pandas as pd
R = legacy('revision'); I = R / 'stageB_input'; H = legacy('revision/stageB_final_gcca/instr33') / 'r64'
T = pd.read_csv(I / 'split_other/time/time_assignment.csv')
tg = pd.read_csv(R / 'stageB/data/target_v3.csv'); lk = dict(zip(tg.coreid, np.log10(tg['K_H(mmol/g) Pa)'].astype(float))))
T['near'] = (T.coreid.map(lk) + 3).abs() < 0.5
rows = [dict(set=n, n=len(x), near_n=int(x.near.sum()), near_share=x.near.mean()) for n, x in
        (('pre-2019 (R49 train+val, known year)', T[T.part.isin(['train', 'val']) & (T.yr > 0)]),
         ('post-2019 (R49 test, 591)', T[T.part == 'test']), ('post-2019 known year (589)', T[(T.part == 'test') & (T.yr > 0)]))]
A = pd.DataFrame(rows); A.to_csv(H / 'desc_i_near_threshold.csv', index=False); print(A.to_string(index=False))
M = pd.read_csv(I / 'mefnet_v3_stageB_20261125/mofid/mofid_v3_noOMS.csv'); v2 = M['mofid-v2'].fillna('unknown').astype(str)
smi = dict(zip(M.coreid, v2.str.split(' ').str[0])); unk = {c for c, v in zip(M.coreid, v2) if v.strip().lower() == 'unknown' or v.upper().startswith('ERROR')}
sp = json.loads((H / 'splits/split_old.json').read_text())
ref = {smi[c] for c in sp['train'] + sp['val'] if c not in unk}
rows = []
for n, ids in (('post-2019 (R49 test)', sp['test_new']), ('old held-out', sp['test_old'])):
    kn = [c for c in ids if c not in unk]; f = sum(smi[c] in ref for c in kn)
    rows.append(dict(set=n, n=len(ids), n_known_v2=len(kn), n_unknown_v2=len(ids) - len(kn), found=f,
                     share_of_known=f / len(kn), share_of_all=f / len(ids)))
Bq = pd.DataFrame(rows); Bq.to_csv(H / 'desc_ii_linker_overlap.csv', index=False); print(Bq.to_string(index=False)); print('reference linker combinations', len(ref))
# sensitivity: the same with the SMILES part of mofid-v1 (structures with mofid-v1 'unknown' excluded)
s1 = dict(zip(M.coreid, M['mofid-v1'].fillna('unknown').astype(str))); u1 = {c for c, v in s1.items() if v.strip() == 'unknown'}
ref1 = {s1[c].split(' ')[0] for c in sp['train'] + sp['val'] if c not in u1}
r1 = []
for n, ids in (('post-2019 (R49 test)', sp['test_new']), ('old held-out', sp['test_old'])):
    kn = [c for c in ids if c not in u1]; f = sum(s1[c].split(' ')[0] in ref1 for c in kn)
    r1.append(dict(set=n, key='mofid-v1 SMILES', n=len(ids), n_known=len(kn), found=f, share_of_known=f / len(kn)))
pd.DataFrame(r1).to_csv(H / 'desc_ii_linker_overlap_mofid_v1.csv', index=False); print(pd.DataFrame(r1).to_string(index=False))
