#!/usr/bin/env python3
"""Descriptive statistics of the deposition-year split (per structure; Section 3.5).

(i)  share of structures with |log10 K_H + 3| < 0.5 among the older (training and validation of the deposition-year
     split, known year) and the newer structures (its test set: all 591, and the 589 of known year).
(ii) linker combination = SMILES part of mofid-v2 (data/filtered/mofid.csv); reference = training and validation of
     data/splits/time_split_control/split_old.json. Share of the newer structures and of the held-out older structures
     whose linker combination occurs in the reference; structures with mofid-v2 'unknown' are counted separately
     (left out of the 'known' denominator, counted as not found in the 'all' denominator).
Outputs (analysis/generalization/time_split_control/): desc_i_near_threshold.csv, desc_ii_linker_overlap.csv
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import DATA, KH, MOFID, TIMED, out_dir  # noqa: E402

H = out_dir('generalization/time_split_control')
T = pd.read_csv(TIMED / 'time_assignment.csv')
T['near'] = (T.coreid.map(KH) + 3).abs() < 0.5
rows = [dict(set=n, n=len(x), near_n=int(x.near.sum()), near_share=x.near.mean()) for n, x in
        (('pre-2019 (time-split train+val, known year)', T[T.part.isin(['train', 'val']) & (T.yr > 0)]),
         ('post-2019 (time-split test, 591)', T[T.part == 'test']),
         ('post-2019 known year (589)', T[(T.part == 'test') & (T.yr > 0)]))]
pd.DataFrame(rows).to_csv(H / 'desc_i_near_threshold.csv', index=False)
M = pd.read_csv(MOFID)
v2 = M['mofid-v2'].fillna('unknown').astype(str)
smi = dict(zip(M.coreid, v2.str.split(' ').str[0]))
unk = {c for c, v in zip(M.coreid, v2) if v.strip().lower() == 'unknown' or v.upper().startswith('ERROR')}
sp = json.loads((DATA / 'splits/time_split_control/split_old.json').read_text())
ref = {smi[c] for c in sp['train'] + sp['val'] if c not in unk}
rows = []
for n, ids in (('post-2019 (time-split test)', sp['test_new']), ('old held-out', sp['test_old'])):
    kn = [c for c in ids if c not in unk]
    f = sum(smi[c] in ref for c in kn)
    rows.append(dict(set=n, n=len(ids), n_known_v2=len(kn), n_unknown_v2=len(ids) - len(kn), found=f,
                     share_of_known=f / len(kn), share_of_all=f / len(ids)))
pd.DataFrame(rows).to_csv(H / 'desc_ii_linker_overlap.csv', index=False)
print(pd.DataFrame(rows).to_string(index=False))
