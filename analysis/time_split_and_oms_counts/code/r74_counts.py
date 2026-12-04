#!/usr/bin/env python3
"""Instruction 36 R74 (a): where 5,132 and 5,126 come from, and the 6 structures in between (read-only recount).
Output r74_counts.csv (one row per count step) and r74_missing6.csv (the 6 IDs with the reason)."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import json
from pathlib import Path
import numpy as np, pandas as pd
R = legacy(''); F = R / 'revision/stageB_input/features_withOMS_add'; O = legacy('revision/stageB_final_gcca/instr36')
lab = pd.read_csv(F / 'labels_withOMS_5132.csv'); reg = pd.read_csv(F / 'labels_withOMS_reg_5126.csv'); tg = pd.read_csv(F / 'target_withOMS.csv')
v3 = pd.read_csv(R / 'revision/stageB_input/mefnet_v3_stageB_20261125/dataset/id_prop_withOMS_binary.csv')
aw = pd.read_csv(R / 'MEFNet_package/data/raw/ASR_water.csv').set_index('coreid')['K_H(mmol/g) Pa)'].astype(float)
miss = sorted(set(lab.mof_id) - set(reg.mof_id)); M = pd.read_csv(F / 'target_missing_KH.csv').set_index('coreid')
assert set(miss) == set(M.index) and set(reg.mof_id) == set(tg.coreid) and lab.mof_id.is_unique and reg.mof_id.is_unique
gr = [m for m in lab.mof_id if not (F / 'graphs_all' / f'{m}.npz').exists()]; gd = [m for m in lab.mof_id if not (F / 'grids_all' / f'{m}.npz').exists()]
rows = [dict(step='labeled CR MOFs with OMS (classification set; = v3 id_prop_withOMS_binary.csv ids)', n=len(lab),
             file=str(F / 'labels_withOMS_5132.csv'), note=f'v3 id_prop_withOMS_binary rows {len(v3)}, same ids {set(v3.coreid) == set(lab.mof_id)}'),
        dict(step='of these, with a finite K_H (regression set, R33 with-OMS training table)', n=len(reg),
             file=str(F / 'labels_withOMS_reg_5126.csv') + ' ; ' + str(F / 'target_withOMS.csv'), note='label <=> log10 K_H > -3 for all'),
        dict(step='difference (no finite K_H; classification only)', n=len(miss), file=str(F / 'target_missing_KH.csv'),
             note=f'graph missing {len(gr)}, grid missing {len(gd)} of 5,132; duplicate ids 0')]
pd.DataFrame(rows).to_csv(O / 'r74_counts.csv', index=False)
X = M.loc[miss, ['refcode', 'Has_OMS', 'KH_Classes_internal', 'label']].copy()
X['in_ASR_water'] = [m in aw.index for m in miss]; X['K_H_in_ASR_water'] = [aw.get(m, np.nan) for m in miss]
X['reason'] = ['not in ASR_water.csv' if m not in aw.index else 'K_H NaN in ASR_water.csv' for m in miss]
X['graph_exists'] = [m not in gr for m in miss]; X['grid_exists'] = [m not in gd for m in miss]
X.rename_axis('mof_id').to_csv(O / 'r74_missing6.csv'); print(pd.DataFrame(rows).to_string(index=False)); print(X.to_string())
