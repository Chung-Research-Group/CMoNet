#!/usr/bin/env python3
"""Instruction 31 item 4: structures of the stage B dataset (2,674, stageB/data/labels_v3.csv) whose Sim_Status in
MEFNet_package/data/raw/ASR_water.csv is GEMC_Error or GEMC_Incomplete (the only GEMC flags found; no GEMC column exists in
the v3 bundle tables)."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
from pathlib import Path
import pandas as pd
R = legacy(''); O = legacy('revision/stageB_final_gcca/instr31') / '4_gemc'
L = pd.read_csv(R / 'revision/stageB/data/labels_v3.csv'); T = pd.read_csv(R / 'revision/stageB/data/target_v3.csv')
W = pd.read_csv(R / 'MEFNet_package/data/raw/ASR_water.csv', low_memory=False)
print('ASR_water rows', len(W), 'duplicated coreid', W.coreid.duplicated().sum()); print(W.Sim_Status.value_counts(dropna=False).to_string())
m = L.merge(W[['coreid', 'Sim_Status', 'KH_Classes', 'K_H(mmol/g) Pa)']], left_on='mof_id', right_on='coreid', how='left')
print('stage B structures', len(L), 'not in ASR_water', m.coreid.isna().sum())
print(m.Sim_Status.value_counts(dropna=False).to_string())
f = m[m.Sim_Status.isin(['GEMC_Error', 'GEMC_Incomplete'])]
f.to_csv(O / 'gemc_flagged_structures.csv', index=False)
print('flagged', len(f), f.Sim_Status.value_counts().to_dict(), 'label', f.label.value_counts().to_dict())
print('flagged with KH_Classes', f.KH_Classes.value_counts().to_dict())
