#!/usr/bin/env python3
"""Structures of the data set (2,674) whose water simulation in CoRE MOF 2024 is flagged GEMC_Error or GEMC_Incomplete
(column Sim_Status of data/raw/ASR_water.csv). Output: analysis/data_and_evaluation/gemc_flags/gemc_flagged_structures.csv
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import DATA, LABF, out_dir  # noqa: E402

L = pd.read_csv(LABF)
W = pd.read_csv(DATA / 'raw/ASR_water.csv', low_memory=False)
m = L.merge(W[['coreid', 'Sim_Status', 'KH_Classes', 'K_H(mmol/g) Pa)']], left_on='mof_id', right_on='coreid', how='left')
assert m.coreid.notna().all()
f = m[m.Sim_Status.isin(['GEMC_Error', 'GEMC_Incomplete'])]
f.to_csv(out_dir('data_and_evaluation/gemc_flags') / 'gemc_flagged_structures.csv', index=False)
print('flagged', len(f), f.Sim_Status.value_counts().to_dict(), 'label', f.label.value_counts().to_dict())
