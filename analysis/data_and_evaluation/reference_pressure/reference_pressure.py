#!/usr/bin/env python3
"""Section 2.1: reference pressure p_KH of the K_H values and its effect on the labels (2,674 structures).

Reports the largest p_KH among the hydrophilic structures, the number of hydrophobic structures with p_KH >= 1,000 Pa, the
agreement of a fixed-pressure classification with the label at 1, 10 and 100 Pa, and the share of near-threshold
structures whose class changes between 10 and 100 Pa.
Fixed-pressure classification at P0: K_H(P0) = loading(P0) / P0, converted to mmol/(g Pa) with the factor of the
structure (K_H * p_KH / q_KH); hydrophilic if K_H(P0) >= 1e-3. Only structures simulated at P0 are counted.
Near threshold: |log10 K_H + 3| <= 0.5.
Inputs: data/raw/ASR_water.csv (CoRE MOF 2024 water simulations), data/labels.csv.
Output: analysis/data_and_evaluation/reference_pressure/reference_pressure.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import DATA, LABF, out_dir  # noqa: E402

W = pd.read_csv(DATA / 'raw/ASR_water.csv')


def at(row, p0):
    """K_H at pressure p0 from the loading list (NaN if p0 was not simulated)."""
    ps = [float(x) for x in str(row['Pressure (Pa)']).split(',')]
    ls = [float(x) for x in str(row['Loading (Molecules/Supercell)']).split(',')]
    for p, ld in zip(ps, ls):
        if p == p0:
            return ld / p0 * row['K_H(mmol/g) Pa)'] * row['p_KH(Pa)'] / row['q_KH(molecule/supercell)']
    return np.nan


lab = pd.read_csv(LABF).rename(columns={'mof_id': 'coreid'})
d = lab.merge(W, on='coreid', how='left')
assert d['p_KH(Pa)'].notna().all()
y = d['label'].astype(int)
r = dict(n=len(d), n_hydrophilic=int(y.sum()), max_pKH_hydrophilic_Pa=d.loc[y == 1, 'p_KH(Pa)'].max(),
         n_hydrophobic_pKH_ge_1000=int(((y == 0) & (d['p_KH(Pa)'] >= 1000)).sum()), n_hydrophobic=int((y == 0).sum()))
k = {}
for p0 in (1.0, 10.0, 100.0):
    k[p0] = d.apply(lambda x: at(x, p0), axis=1)
    m = k[p0].notna()
    r[f'n_simulated_{p0:g}Pa'] = int(m.sum())
    r[f'agreement_{p0:g}Pa_pct'] = round(100 * ((k[p0][m] >= 1e-3).astype(int) == y[m]).mean(), 2)
near = (np.log10(d['K_H(mmol/g) Pa)']) + 3).abs() <= 0.5
both = near & k[10.0].notna() & k[100.0].notna()
r['n_near_threshold_both_10_100Pa'] = int(both.sum())
r['class_change_10_vs_100Pa_pct'] = round(100 * ((k[10.0][both] >= 1e-3) != (k[100.0][both] >= 1e-3)).mean(), 1)
T = pd.DataFrame([r])
T.to_csv(out_dir('data_and_evaluation/reference_pressure') / 'reference_pressure.csv', index=False)
print(T.T.to_string())
