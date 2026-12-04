#!/usr/bin/env python3
"""Main text, Section 2.1 (label and reference pressure): the reference pressure p_KH of each simulation, the number of
hydrophobic MOFs simulated at 1,000 Pa or higher, the agreement of a fixed-pressure classification with the label at 1, 10
and 100 Pa, and the share of near-threshold MOFs whose class changes between 10 and 100 Pa.
Input: data/source_dataset_v1/raw/ASR_water.csv (CoRE MOF 2024 water simulations: pressure list, loading list, q_KH, p_KH,
K_H) and the label tables of the two datasets (paper v1 2,611 structures; stage B v3 2,674 structures).
Fixed-pressure classification at P0: K_H(P0) = loading(P0) / P0, converted to mmol/(g Pa) with the factor of the structure
(K_H(mmol/g Pa) * p_KH / q_KH); hydrophilic if K_H(P0) >= 1e-3 (log10 K_H >= -3, the label threshold). Only structures
whose pressure list contains P0 are counted ("the structures simulated at that pressure").
Near threshold: |log10 K_H + 3| <= 0.5; class change between 10 and 100 Pa among those simulated at both.
Output: reference_pressure.csv (one row per dataset)."""
import os
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(os.environ.get('CMONET_ROOT') or next(p for p in Path(__file__).resolve().parents if (p / '.cmonet_root').exists()))
W = pd.read_csv(ROOT / 'data/source_dataset_v1/raw/ASR_water.csv')
SETS = {'paper v1 (2,611 structures)': ROOT / 'data/source_dataset_v1/id_prop_noOMS_binary.csv',
        'stage B v3 (2,674 structures)': ROOT / 'data/dataset_v3/dataset/id_prop_noOMS_binary.csv'}


def at(row, p0):
    ps = [float(x) for x in str(row['Pressure (Pa)']).split(',')]; ls = [float(x) for x in str(row['Loading (Molecules/Supercell)']).split(',')]
    for p, l in zip(ps, ls):
        if p == p0:
            return l / p0 * row['K_H(mmol/g) Pa)'] * row['p_KH(Pa)'] / row['q_KH(molecule/supercell)']
    return np.nan


rows = []
for name, f in SETS.items():
    lab = pd.read_csv(f)
    ycol = 'KH_Label_binary' if 'KH_Label_binary' in lab else [c for c in lab.columns if 'Label' in c][0]
    d = lab[['coreid', ycol]].merge(W, on='coreid', how='left'); assert d['p_KH(Pa)'].notna().all(), name
    y = d[ycol].astype(int)
    r = dict(dataset=name, n=len(d), n_hydrophilic=int(y.sum()), max_pKH_hydrophilic_Pa=d.loc[y == 1, 'p_KH(Pa)'].max(),
             n_hydrophobic_pKH_ge_1000=int(((y == 0) & (d['p_KH(Pa)'] >= 1000)).sum()), n_hydrophobic=int((y == 0).sum()))
    k = {}
    for p0 in (1.0, 10.0, 100.0):
        k[p0] = d.apply(lambda x: at(x, p0), axis=1); m = k[p0].notna()
        r[f'n_simulated_{p0:g}Pa'] = int(m.sum()); r[f'agreement_{p0:g}Pa_pct'] = round(100 * ((k[p0][m] >= 1e-3).astype(int) == y[m]).mean(), 2)
    near = (np.log10(d['K_H(mmol/g) Pa)']) + 3).abs() <= 0.5; both = near & k[10.0].notna() & k[100.0].notna()
    r['n_near_threshold_both_10_100Pa'] = int(both.sum())
    r['class_change_10_vs_100Pa_pct'] = round(100 * ((k[10.0][both] >= 1e-3) != (k[100.0][both] >= 1e-3)).mean(), 1)
    rows.append(r)
T = pd.DataFrame(rows); T.to_csv(Path(__file__).resolve().parent / 'reference_pressure.csv', index=False); print(T.T.to_string())
