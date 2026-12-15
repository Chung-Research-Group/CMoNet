#!/usr/bin/env python3
"""Table S2: compare the grids with nmax = 1 (used for all grids) and 3 (and 3 / 5 for the narrowest cell).

Per structure, pair of settings and channel: maximum, mean and SD of the difference, its maximum after removing the mean,
SD of the first grid, Pearson r, maximum and mean difference after standardising each grid, and the maximum difference
in units of the training SD of the channel (the scale the model sees). The SD used for Table S2 is that of the training
set of split 1 when the table was made (NS below); data/norm_stats/norm_group/cv5_fold0.json of the final data set differs
from it by less than 0.5% (NS_FINAL, reported as max_abs_diff_in_train_std_final).
Inputs: raw/<mof_id>_n<k>.npy (ewald_nmax.py), cell_widths.csv. Output: ewald_nmax_comparison.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import DATA, out_dir  # noqa: E402

HERE = Path(__file__).resolve().parent
RAW = HERE / 'raw'
W = pd.read_csv(HERE / 'cell_widths.csv').set_index('mof_id')
SEL = {'2022[Ce][nan]3[ASR]1': 'narrowest cell (min width)', '2014[Cd][svg]3[ASR]1': '2nd percentile of min width',
       '2022[Zn][nan]3[ASR]16': '2nd percentile of min lattice length', '2012[Co][sqp]3[ASR]1': 'median of min width'}
CH = ['phi', 'Ex', 'Ey', 'Ez']
NS = [0.30231058969702007, 0.08680703733416313, 0.09703326472600575, 0.0976425112391106]   # phi, Ex, Ey, Ez
NS_FINAL = json.load(open(DATA / 'norm_stats/norm_group/cv5_fold0.json'))['std']


def z(x):
    """Standardise over the points of one grid."""
    return (x - x.mean()) / x.std()


rows = []
for m, why in SEL.items():
    for a, b in ((1, 3), (3, 5), (1, 5)):
        fa, fb = RAW / f'{m}_n{a}.npy', RAW / f'{m}_n{b}.npy'
        if not (fa.exists() and fb.exists()):
            continue
        A, B = np.load(fa), np.load(fb)
        for i, c in enumerate(CH):
            d = B[i] - A[i]
            rows.append(dict(mof_id=m, selection=why, min_width_A=W.loc[m, 'min_width'], min_length_A=W.loc[m, 'min_length'],
                             n_atoms=W.loc[m, 'n_atoms'], nmax_a=a, nmax_b=b, channel=c, n_points=A.shape[1],
                             max_abs_diff=np.abs(d).max(), mean_abs_diff=np.abs(d).mean(), sd_diff=d.std(),
                             max_abs_diff_minus_mean=np.abs(d - d.mean()).max(), sd_grid_a=A[i].std(),
                             ratio_maxdiff_to_sd=np.abs(d).max() / A[i].std(), pearson_r=np.corrcoef(A[i], B[i])[0, 1],
                             max_abs_z_diff=np.abs(z(B[i]) - z(A[i])).max(), mean_abs_z_diff=np.abs(z(B[i]) - z(A[i])).mean(),
                             max_abs_diff_in_train_std=np.abs(d).max() / NS[i],
                             max_abs_diff_in_train_std_final=np.abs(d).max() / NS_FINAL[i]))
R = pd.DataFrame(rows)
R.to_csv(out_dir('data_and_evaluation/ewald_convergence') / 'ewald_nmax_comparison.csv', index=False)
print(R[R.channel == 'phi'][['mof_id', 'nmax_a', 'nmax_b', 'max_abs_diff', 'pearson_r', 'max_abs_diff_in_train_std']].to_string(index=False))
