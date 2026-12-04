#!/usr/bin/env python3
"""Compare raw/<mof>_<method>_n<k>.npy: nmax=1 vs nmax=3 (and 3 vs 5 for the narrowest cell).
Outputs: ../ewald_nmax_comparison.csv, printed table.
max_abs_diff_in_train_std (new method only): max|d| / dataset std of the channel (inputs_v2/norm_stats/group_fold0.json),
the scale the model actually sees after standardisation."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
from pathlib import Path
import numpy as np, pandas as pd
HERE = legacy('revision/results_revision/R18_ewald_convergence/code'); RAW = HERE.parent / 'raw'
W = pd.read_csv(HERE.parent / 'cell_widths.csv').set_index('mof_id')
SEL = {'2022[Ce][nan]3[ASR]1': 'narrowest cell (min width)', '2014[Cd][svg]3[ASR]1': '2nd percentile of min width',
       '2022[Zn][nan]3[ASR]16': '2nd percentile of min lattice length', '2012[Co][sqp]3[ASR]1': 'median of min width'}
CH = ['phi', 'Ex', 'Ey', 'Ez']
z = lambda x: (x - x.mean()) / x.std()
import json
NS = json.load(open(legacy('revision/inputs_v2/norm_stats/group_fold0.json')))['std']  # new method: training scale
rows = []
for m, why in SEL.items():
    for meth in ('old', 'new'):
        for a, b in ((1, 3), (3, 5), (1, 5)):
            fa, fb = RAW / f'{m}_{meth}_n{a}.npy', RAW / f'{m}_{meth}_n{b}.npy'
            if not (fa.exists() and fb.exists()): continue
            A, B = np.load(fa), np.load(fb)
            for i, c in enumerate(CH):
                d = B[i] - A[i]
                rows.append(dict(mof_id=m, selection=why, min_width_A=W.loc[m, 'min_width'], min_length_A=W.loc[m, 'min_length'],
                                 n_atoms=W.loc[m, 'n_atoms'], method=meth, nmax_a=a, nmax_b=b, channel=c, n_points=A.shape[1],
                                 max_abs_diff=np.abs(d).max(), mean_abs_diff=np.abs(d).mean(), sd_diff=d.std(),
                                 max_abs_diff_minus_mean=np.abs(d - d.mean()).max(),
                                 sd_grid_a=A[i].std(), ratio_maxdiff_to_sd=np.abs(d).max() / A[i].std(),
                                 pearson_r=np.corrcoef(A[i], B[i])[0, 1], max_abs_z_diff=np.abs(z(B[i]) - z(A[i])).max(),
                                 mean_abs_z_diff=np.abs(z(B[i]) - z(A[i])).mean(),
                                 max_abs_diff_in_train_std=(np.abs(d).max() / NS[i]) if meth == 'new' else np.nan))
R = pd.DataFrame(rows); R.to_csv(HERE.parent / 'ewald_nmax_comparison.csv', index=False)
pd.set_option('display.width', 250)
print(R[R.channel == 'phi'][['mof_id', 'min_width_A', 'method', 'nmax_a', 'nmax_b', 'n_points', 'max_abs_diff', 'sd_diff',
                             'max_abs_diff_minus_mean', 'sd_grid_a', 'pearson_r', 'max_abs_z_diff', 'max_abs_diff_in_train_std']].to_string(index=False, float_format=lambda x: f'{x:.6g}'))
print(R[(R.channel != 'phi') & (R.nmax_a == 1) & (R.nmax_b == 3)].groupby(['mof_id', 'method'])[['max_abs_diff', 'sd_grid_a', 'pearson_r']].agg(
    {'max_abs_diff': 'max', 'sd_grid_a': 'min', 'pearson_r': 'min'}).to_string())
