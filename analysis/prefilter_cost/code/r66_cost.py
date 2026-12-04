#!/usr/bin/env python3
"""Instruction 33 item 3 (R66): CPU-time view of the R50 prefilter saving.
(1) R31 30 structures (results_revision/R31_cost/time_table_30.csv): Spearman between Widom wall time to 10 % relative
    error (widom10_wall_s; 7 of 30 extrapolated, as R31) and log10 K_H (database K_H, = target_v3); all 30 and the 23 measured.
(2) R50 prefilter of the GCCA analysis (stageB/analysis_gcca/prefilter_gas/recall_target_per_run.csv, targets 0.95 and
    0.90; t chosen on val per run): test materials ((group_id, y_true), mean predicted / true log10 K_H over structures, as
    r50_analyze_B.py) with score >= t are skipped. Count share = R50 test_skip_fraction (reproduced, checked).
    Time-weighted share (estimate) = sum over skipped materials of w(bin) / sum over all test materials of w(bin),
    w(bin) = median widom10_wall_s of the 30 structures in the material's true log10 K_H bin; bins (-inf,-5), [-5,-4),
    [-4,-3), [-3,inf) (main: all 30; sensitivity: 23 measured only). No new structures were measured.
    Aggregation as R50: seed mean per split, mean (SD) over 5 splits."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
R = legacy('revision'); O = legacy('revision/stageB_final_gcca/instr33') / 'r66'
T = pd.read_csv(R / 'results_revision/R31_cost/time_table_30.csv'); T['log10_KH'] = np.log10(T.K_H_database)
tg = pd.read_csv(R / 'stageB/data/target_v3.csv'); tg = dict(zip(tg.coreid, np.log10(tg['K_H(mmol/g) Pa)'].astype(float))))
assert np.allclose(T.log10_KH, T.mof_id.map(tg))
sp = []
for lab, x in (('all 30', T), ('23 measured', T[T.widom10_basis == 'measured'])):
    r = spearmanr(x.log10_KH, x.widom10_wall_s); sp.append(dict(set=lab, n=len(x), spearman_rho=r.statistic, p=r.pvalue))
SP = pd.DataFrame(sp); SP.to_csv(O / 'spearman_widom_vs_logKH.csv', index=False); print(SP.to_string(index=False))
EDGES = [-np.inf, -5, -4, -3, np.inf]; LAB = ['<-5', '-5..-4', '-4..-3', '>=-3']
T['bin'] = pd.cut(T.log10_KH, EDGES, right=False, labels=LAB)
W = {}
for lab, x in (('all30', T), ('measured23', T[T.widom10_basis == 'measured'])):
    W[lab] = x.groupby('bin', observed=False).widom10_wall_s.median()
BW = pd.DataFrame({f'median_s_{k}': v for k, v in W.items()}); BW['n_all30'] = T.groupby('bin', observed=False).size()
BW['n_measured23'] = T[T.widom10_basis == 'measured'].groupby('bin', observed=False).size(); BW.to_csv(O / 'bin_median_time.csv'); print(BW)
RT = pd.read_csv(R / 'stageB/analysis_gcca/prefilter_gas/recall_target_per_run.csv')
rows = []
for _, r in RT.iterrows():
    d = pd.read_csv(R / f'stageB/runs/group/{r.run}/test_predictions.csv')
    m = d.groupby(['group_id', 'y_true'], as_index=False)[['log10_KH_true', 'log10_KH_pred']].mean()
    skip = m.log10_KH_pred.values >= r.t; assert abs(skip.mean() - r.test_skip_fraction) < 1e-12
    b = pd.cut(m.log10_KH_true, EDGES, right=False, labels=LAB)
    row = dict(run=r.run, split=r.split, seed=r.seed, target=r.target, n=len(m), skip_count_share=skip.mean())
    for k, w in W.items():
        ww = b.map(w).astype(float).values; row[f'skip_time_share_{k}'] = ww[skip].sum() / ww.sum()
    rows.append(row)
P = pd.DataFrame(rows); P.to_csv(O / 'prefilter_time_weighted_per_run.csv', index=False)
C = ['skip_count_share', 'skip_time_share_all30', 'skip_time_share_measured23']
S = P.groupby(['target', 'split'])[C].mean().groupby('target').agg(['mean', 'std']).round(4); S.to_csv(O / 'prefilter_time_weighted_summary.csv'); print(S.T)
