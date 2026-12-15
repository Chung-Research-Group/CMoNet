#!/usr/bin/env python3
"""Share of the Widom insertion time saved by the screening of Table S20 (estimate; no new simulations).

(1) The 30 structures of Table S21 (../timing/time_per_structure.csv): Spearman correlation between the Widom time to a
    relative error of 10% (widom_s_to_10pct) and log10 K_H.
(2) Screening runs of ../prefilter_gas/recall_target_per_run.csv (target hydrophobic recall 0.90 and 0.95; threshold t
    chosen on the validation set of each run): test MOFs ((group_id, y_true), mean predicted and reference log10 K_H over
    their structures) with a score >= t are discarded. Count share = test_skip_fraction of prefilter_gas (checked).
    Time share = sum over discarded MOFs of w(bin) / sum over all test MOFs of w(bin), w(bin) = median time of the 30
    structures in the bin of the MOF's reference log10 K_H; bins (-inf,-5), [-5,-4), [-4,-3), [-3,inf).
    Seed mean per split, then mean (SD) over the five splits.
Outputs (analysis/screening/prefilter_cost/): spearman_widom_vs_logKH.csv, bin_median_time.csv,
prefilter_time_weighted_per_run.csv, prefilter_time_weighted_summary.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import KH, OUT, RUNS, out_dir  # noqa: E402

O = out_dir('screening/prefilter_cost')
T = pd.read_csv(OUT / 'screening/timing/time_per_structure.csv')
T['log10_KH'] = T.mof_id.map(KH)
assert T.log10_KH.notna().all() and len(T) == 30
r = spearmanr(T.log10_KH, T.widom_s_to_10pct)
pd.DataFrame([dict(set='30 structures', n=len(T), spearman_rho=r.statistic, p=r.pvalue)]).to_csv(
    O / 'spearman_widom_vs_logKH.csv', index=False)
EDGES = [-np.inf, -5, -4, -3, np.inf]
LAB = ['<-5', '-5..-4', '-4..-3', '>=-3']
T['bin'] = pd.cut(T.log10_KH, EDGES, right=False, labels=LAB)
W = T.groupby('bin', observed=False).widom_s_to_10pct.median()
pd.DataFrame(dict(median_time_s=W, n_structures=T.groupby('bin', observed=False).size())).rename_axis('bin').to_csv(
    O / 'bin_median_time.csv')
RT = pd.read_csv(OUT / 'screening/prefilter_gas/recall_target_per_run.csv')
rows = []
for _, r in RT.iterrows():
    d = pd.read_csv(RUNS / f'group/{r.run}/test_predictions.csv')
    m = d.groupby(['group_id', 'y_true'], as_index=False)[['log10_KH_true', 'log10_KH_pred']].mean()
    skip = m.log10_KH_pred.values >= r.t
    assert abs(skip.mean() - r.test_skip_fraction) < 1e-12
    w = pd.cut(m.log10_KH_true, EDGES, right=False, labels=LAB).map(W).astype(float).values
    rows.append(dict(run=r.run, split=r.split, seed=r.seed, target=r.target, n=len(m), skip_count_share=skip.mean(),
                     skip_time_share=w[skip].sum() / w.sum()))
P = pd.DataFrame(rows)
P.to_csv(O / 'prefilter_time_weighted_per_run.csv', index=False)
S = P.groupby(['target', 'split'])[['skip_count_share', 'skip_time_share']].mean().groupby('target').agg(['mean', 'std']).round(4)
S.columns = [f"{a}_{b.replace('std', 'sd')}" for a, b in S.columns]
S.rename_axis('target_hydrophobic_recall').to_csv(O / 'prefilter_time_weighted_summary.csv')
print(S.to_string())
