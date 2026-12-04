#!/usr/bin/env python3
"""Instruction 36 R76: water-harvesting pre-filter = the R50 recall-target method (stageB/analysis_gcca/prefilter_gas/
r50_analyze_B.py, gas-separation direction: keep hydrophobic, t from val) with the direction reversed.
Material = (group_id, y_true), mean predicted log10 K_H over its structures (score). Per run (split x seed):
  val hydrophilic material scores pv1 sorted from the top; m = ceil(r * n1); t = midpoint between the m-th and (m+1)-th
  highest (the mirror of R50: the largest t with share(pv1 > t) >= r); test materials with score > t are kept (sent on),
  the others are discarded. Test = the stored test_predictions.csv of the run (as R50 and all tables).
  (1) kept hydrophilic share on test, (2) discarded share of all test materials; targets r = 0.95, 0.90.
Aggregation: seed mean per split, mean (SD) over 5 splits. CMoNet (GCCA) - benchmark discarded share: mean difference,
splits where CMoNet is higher, NB corrected p (common_B.nb), fold-cluster bootstrap 95% CI (splits resampled, then the
materials present in both models inside each drawn split, same draw for both models and all seeds; thresholds fixed from
val; 2,000 draws, rng 0).
Check (not the main result): t chosen on the TEST hydrophilic materials of the run itself (same rule) -> discarded share.
Val predictions: CMoNet (GCCA) stageB/analysis_gcca/prefilter_gas/val_predictions (R50), CGCNN / PMTransformer
r76/val_predictions (re-predicted from stored weights, no training). MOFormer and Descriptor RF: no stored weights -> not run."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import re, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(legacy('revision/stageB/analysis_gcca')))
import common_B as C
O = legacy('revision/stageB_final_gcca/instr36'); V = O / 'r76/val_predictions'; SB = legacy('revision/stageB')
R50V = SB / 'analysis_gcca/prefilter_gas/val_predictions'
GRP = pd.read_csv(legacy('revision/stageB_input/grouping_cn/groups_2676/split_assignment_new.csv'))
GID = dict(zip(GRP.coreid, GRP.group_id)); LAB = dict(pd.read_csv(SB / 'data/labels_v3.csv').values)
MODELS = {'CMoNet (GCCA)': ('group', 'best_gcca', R50V, '{run}_val.csv'), 'PMTransformer': ('pmt', 'pmt', V, '{run}_val_raw.csv'),
          'CGCNN': ('cgcnn', 'cgcnn', V, '{run}_val.csv')}
NOT_RUN = {'MOFormer': 'no stored weights (stageB/runs/moformer has results.json, history.json, test_predictions.csv only)',
           'Descriptor RF': 'no stored model (stageB/runs/rf has results.json, test_predictions.csv only); refitting = training'}
TARGETS = (0.95, 0.90)


def mat(f):
    d = pd.read_csv(f)
    if 'group_id' not in d:
        d['group_id'] = d.mof_id.map(GID); d['y_true'] = d.mof_id.map(LAB)
    assert d.group_id.notna().all() and d.y_true.notna().all(), f
    return d.groupby(['group_id', 'y_true'], as_index=False).log10_KH_pred.mean().rename(columns={'log10_KH_pred': 's'})


def thr(p1, r):
    p = np.sort(np.asarray(p1))[::-1]; n = len(p); m = int(np.ceil(r * n - 1e-9))
    return -np.inf if m >= n else (p[m - 1] + p[m]) / 2 if m > 0 else p[0] + 1.0


rows, keep = [], {}
for name, (e, pre, vd, pat) in MODELS.items():
    for k in C.FOLDS:
        for s in C.SEEDS:
            run = f'{pre}_f{k}_s{s}'; vf = vd / pat.format(run=run); tf = SB / 'runs' / e / run / 'test_predictions.csv'
            if not vf.exists():
                rows.append(dict(model=name, run=run, split=k, seed=s, missing='no val predictions')); continue
            Vm, Tm = mat(vf), mat(tf)
            for r in TARGETS:
                t = thr(Vm.s[Vm.y_true == 1], r); kp = Tm.s.values > t; y = Tm.y_true.values
                tt = thr(Tm.s[Tm.y_true == 1], r); kt = Tm.s.values > tt
                rows.append(dict(model=name, run=run, split=k, seed=s, target=r, t_val=t, val_n_hydrophilic=int((Vm.y_true == 1).sum()),
                                 test_kept_hydrophilic=kp[y == 1].mean(), test_discarded=(~kp).mean(),
                                 test_hydrophobic_in_discarded=(y[~kp] == 0).mean() if (~kp).any() else np.nan, test_n=len(y),
                                 t_test_check=tt, test_discarded_if_t_from_test=(~kt).mean(), test_kept_hydrophilic_if_t_from_test=kt[y == 1].mean()))
                keep[(name, r, k, s)] = Tm.assign(kept=kp)[['group_id', 'y_true', 'kept']]
P = pd.DataFrame(rows); P.to_csv(O / 'r76_per_run.csv', index=False)
miss = P[P.get('missing').notna()] if 'missing' in P else P.iloc[:0]
P = P[P.target.notna()] if 'target' in P else P
cols = ['t_val', 'test_kept_hydrophilic', 'test_discarded', 'test_hydrophobic_in_discarded', 'test_discarded_if_t_from_test', 'test_kept_hydrophilic_if_t_from_test']
SP = P.groupby(['model', 'target', 'split'])[cols].mean()
S = SP.groupby(['model', 'target']).agg(['mean', 'std'])


def boot(a, b, r, B=2000, seed=0):
    rng = np.random.default_rng(seed); folds = sorted(C.FOLDS); kd = {}
    for k in folds:
        A = pd.concat([keep[(a, r, k, s)].assign(seed=s) for s in C.SEEDS]).pivot_table(index=['group_id', 'y_true'], columns='seed', values='kept')
        Bm = pd.concat([keep[(b, r, k, s)].assign(seed=s) for s in C.SEEDS]).pivot_table(index=['group_id', 'y_true'], columns='seed', values='kept')
        ix = A.index.intersection(Bm.index); kd[k] = (1 - A.loc[ix].values.astype(float), 1 - Bm.loc[ix].values.astype(float))
    res = np.empty(B)
    for i in range(B):
        ds = []
        for k in rng.choice(folds, size=len(folds), replace=True):
            da, db = kd[k]; j = rng.integers(0, len(da), len(da)); ds.append(da[j].mean() - db[j].mean())
        res[i] = np.mean(ds)
    return float(np.percentile(res, 2.5)), float(np.percentile(res, 97.5))


T = []
for r in TARGETS:
    for b in [m for m in MODELS if m != 'CMoNet (GCCA)']:
        fa = SP.loc[('CMoNet (GCCA)', r)].test_discarded; fb = SP.loc[(b, r)].test_discarded; t = C.nb(fa, fb, 'CMoNet (GCCA)', b)
        lo, hi = boot('CMoNet (GCCA)', b, r)
        T.append(dict(target_hydrophilic_kept=r, comparison=f'CMoNet (GCCA) - {b}', cmonet_discarded=fa.mean(), benchmark_discarded=fb.mean(),
                      diff=t['mean_diff'], splits_cmonet_higher=t['n_A_better'], nb_p=t['nb_p'], boot_ci95_lo=lo, boot_ci95_hi=hi))
TT = pd.DataFrame(T)
tab = []
for (m, r), x in S.iterrows():
    tab.append(dict(model=m, target_hydrophilic_kept=r, threshold_from='val', kept_hydrophilic=f"{x[('test_kept_hydrophilic', 'mean')]:.3f} ({x[('test_kept_hydrophilic', 'std')]:.3f})",
                    discarded=f"{x[('test_discarded', 'mean')]:.3f} ({x[('test_discarded', 'std')]:.3f})",
                    hydrophobic_share_of_discarded=f"{x[('test_hydrophobic_in_discarded', 'mean')]:.3f}",
                    check_discarded_if_t_from_test=f"{x[('test_discarded_if_t_from_test', 'mean')]:.3f} ({x[('test_discarded_if_t_from_test', 'std')]:.3f})",
                    check_kept_hydrophilic_if_t_from_test=f"{x[('test_kept_hydrophilic_if_t_from_test', 'mean')]:.3f}"))
for m, why in NOT_RUN.items():
    tab.append(dict(model=m, threshold_from='not computed', kept_hydrophilic=why))
pd.DataFrame(tab).to_csv(O / 'r76_table.csv', index=False); TT.to_csv(O / 'r76_comparisons.csv', index=False)
S.round(4).to_csv(O / 'r76_summary_numeric.csv')
# check of the manuscript numbers (CMoNet 48 %, PMTransformer 39 %, p = 0.004 at 90 % hydrophilic kept) with t from test
chk = []
for r in TARGETS:
    a = SP.loc[('CMoNet (GCCA)', r)].test_discarded_if_t_from_test; b = SP.loc[('PMTransformer', r)].test_discarded_if_t_from_test
    t = C.nb(a, b); chk.append(dict(target=r, threshold_from='test (check)', cmonet=a.mean(), pmt=b.mean(), diff=t['mean_diff'], nb_p=t['nb_p']))
pd.DataFrame(chk).to_csv(O / 'r76_check_t_from_test.csv', index=False)
pd.set_option('display.width', 250)
print(pd.DataFrame(tab).to_string(index=False)); print(TT.round(4).to_string(index=False)); print(pd.DataFrame(chk).round(4).to_string(index=False))
print('missing val predictions:', len(miss))
