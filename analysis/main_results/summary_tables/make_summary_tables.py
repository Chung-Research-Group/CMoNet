#!/usr/bin/env python3
"""All metrics of every model per MOF, including the regression metrics, and the tables of the other split settings.

A MOF (evaluation unit) is a (group_id, y_true) pair; its score is the mean predicted log10 K_H of its structures
(hydrophilic when >= -3) and its reference log10 K_H the mean over its structures (MAE, RMSE, R2, Spearman).
Per run metric -> split value = mean over the three seeds -> mean (SD) over the five splits.
Outputs (analysis/main_results/summary_tables/):
  grouped splits: per_run.csv, per_split.csv, summary_numeric.csv, per_split_auc.csv,
                  table1_with_regression_metrics.csv, table2_with_regression_metrics.csv
  ungrouped splits: ungrouped_per_run.csv, ungrouped_split.csv (with the corrected t-test against the grouped splits)
  deposition-year split (Table S22): time_per_run.csv, table_s22_time_split.csv, time_bootstrap_pairs.csv (bootstrap of
                  the difference between two models over the common test MOFs, seed-mean scores, 2,000 draws)
  other charges (Table S17): charge_controls_per_run.csv, table_s17_charge_inputs.csv, charge_controls_nb_tests.csv
  with OMS and without Ln/Y/Sc (Table S23): oms_lnysc_per_run.csv, table_s23_oms_lnysc.csv, lnysc_removed_tests.csv,
                  lnysc_removed_highKH_share.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, matthews_corrcoef, recall_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import (CHARGE_MODELS, DATA, DS, FOLDS, GROUP_MODELS, KH, OMS_MODELS, SEEDS, T1_RF as T1, T2,  # noqa: E402
                    THR, TIME_MODELS, UNG_MODELS, collect, mat_metrics, nb, out_dir)

O = out_dir('main_results/summary_tables')
thr = THR
MET = ['auc', 'acc', 'f1w', 'mcc', 'rec1', 'rec0', 'mae', 'rmse', 'r2', 'spearman', 'pred_hydrophilic_frac']
HEAD = [('auc', 'ROC-AUC'), ('acc', 'Accuracy'), ('f1w', 'F1-score'), ('mcc', 'MCC'), ('rec1', 'Recall (hydrophilic)'),
        ('mae', 'MAE'), ('rmse', 'RMSE'), ('r2', 'R2'), ('spearman', 'Spearman')]


def per_run(spec, check_gid=True, folds=FOLDS):
    """Metrics per MOF of every run of the models in spec."""
    rows, got_all = [], {}
    for lab, (exp, pre) in spec.items():
        got, _ = collect(exp, pre, folds=folds, thr=thr, check_gid=check_gid, label=lab)
        got_all[lab] = got
        for (k, s), d in got.items():
            rows.append(dict(model=lab, fold=k, seed=s, n_structures=len(d), **mat_metrics(d, thr)))
    return pd.DataFrame(rows), got_all


def split_values(R):
    """Seed mean per split (splits with all three seeds)."""
    c = R.groupby(['model', 'fold']).seed.nunique()
    keep = c[c == len(SEEDS)].index
    return R.set_index(['model', 'fold']).loc[lambda x: x.index.isin(keep)].groupby(['model', 'fold'])[['n'] + MET].mean()


def summarise(fm):
    """Mean and SD over the splits."""
    S = fm.groupby('model').agg(['mean', 'std'])
    S.columns = [f'{x}_{y}' for x, y in S.columns]
    S['n_splits'] = fm.groupby('model').size()
    return S


def cell(S, m, c):
    """'mean (SD)' of model m and metric c."""
    return f"{S.loc[m, f'{c}_mean']:.3f} ({S.loc[m, f'{c}_std']:.3f})"


# ---------------- grouped splits
R, GOT = per_run(GROUP_MODELS)
R.to_csv(O / 'per_run.csv', index=False)
fm = split_values(R)
fm.round(6).to_csv(O / 'per_split.csv')
S = summarise(fm)
S.round(6).to_csv(O / 'summary_numeric.csv')
pd.DataFrame([{'Model': m, **{h: cell(S, m, c) for c, h in HEAD}} for m in T1]).to_csv(
    O / 'table1_with_regression_metrics.csv', index=False)
pd.DataFrame([{'Model': m, **dict(zip(['Graph', 'Charge', 'Grid', 'Volume'], f)), **{h: cell(S, m, c) for c, h in HEAD}}
              for m, f in T2]).to_csv(O / 'table2_with_regression_metrics.csv', index=False)
ps = fm.reset_index().pivot(index='model', columns='fold', values='auc')
ps.columns = [f'Split {k + 1}' for k in ps.columns]
ps.reindex([m for m in GROUP_MODELS if m in ps.index]).round(4).to_csv(O / 'per_split_auc.csv')

# ---------------- ungrouped splits (MOF = duplicate group, as for the grouped splits)
RU, _ = per_run(UNG_MODELS, check_gid=False)
RU.to_csv(O / 'ungrouped_per_run.csv', index=False)
fu = split_values(RU)
SU = summarise(fu)
rows = []
for m in UNG_MODELS:
    t = nb(fu.loc[m, 'auc'], fm.loc[m, 'auc'], f'{m} ungrouped', f'{m} group')
    rows.append({'Model': m, 'setting': 'ungrouped', **{h: cell(SU, m, c) for c, h in HEAD},
                 'ROC-AUC ungrouped - group': f"{t['mean_diff']:+.3f} ({t['n_A_better']}, NB p {t['nb_p']:.3f})"})
pd.DataFrame(rows).to_csv(O / 'ungrouped_split.csv', index=False)

# ---------------- deposition-year split: per seed; mean (SD) over seeds; grouped-split reference
rows, TP = [], []
for lab, (exp, pre) in TIME_MODELS.items():
    got, _ = collect(exp, f'{pre}_time', folds=(None,), thr=thr, label=f'time {lab}')
    for (_, s), d in got.items():
        rows.append(dict(model=lab, seed=s, **mat_metrics(d, thr)))
        TP.append(d.assign(model=lab, seed=s))
RT = pd.DataFrame(rows)
RT.to_csv(O / 'time_per_run.csv', index=False)
ST = RT.groupby('model')[['n'] + MET].agg(['mean', 'std'])
ST.columns = [f'{x}_{y}' for x, y in ST.columns]
ST['n_seeds'] = RT.groupby('model').size()
ref = {'CMoNet (GCCA)': 'CMoNet (GCCA)', 'CMoNet (Mean)': 'CMoNet (Mean)', 'Graph only (PACMAN)': 'Graph only',
       'Graph only w/o charge': 'Graph only w/o charge', 'CGCNN': 'CGCNN', 'PMTransformer': 'PMTransformer',
       'Descriptor RF': 'Descriptor RF'}
out = []
for m in ST.index:
    r = {'Model': m, 'seeds': f"{int(ST.loc[m, 'n_seeds'])}/3", 'materials': int(ST.loc[m, 'n_mean'])}
    for c, h in HEAD:
        r[h] = f"{ST.loc[m, f'{c}_mean']:.3f} ({ST.loc[m, f'{c}_std']:.3f})"
    g = ref[m]
    r['group-CV ROC-AUC'] = cell(S, g, 'auc')
    r['time - group CV ROC-AUC'] = f"{ST.loc[m, 'auc_mean'] - S.loc[g, 'auc_mean']:+.3f}"
    out.append(r)
pd.DataFrame(out).to_csv(O / 'table_s22_time_split.csv', index=False)


def m49(y, p):
    """Classification metrics of the bootstrap between two models on the deposition-year split."""
    yh = (p >= thr).astype(int)
    return dict(auc=roc_auc_score(y, p), acc=accuracy_score(y, yh), mcc=matthews_corrcoef(y, yh),
                rec1=recall_score(y, yh), rec0=recall_score(y, yh, pos_label=0))


TPd = pd.concat(TP, ignore_index=True)
M49 = (TPd.groupby(['model', 'seed', 'group_id', 'y_true'], as_index=False).score.mean()
       .groupby(['model', 'group_id', 'y_true'], as_index=False).score.mean())
W49 = M49.pivot_table(index=['group_id', 'y_true'], columns='model', values='score').reset_index()
ORD = [m for m in TIME_MODELS if m in set(M49.model)]
rng = np.random.default_rng(0)
out = []
for i, ma in enumerate(ORD):
    for mb in ORD[i + 1:]:
        w = W49.dropna(subset=[ma, mb])
        yv = w.y_true.values
        pa, pb = w[ma].values, w[mb].values
        obs = {k: m49(yv, pa)[k] - m49(yv, pb)[k] for k in ('auc', 'acc', 'mcc', 'rec1', 'rec0')}
        bs = {k: [] for k in obs}
        for _ in range(2000):
            ix = rng.integers(0, len(yv), len(yv))
            if yv[ix].min() == yv[ix].max():
                continue
            xa, xb = m49(yv[ix], pa[ix]), m49(yv[ix], pb[ix])
            for k in obs:
                bs[k].append(xa[k] - xb[k])
        for k in obs:
            lo, hi = np.percentile(bs[k], [2.5, 97.5])
            out.append(dict(model_a=ma, model_b=mb, metric=k, n_materials=len(yv), diff=obs[k], ci_lo=lo, ci_hi=hi,
                            ci_excludes_0=bool(lo > 0 or hi < 0)))
pd.DataFrame(out).round(4).to_csv(O / 'time_bootstrap_pairs.csv', index=False)

# ---------------- Graph only with other charges: PACMAN against each, each against w/o charge
R4, _ = per_run(CHARGE_MODELS)
R4.to_csv(O / 'charge_controls_per_run.csv', index=False)
f4 = split_values(R4)
S4 = summarise(f4)
pd.DataFrame([{'Model': m, **{h: cell(S4, m, c) for c, h in HEAD}} for m in CHARGE_MODELS]).to_csv(
    O / 'table_s17_charge_inputs.csv', index=False)
base, noq = 'Graph only, PACMAN', 'Graph only w/o charge'
pairs = [(base, m) for m in CHARGE_MODELS if m != base] + [(m, noq) for m in CHARGE_MODELS if m not in (base, noq)]
pd.DataFrame([nb(f4.loc[x, 'auc'], f4.loc[y, 'auc'], x, y) for x, y in pairs]).to_csv(
    O / 'charge_controls_nb_tests.csv', index=False)

# ---------------- with OMS (5,126 structures with K_H): all / non-OMS / OMS test structures; Ln/Y/Sc removed from the
# test sets of the with-OMS runs and of the grouped-split runs
ds = pd.read_csv(DS / 'ASR_data_without_error_unlabeled.csv', usecols=['coreid', 'Has OMS', 'Metal Types']).set_index('coreid')
OMS = set(ds.index[ds['Has OMS'] == 'Yes'])
LN = set('La Ce Pr Nd Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Y Sc'.split())
LNS = set(ds.index[ds['Metal Types'].fillna('').apply(lambda t: any(x.strip() in LN for x in t.split(',')))])
LN_OMS = 'with OMS runs, Ln/Y/Sc removed from test only'
NONOMS = 'non-OMS data only (grouped CV runs, different folds)'
LN_GRP = 'Ln/Y/Sc removed from test only (grouped CV runs)'
rows = []
for lab, pre in OMS_MODELS.items():
    got, _ = collect('withoms', f'{pre}_withoms', thr=thr, check_gid=False, label=f'with OMS {lab}')
    for (k, s), d in got.items():
        assert d.mof_id.isin(ds.index).all()
        o = d.mof_id.isin(OMS)
        for sub, sel in (('all', o | ~o), ('non-OMS', ~o), ('OMS', o)):
            rows.append(dict(model=lab, subset=sub, fold=k, seed=s, **mat_metrics(d[sel], thr)))
        rows.append(dict(model=lab, subset=LN_OMS, fold=k, seed=s, **mat_metrics(d[~d.mof_id.isin(LNS)], thr)))
    for (k, s), d in GOT[lab].items():
        rows.append(dict(model=lab, subset=NONOMS, fold=k, seed=s, **mat_metrics(d, thr)))
        rows.append(dict(model=lab, subset=LN_GRP, fold=k, seed=s, **mat_metrics(d[~d.mof_id.isin(LNS)], thr)))
R_sub = pd.DataFrame(rows)
R_sub['model_subset'] = R_sub.model + ' | ' + R_sub.subset
R_sub.to_csv(O / 'oms_lnysc_per_run.csv', index=False)
f3 = split_values(R_sub.drop(columns=['model']).rename(columns={'model_subset': 'model'}))
S3 = summarise(f3)
pd.DataFrame([{'Model | test subset': m, **{h: cell(S3, m, c) for c, h in HEAD}} for m in S3.index]).to_csv(
    O / 'table_s23_oms_lnysc.csv', index=False)
t33 = []
for lab in OMS_MODELS:
    for refs, sub in (('all', LN_OMS), (NONOMS, LN_GRP)):
        t33.append(nb(f3.loc[f'{lab} | {sub}', 'auc'], f3.loc[f'{lab} | {refs}', 'auc'], f'{lab} | {sub}', f'{lab} | {refs}'))
pd.DataFrame(t33).to_csv(O / 'lnysc_removed_tests.csv', index=False)
hk = []     # share of Ln/Y/Sc structures among the structures with a high K_H (from the metal types of the table)
tw = pd.read_csv(DATA / 'inputs/withOMS/target_withOMS.csv')
tw['lg'] = np.log10(tw['K_H(mmol/g) Pa)'].astype(float))
for setname, ser in (('without OMS, 2,674 (target.csv)', pd.Series(KH)), ('with OMS 5,126 (target_withOMS)', tw.set_index('coreid').lg)):
    for th in (0, 2):
        sel = ser[ser > th].index
        hk.append(dict(set=setname, threshold=f'log10 K_H > {th}', n=len(sel), n_lnysc=int(sel.isin(LNS).sum()),
                       share=float(sel.isin(LNS).mean())))
pd.DataFrame(hk).round(4).to_csv(O / 'lnysc_removed_highKH_share.csv', index=False)
print('summary tables ->', O)
