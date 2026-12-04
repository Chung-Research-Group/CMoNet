#!/usr/bin/env python3
"""Stage B item 1 (R59-2): main tables of the log10 K_H regression runs, material level.
Adaptation of results_revision_v3/main_comparison/make_tables.py (Tables 1, 2) and of stageA_regression/code/analyze_A.py
(metric set and per-run evaluation), with stage B data / splits / groups / runs (common_B.py).
Unit: material = (group_id of groups_2676, y_true). Score = predicted log10 K_H averaged over the material's structures;
hydrophilic if score >= thr (default -3); true log10 K_H of a material = mean over its structures (MAE, RMSE, R2, Spearman).
Per run metric -> split value = mean over the 3 seeds (v3 / stage A convention) -> mean (SD, ddof 1) over the 5 splits.
Metrics: ROC-AUC, accuracy, F1 (weighted), MCC, recall (hydrophilic), recall (hydrophobic), MAE, RMSE, R2, Spearman,
predicted hydrophilic fraction.
Not reproduced from make_tables.py: the Descriptor RF rows (no stage B regression RF exists).
Extra tables (thr = -3 only): ungrouped (CMoNet (Mean) + instruction 25 benchmarks), time split (R49: CMoNet, Graph only,
Graph only w/o charge + instruction 25 CGCNN / PMTransformer / Descriptor RF; per seed, mean (SD) over 3 seeds, group-CV
reference, and the v3 between-model bootstrap), R48 charge controls (r48_analyze.py tests), R33 with OMS (r33_analyze.py 2-1
subsets) and the Ln/Y/Sc evaluation-only exclusion 2-2a on the with-OMS runs and on the group runs (+ NB test and the Ln/Y/Sc
share among high-K_H structures; 2-2b needs Ln/Y/Sc-free training runs that stage B does not have).
Table 1 includes the stage B Descriptor RF regression row (runs/rf, instruction 25).
Usage: main_tables_B.py [--thr X] [--out SUBDIR] [--groups_only]
  (R59-4 calls it with --thr -5.3 / -4 / -2 / -3 --out R59_4_thresholds/thr_<x> --groups_only)"""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(legacy('revision/stageB/analysis_gcca')))
from common_B import (GROUP_MODELS, T1_RF as T1, T2, UNG_MODELS, R48_MODELS, TIME_MODELS, OMS_MODELS, THR, FOLDS, SEEDS, GID, DS_V3,  # noqa: E402
                      collect, complete_folds, mat_metrics, nb, out_dir, I)

ap = argparse.ArgumentParser(); ap.add_argument('--thr', type=float, default=THR); ap.add_argument('--out', default='summary_tables')
ap.add_argument('--groups_only', action='store_true'); a = ap.parse_args()
O = out_dir(a.out); thr = a.thr
MET = ['auc', 'acc', 'f1w', 'mcc', 'rec1', 'rec0', 'mae', 'rmse', 'r2', 'spearman', 'pred_hydrophilic_frac']
HEAD = [('auc', 'ROC-AUC'), ('acc', 'Accuracy'), ('f1w', 'F1-score'), ('mcc', 'MCC'), ('rec1', 'Recall (hydrophilic)'),
        ('mae', 'MAE'), ('rmse', 'RMSE'), ('r2', 'R2'), ('spearman', 'Spearman')]


def per_run(spec, thr, check_gid=True, folds=FOLDS):
    rows, got_all = [], {}
    for lab, (exp, pre) in spec.items():
        got, _ = collect(exp, pre, folds=folds, thr=thr, check_gid=check_gid, label=lab)
        got_all[lab] = got
        for (k, s), d in got.items():
            rows.append(dict(model=lab, fold=k, seed=s, n_structures=len(d), **mat_metrics(d, thr)))
    return pd.DataFrame(rows), got_all


def split_values(R):
    """seed mean per split; only splits with all 3 seeds."""
    c = R.groupby(['model', 'fold']).seed.nunique()
    keep = c[c == len(SEEDS)].index
    fm = R.set_index(['model', 'fold']).loc[lambda x: x.index.isin(keep)].groupby(['model', 'fold'])[['n'] + MET].mean()
    return fm


def summarise(fm):
    S = fm.groupby('model').agg(['mean', 'std']); S.columns = [f'{x}_{y}' for x, y in S.columns]
    S['n_splits'] = fm.groupby('model').size(); return S


def cell(S, m, c):
    if m not in S.index:
        return 'not run yet'
    sd = S.loc[m, f'{c}_std']
    return f"{S.loc[m, f'{c}_mean']:.3f} ({sd:.3f})" + ('' if S.loc[m, 'n_splits'] == 5 else f" [{int(S.loc[m, 'n_splits'])}/5 splits]")


def md(df):
    return df.to_markdown(index=False)


R, GOT = per_run(GROUP_MODELS, thr)
R.to_csv(O / 'per_run.csv', index=False)
fm = split_values(R); fm.round(6).to_csv(O / 'per_split.csv')
S = summarise(fm); S.round(6).to_csv(O / 'summary_numeric.csv')
t1 = pd.DataFrame([{'Model': m, **{h: cell(S, m, c) for c, h in HEAD}} for m in T1])
t2 = pd.DataFrame([{'Model': m, **dict(zip(['Graph', 'Charge', 'Grid', 'Volume'], f)), **{h: cell(S, m, c) for c, h in HEAD}} for m, f in T2])
t1.to_csv(O / 'Table1.csv', index=False); t2.to_csv(O / 'Table2.csv', index=False)
ps = fm.reset_index().pivot(index='model', columns='fold', values='auc')
ps.columns = [f'Split {k + 1}' for k in ps.columns]
ps = ps.reindex([m for m in GROUP_MODELS if m in ps.index]).round(4)
ps.to_csv(O / 'per_split_auc.csv')
txt = [f'# Stage B main tables (log10 K_H regression, threshold {thr:g})', '',
       f'Material level (group, label at log10 K_H > {thr:g}); score = predicted log10 K_H, hydrophilic if >= {thr:g}. '
       'Mean (SD) over the 5 group splits of the seed means (3 seeds); "[j/5 splits]" = incomplete (only splits with all 3 seeds).', '',
       '## Table 1', '', md(t1), '', '## Table 2 (ablations)', '', md(t2), '', '## ROC-AUC per split (seed mean)', '',
       ps.reset_index().to_markdown(index=False), '', 'All metrics per split: per_split.csv; per run: per_run.csv.']
if a.groups_only:
    (O / 'tables.md').write_text('\n'.join(txt) + '\n'); print('\n'.join(txt)); sys.exit(0)

# ---------------- ungrouped (CMoNet (Mean)); material = groups_2676 group (as aggregate_ungrouped.py --group_file)
RU, _ = per_run(UNG_MODELS, thr, check_gid=False)
if len(RU):
    RU.to_csv(O / 'ungrouped_per_run.csv', index=False)
    fu = split_values(RU); SU = summarise(fu)
    rows = []
    for m in UNG_MODELS:
        if m in SU.index:
            t = nb(fu.loc[m, 'auc'], fm.loc[m, 'auc'], f'{m} ungrouped', f'{m} group') if m in fm.index.get_level_values(0) else {}
            rows.append({'Model': m, 'setting': 'ungrouped', **{h: cell(SU, m, c) for c, h in HEAD},
                         'ROC-AUC ungrouped - group': f"{t.get('mean_diff', np.nan):+.3f} ({t.get('n_A_better', '')}, NB p {t.get('nb_p', np.nan):.3f})"})
    TU = pd.DataFrame(rows); TU.to_csv(O / 'Table_ungrouped.csv', index=False)
    txt += ['', '## Ungrouped split (CMoNet (GCCA), benchmarks, CMoNet (Mean) reference)', '', md(TU) if len(TU) else 'no complete split yet']
else:
    txt += ['', '## Ungrouped split', '', 'no finished run yet']

# ---------------- time split (R49): per seed; mean (SD) over seeds; group-CV reference
rows, TP = [], []
for lab, (exp, pre) in TIME_MODELS.items():
    got, _ = collect(exp, f'{pre}_time', folds=(None,), thr=thr, label=f'time {lab}')
    for (_, s), d in got.items():
        rows.append(dict(model=lab, seed=s, **mat_metrics(d, thr))); TP.append(d.assign(model=lab, seed=s))
if rows:
    RT = pd.DataFrame(rows); RT.to_csv(O / 'time_per_run.csv', index=False)
    ST = RT.groupby('model')[['n'] + MET].agg(['mean', 'std']); ST.columns = [f'{x}_{y}' for x, y in ST.columns]
    ST['n_seeds'] = RT.groupby('model').size()
    ref = {'CMoNet (GCCA)': 'CMoNet (GCCA)', 'CMoNet (Mean)': 'CMoNet (Mean)', 'Graph only (PACMAN)': 'Graph only', 'Graph only w/o charge': 'Graph only w/o charge',
           'CGCNN': 'CGCNN', 'PMTransformer': 'PMTransformer', 'Descriptor RF': 'Descriptor RF'}
    out = []
    for m in ST.index:
        r = {'Model': m, 'seeds': f"{int(ST.loc[m, 'n_seeds'])}/3", 'materials': int(ST.loc[m, 'n_mean'])}
        for c, h in HEAD:
            r[h] = f"{ST.loc[m, f'{c}_mean']:.3f} ({ST.loc[m, f'{c}_std']:.3f})"
        g = ref[m]
        r['group-CV ROC-AUC'] = cell(S, g, 'auc')
        r['time - group CV ROC-AUC'] = (f"{ST.loc[m, 'auc_mean'] - S.loc[g, 'auc_mean']:+.3f}" if g in S.index else 'n/a')
        out.append(r)
    TT = pd.DataFrame(out); TT.to_csv(O / 'Table_time.csv', index=False)
    txt += ['', '## Time split (R49; group year < 2019 train/val, >= 2019 test); mean (SD) over seeds', '', md(TT)]
    # R49 between-model bootstrap (v3 r49_analyze.py, unchanged except score / -3): seed-mean score per material, materials
    # common to both models resampled with replacement, 2,000 draws, rng 0, percentile 95% CI of row - column model
    from sklearn.metrics import accuracy_score, matthews_corrcoef, recall_score, roc_auc_score
    def m49(y, p):
        yh = (p >= thr).astype(int)
        return dict(auc=roc_auc_score(y, p), acc=accuracy_score(y, yh), mcc=matthews_corrcoef(y, yh),
                    rec1=recall_score(y, yh), rec0=recall_score(y, yh, pos_label=0))
    TPd = pd.concat(TP, ignore_index=True)
    M49 = TPd.groupby(['model', 'seed', 'group_id', 'y_true'], as_index=False).score.mean().groupby(['model', 'group_id', 'y_true'], as_index=False).score.mean()
    W49 = M49.pivot_table(index=['group_id', 'y_true'], columns='model', values='score').reset_index()
    ORD = [m for m in TIME_MODELS if m in set(M49.model)]; rng = np.random.default_rng(0); out = []
    for i, ma in enumerate(ORD):
        for mb in ORD[i + 1:]:
            w = W49.dropna(subset=[ma, mb]); yv = w.y_true.values; pa, pb = w[ma].values, w[mb].values
            obs = {k: m49(yv, pa)[k] - m49(yv, pb)[k] for k in ('auc', 'acc', 'mcc', 'rec1', 'rec0')}; bs = {k: [] for k in obs}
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
    BT = pd.DataFrame(out); BT.round(4).to_csv(O / 'time_bootstrap_pairs.csv', index=False)
    if len(BT):
        txt += ['', 'Between-model bootstrap (ROC-AUC; seed-mean material scores, 2,000 draws; time_bootstrap_pairs.csv has all metrics):', '',
                md(BT[BT.metric == 'auc'].round(4))]
else:
    txt += ['', '## Time split', '', 'no finished run yet']

# ---------------- R48 charge controls (tests as r48_analyze.py: PACMAN vs each variant, variants vs w/o charge)
R4, _ = per_run(R48_MODELS, thr)
if len(R4):
    R4.to_csv(O / 'R48_per_run.csv', index=False)
    f4 = split_values(R4); S4 = summarise(f4)
    T4 = pd.DataFrame([{'Model': m, **{h: cell(S4, m, c) for c, h in HEAD}} for m in R48_MODELS])
    T4.to_csv(O / 'Table_R48.csv', index=False)
    have = [m for m in R48_MODELS if m in S4.index]; base, noq = 'Graph only, PACMAN', 'Graph only w/o charge'
    pairs = [(base, m) for m in have if m != base and base in have] + [(m, noq) for m in have if m not in (base, noq) and noq in have]
    NB = pd.DataFrame([nb(f4.loc[x, 'auc'], f4.loc[y, 'auc'], x, y) for x, y in pairs])
    NB.to_csv(O / 'R48_nb_tests.csv', index=False)
    txt += ['', '## R48 charge controls (Graph only, T4 params of the split)', '', md(T4)]
    if len(NB):
        txt += ['', md(NB[['A', 'B', 'mean_diff', 'n_A_better', 'nb_p', 'ci95_lo', 'ci95_hi']].round(4))]

# ---------------- R33 with OMS (5,126 with K_H): all / non-OMS / OMS test structures; reference = noOMS group runs
ds = pd.read_csv(DS_V3 / 'ASR_data_without_error_unlabeled.csv', usecols=['coreid', 'Has OMS', 'Metal Types']).set_index('coreid')
OMS = set(ds.index[ds['Has OMS'] == 'Yes'])
LN = set('La Ce Pr Nd Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Y Sc'.split())
LNS = set(ds.index[ds['Metal Types'].fillna('').apply(lambda t: any(x.strip() in LN for x in t.split(',')))])
rows = []
for lab, pre in OMS_MODELS.items():
    got, _ = collect('R33_withoms', f'{pre}_withoms', thr=thr, check_gid=False, label=f'R33 withOMS {lab}')
    for (k, s), d in got.items():
        assert d.mof_id.isin(ds.index).all()
        o = d.mof_id.isin(OMS)
        for sub, sel in (('all', o | ~o), ('non-OMS', ~o), ('OMS', o)):
            rows.append(dict(model=lab, subset=sub, fold=k, seed=s, **mat_metrics(d[sel], thr)))
        rows.append(dict(model=lab, subset='with OMS runs, (2-2a) Ln/Y/Sc removed from test only', fold=k, seed=s,
                         **mat_metrics(d[~d.mof_id.isin(LNS)], thr)))
    for (k, s), d in GOT.get(lab, {}).items():
        rows.append(dict(model=lab, subset='non-OMS data only (stage B group runs, different folds)', fold=k, seed=s, **mat_metrics(d, thr)))
        rows.append(dict(model=lab, subset='(2-2a) Ln/Y/Sc removed from test only (stage B group runs)', fold=k, seed=s,
                         **mat_metrics(d[~d.mof_id.isin(LNS)], thr)))
if rows:
    R3 = pd.DataFrame(rows); R3['model_subset'] = R3.model + ' | ' + R3.subset
    R3.to_csv(O / 'R33_per_run.csv', index=False)
    f3 = split_values(R3.drop(columns=['model']).rename(columns={'model_subset': 'model'})); S3 = summarise(f3)
    T3 = pd.DataFrame([{'Model | test subset': m, **{h: cell(S3, m, c) for c, h in HEAD}} for m in S3.index])
    T3.to_csv(O / 'Table_R33.csv', index=False)
    # 2-2a NB test (as r33_analyze.py tests, here Ln/Y/Sc removed - all test, on the same runs)
    t33 = []
    for lab in OMS_MODELS:
        for ref, sub in (('all', 'with OMS runs, (2-2a) Ln/Y/Sc removed from test only'),
                         ('non-OMS data only (stage B group runs, different folds)', '(2-2a) Ln/Y/Sc removed from test only (stage B group runs)')):
            x, y_ = f'{lab} | {sub}', f'{lab} | {ref}'
            if x in f3.index.get_level_values(0) and y_ in f3.index.get_level_values(0):
                t33.append(nb(f3.loc[x, 'auc'], f3.loc[y_, 'auc'], x, y_))
    pd.DataFrame(t33).to_csv(O / 'R33_lnysc_tests.csv', index=False)
    hk = []     # share of Ln/Y/Sc among high-K_H structures (v3 r33_analyze.py; Metal Types only, no CIF cross-check)
    tw = pd.read_csv(I / 'features_withOMS_add/target_withOMS.csv'); tw['lg'] = np.log10(tw['K_H(mmol/g) Pa)'].astype(float))
    from common_B import KH
    for setname, ser in (('noOMS v3 2,674 (target_v3)', pd.Series(KH)), ('with OMS 5,126 (target_withOMS)', tw.set_index('coreid').lg)):
        for th in (0, 2):
            sel = ser[ser > th].index
            hk.append(dict(set=setname, threshold=f'log10 K_H > {th}', n=len(sel), n_lnysc=int(sel.isin(LNS).sum()), share=float(sel.isin(LNS).mean())))
    HK = pd.DataFrame(hk); HK.round(4).to_csv(O / 'R33_lnysc_highKH_share.csv', index=False)
    txt += ['', '## R33 with OMS (2-1) and Ln/Y/Sc evaluation-only exclusion (2-2a)', '',
            '2-2b (Ln/Y/Sc removed from training) has no stage B runs and is not computed.', '', md(T3)]
    if t33:
        txt += ['', 'Ln/Y/Sc removed minus full test, same runs (ROC-AUC):', '', md(pd.DataFrame(t33)[['A', 'B', 'mean_diff', 'n_A_better', 'nb_p']].round(4))]
    txt += ['', 'Ln/Y/Sc share among high-K_H structures (Metal Types):', '', md(HK.round(4))]
(O / 'tables.md').write_text('\n'.join(txt) + '\n')
print('\n'.join(txt))
