#!/usr/bin/env python3
"""Instruction 27 (no training; existing stage B final runs only): main-model selection numbers.
 * val ROC-AUC per run = best epoch of history.json val_auc_material (the epoch whose best.pt was kept; material =
   (group_id, label), score = predicted log10 K_H; same criterion as checkpoint selection and as tuning).
 * test ROC-AUC per run = common_B.mat_metrics on test_predictions.csv (as R60 / main tables).
 * tuning best val AUC per split = params_final2/<study>.json best_val_auc (reference column).
 * GCCA - Mean (test) and GCCA - w/o grid (test, reference, no verdict): common_B.nb + cluster_boot as R60.
Writes per_run.csv, per_split.csv, summary.csv, ranks.csv, tests.csv, report.md into this folder. Reads only."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import json, sys
from pathlib import Path
sys.path.insert(0, str(legacy('revision/stageB/analysis_gcca')))
from common_B import B, RUNS, FOLDS, SEEDS, collect, mat_metrics, mat_scores, nb, cluster_boot   # noqa: E402
import pandas as pd   # noqa: E402

from common_B import out_dir
O = out_dir('pooling_selection')
M = {'CMoNet (Mean)': ('best_none', 'tuneB_T1_none'), 'Gate': ('best_gate', 'tuneB_T3_gate'),
     'GCCA': ('best_gcca', 'tuneB_T2_gcca'), 'w/o grid': ('abl_nogrid', 'tuneB_T4_nogrid')}
rows, got = [], {}
for lab, (pre, st) in M.items():
    g, miss = collect('group', pre, label=lab); assert not miss, (lab, miss); got[lab] = g
    for (k, s), d in g.items():
        rd = RUNS / 'group' / f'{pre}_f{k}_s{s}'
        v = json.loads((rd / 'history.json').read_text())['val_auc_material']; be = max(range(len(v)), key=v.__getitem__)
        rj = json.loads((rd / 'results.json').read_text())
        t = mat_metrics(d)['auc']; assert abs(t - rj['auc_material']) < 1e-5, (rd, t, rj['auc_material'])
        rows.append(dict(model=lab, split=k + 1, seed=s, val_auc=v[be], best_epoch=be + 1, n_epochs=len(v), test_auc=t,
                         tune_val_auc=json.loads((B / 'params_final2' / f'{st}_f{k}.json').read_text())['best_val_auc']))
R = pd.DataFrame(rows).sort_values(['model', 'split', 'seed']); R.to_csv(O / 'per_run.csv', index=False)
main = ['CMoNet (Mean)', 'Gate', 'GCCA']; R3 = R[R.model.isin(main)].copy()
# ranks among the 3 models (1 = highest), per (split, seed) and per split (seed means)
for c in ('val_auc', 'test_auc'):
    R3[f'rank_{c}'] = R3.groupby(['split', 'seed'])[c].rank(ascending=False, method='min').astype(int)
P = R3.groupby(['model', 'split'])[['val_auc', 'test_auc', 'tune_val_auc']].mean().reset_index()
for c in ('val_auc', 'test_auc', 'tune_val_auc'):
    P[f'rank_{c}'] = P.groupby('split')[c].rank(ascending=False, method='min').astype(int)
P.to_csv(O / 'per_split.csv', index=False); R3.to_csv(O / 'per_run_ranked.csv', index=False)
S = []
for m in main:
    r, p = R3[R3.model == m], P[P.model == m]
    S.append(dict(model=m, val_mean_splits=p.val_auc.mean(), val_sd_splits=p.val_auc.std(ddof=1), val_sd_runs=r.val_auc.std(ddof=1),
                  test_mean_splits=p.test_auc.mean(), test_sd_splits=p.test_auc.std(ddof=1), test_sd_runs=r.test_auc.std(ddof=1),
                  tune_val_mean=p.tune_val_auc.mean(), tune_val_sd=p.tune_val_auc.std(ddof=1),
                  mean_rank_val_run=r.rank_val_auc.mean(), mean_rank_test_run=r.rank_test_auc.mean(),
                  n_first_val_run=int((r.rank_val_auc == 1).sum()), n_first_test_run=int((r.rank_test_auc == 1).sum()),
                  n_first_val_split=int((p.rank_val_auc == 1).sum()), n_first_test_split=int((p.rank_test_auc == 1).sum()),
                  n_first_tune_split=int((p.rank_tune_val_auc == 1).sum())))
S = pd.DataFrame(S)
for c in ('val_mean_splits', 'test_mean_splits', 'tune_val_mean'):
    S[f'rank_{c}'] = S[c].rank(ascending=False, method='min').astype(int)
S.to_csv(O / 'summary.csv', index=False)


def effect(a, b):
    fa = pd.Series({k: mat_metrics(d)['auc'] for (k, s), d in got[a].items() for _ in [0]}).groupby(level=0).mean() if False else \
        pd.DataFrame([dict(fold=k, auc=mat_metrics(d)['auc']) for (k, s), d in got[a].items()]).groupby('fold').auc.mean()
    fb = pd.DataFrame([dict(fold=k, auc=mat_metrics(d)['auc']) for (k, s), d in got[b].items()]).groupby('fold').auc.mean()
    t = nb(fa, fb, a, b); lo, hi = cluster_boot(mat_scores(got[a]), mat_scores(got[b])); t.update(boot_ci95_lo=lo, boot_ci95_hi=hi)
    return t


def effect_val(a, b):   # same NB statistic on the val AUC split means (no bootstrap: val predictions not stored)
    fa = R[R.model == a].groupby('split').val_auc.mean(); fb = R[R.model == b].groupby('split').val_auc.mean()
    fa.index = fa.index - 1; fb.index = fb.index - 1; t = nb(fa, fb, a, b); t.update(boot_ci95_lo=None, boot_ci95_hi=None); return t


T = [dict(metric='test', note='', **effect('GCCA', 'CMoNet (Mean)')),
     dict(metric='test', note='reference only, no verdict', **effect('GCCA', 'w/o grid')),
     dict(metric='test', note='R60 (already applied; repeated for comparison)', **effect('CMoNet (Mean)', 'w/o grid')),
     dict(metric='test', note='', **effect('Gate', 'CMoNet (Mean)')),
     dict(metric='test', note='', **effect('GCCA', 'Gate')),
     dict(metric='val (run best epoch)', note='NB only', **effect_val('GCCA', 'CMoNet (Mean)')),
     dict(metric='val (run best epoch)', note='NB only', **effect_val('Gate', 'CMoNet (Mean)')),
     dict(metric='val (run best epoch)', note='NB only', **effect_val('GCCA', 'Gate'))]
T = pd.DataFrame(T); T.to_csv(O / 'tests.csv', index=False)
pd.set_option('display.width', 250)
print(S.round(4).to_string()); print(P.round(4).to_string())
print(T[['metric', 'A', 'B', 'mean_A', 'mean_B', 'mean_diff', 'n_A_better', 'nb_p', 'ci95_lo', 'ci95_hi', 'boot_ci95_lo', 'boot_ci95_hi', 'note']].round(4).to_string())
