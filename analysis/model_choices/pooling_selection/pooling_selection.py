#!/usr/bin/env python3
"""Table S3: choice of the pooling strategy (Mean, Gate, GCCA) from validation and test ROC-AUC of the final runs.

  val ROC-AUC per run   = best epoch of history.json val_auc_material (the epoch whose weights were kept; per MOF)
  test ROC-AUC per run  = per MOF on test_predictions.csv
  tuning val ROC-AUC    = best_val_auc of the tuning study of the split (configs/regression/params_tuned/)
Ranks among the three pooling strategies per run and per split; corrected t-tests and the bootstrap over splits and
MOFs (common.cluster_boot) for the differences; 'w/o grid' as reference.
Outputs (analysis/model_choices/pooling_selection/): per_run.csv, per_split.csv, per_run_ranked.csv, summary.csv, tests.csv
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import ROOT, RUNS, collect, mat_metrics, mat_scores, nb, cluster_boot, out_dir   # noqa: E402
import pandas as pd   # noqa: E402

O = out_dir('model_choices/pooling_selection')
M = {'CMoNet (Mean)': ('best_none', 'tune_T1_none'), 'Gate': ('best_gate', 'tune_T3_gate'),
     'GCCA': ('best_gcca', 'tune_T2_gcca'), 'w/o grid': ('abl_nogrid', 'tune_T4_nogrid')}
rows, got = [], {}
for lab, (pre, st) in M.items():
    g, miss = collect('group', pre, label=lab); assert not miss, (lab, miss); got[lab] = g
    for (k, s), d in g.items():
        rd = RUNS / 'group' / f'{pre}_f{k}_s{s}'
        v = json.loads((rd / 'history.json').read_text())['val_auc_material']; be = max(range(len(v)), key=v.__getitem__)
        rj = json.loads((rd / 'results.json').read_text())
        t = mat_metrics(d)['auc']; assert abs(t - rj['auc_material']) < 1e-5, (rd, t, rj['auc_material'])
        rows.append(dict(model=lab, split=k + 1, seed=s, val_auc=v[be], best_epoch=be + 1, n_epochs=len(v), test_auc=t,
                         tune_val_auc=json.loads((ROOT / 'configs/regression/params_tuned' / f'{st}_f{k}.json').read_text())['best_val_auc']))
R = pd.DataFrame(rows).sort_values(['model', 'split', 'seed']); R.to_csv(O / 'per_run.csv', index=False)
main = ['CMoNet (Mean)', 'Gate', 'GCCA']; R_main = R[R.model.isin(main)].copy()
# ranks among the 3 models (1 = highest), per (split, seed) and per split (seed means)
for c in ('val_auc', 'test_auc'):
    R_main[f'rank_{c}'] = R_main.groupby(['split', 'seed'])[c].rank(ascending=False, method='min').astype(int)
P = R_main.groupby(['model', 'split'])[['val_auc', 'test_auc', 'tune_val_auc']].mean().reset_index()
for c in ('val_auc', 'test_auc', 'tune_val_auc'):
    P[f'rank_{c}'] = P.groupby('split')[c].rank(ascending=False, method='min').astype(int)
P.to_csv(O / 'per_split.csv', index=False); R_main.to_csv(O / 'per_run_ranked.csv', index=False)
S = []
for m in main:
    r, p = R_main[R_main.model == m], P[P.model == m]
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
    """Test ROC-AUC of a against b: corrected t-test and bootstrap over splits and MOFs."""
    fa = pd.DataFrame([dict(fold=k, auc=mat_metrics(d)['auc']) for (k, s), d in got[a].items()]).groupby('fold').auc.mean()
    fb = pd.DataFrame([dict(fold=k, auc=mat_metrics(d)['auc']) for (k, s), d in got[b].items()]).groupby('fold').auc.mean()
    t = nb(fa, fb, a, b); lo, hi = cluster_boot(mat_scores(got[a]), mat_scores(got[b])); t.update(boot_ci95_lo=lo, boot_ci95_hi=hi)
    return t


def effect_val(a, b):   # same NB statistic on the val AUC split means (no bootstrap: val predictions not stored)
    """Validation ROC-AUC of a against b: corrected t-test only (validation predictions are not stored)."""
    fa = R[R.model == a].groupby('split').val_auc.mean(); fb = R[R.model == b].groupby('split').val_auc.mean()
    fa.index = fa.index - 1; fb.index = fb.index - 1; t = nb(fa, fb, a, b); t.update(boot_ci95_lo=None, boot_ci95_hi=None); return t


T = [dict(metric='test', note='', **effect('GCCA', 'CMoNet (Mean)')),
     dict(metric='test', note='reference only, no verdict', **effect('GCCA', 'w/o grid')),
     dict(metric='test', note='earlier comparison (repeated for reference)', **effect('CMoNet (Mean)', 'w/o grid')),
     dict(metric='test', note='', **effect('Gate', 'CMoNet (Mean)')),
     dict(metric='test', note='', **effect('GCCA', 'Gate')),
     dict(metric='val (run best epoch)', note='NB only', **effect_val('GCCA', 'CMoNet (Mean)')),
     dict(metric='val (run best epoch)', note='NB only', **effect_val('Gate', 'CMoNet (Mean)')),
     dict(metric='val (run best epoch)', note='NB only', **effect_val('GCCA', 'Gate'))]
T = pd.DataFrame(T); T.to_csv(O / 'tests.csv', index=False)
pd.set_option('display.width', 250)
print(S.round(4).to_string()); print(P.round(4).to_string())
print(T[['metric', 'A', 'B', 'mean_A', 'mean_B', 'mean_diff', 'n_A_better', 'nb_p', 'ci95_lo', 'ci95_hi', 'boot_ci95_lo', 'boot_ci95_hi', 'note']].round(4).to_string())
