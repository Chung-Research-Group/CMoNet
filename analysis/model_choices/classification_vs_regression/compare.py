#!/usr/bin/env python3
"""Table S6: every model trained as a binary classifier against the regression model of the paper, on the same five
grouped splits and test structures.

A MOF is a (group_id, y_true) pair with the mean score of its structures; per run metrics -> seed mean per split ->
mean (SD) over the splits. Classifier: score = P(hydrophilic), hydrophilic if >= 0.5; regression: score = predicted
log10 K_H, hydrophilic if >= -3. Tests on the five split values: corrected resampled t-test (common.nb) and the
bootstrap over splits and MOFs (splits drawn with replacement, then MOFs within each drawn split, the same draw for both
versions and all seeds; 2,000 draws, rng 0; MOFs present in both).
Runs: results/runs/classification_vs_regression/<model>_f<k>_s<seed> (classifiers) and results/runs/regression/.
Outputs (analysis/model_choices/classification_vs_regression/): per_run.csv, per_split.csv, table_s6.csv, other_metrics.csv
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import common as C  # noqa: E402

H = C.out_dir('model_choices/classification_vs_regression')
CR = C.ROOT / 'results/runs/classification_vs_regression'
MODELS = [  # label, regression (experiment, prefix), classifier prefix
    ('CMoNet (GCCA)', ('group', 'best_gcca'), 'best_gcca'), ('CMoNet (Mean)', ('group', 'best_none'), 'best_none'),
    ('CMoNet (Gate)', ('group', 'best_gate'), 'best_gate'), ('PMTransformer', ('pmt', 'pmt'), 'pmt'),
    ('CGCNN', ('cgcnn', 'cgcnn'), 'cgcnn'), ('MOFormer', ('moformer', 'moformer'), 'moformer'),
    ('w/o volume (Mean)', ('group', 'abl_novol_mean'), 'abl_novol_mean'), ('w/o charge (Mean)', ('group', 'abl_nochg_mean'), 'abl_nochg_mean'),
    ('w/o grid', ('group', 'abl_nogrid'), 'abl_nogrid'), ('Graph only', ('group', 'abl_graphonly'), 'abl_graphonly'),
    ('Graph only w/o charge', ('group', 'abl_graphonly_nochg'), 'abl_graphonly_nochg'), ('w/o graph', ('group', 'abl_nograph'), 'abl_nograph'),
    ('Grid only', ('group', 'abl_gridonly'), 'abl_gridonly')]
MET = ['auc', 'acc', 'mcc', 'rec1']
NAME = {'auc': 'ROC-AUC', 'acc': 'Accuracy', 'mcc': 'MCC', 'rec1': 'Recall (hydrophilic)'}
THR = {'cls': 0.5, 'reg': -3.0}


def read_cls(d):
    """Test predictions of a classifier run with the score column."""
    x = pd.read_csv(d / 'test_predictions.csv')
    assert not x.mof_id.duplicated().any() and (x.mof_id.map(C.GID) == x.group_id).all() and (x.mof_id.map(C.LAB) == x.y_true).all(), d
    return x.assign(score=x.y_pred_proba, log10_KH_true=x.mof_id.map(C.KH))


def run_rows(label, task, got):
    """Metrics per MOF of every run."""
    rows = []
    for (k, s), d in sorted(got.items()):
        q = C.mat(d)
        m = C.metrics(q.y_true, q.score, None, thr=THR[task])
        rows.append(dict(model=label, task=task, split=k, seed=s, n_structures=len(d), n_materials=len(q), **{c: m[c] for c in MET}))
    return rows


PR, PS, T, O = [], [], [], []
for label, (exp, pre), cpre in MODELS:
    gr, mr = C.collect(exp, pre, quiet=True)
    gc = {(k, s): read_cls(CR / f'{cpre}_f{k}_s{s}') for k in C.FOLDS for s in C.SEEDS}
    assert not mr and all(set(gc[key].mof_id) == set(gr[key].mof_id) for key in gc), label
    folds = list(C.FOLDS)
    rc, rr = run_rows(label, 'cls', gc), run_rows(label, 'reg', gr)
    PR += rc + rr
    SC = pd.DataFrame(rc).groupby('split')[MET + ['n_structures', 'n_materials']].mean()
    SR = pd.DataFrame(rr).groupby('split')[MET + ['n_structures', 'n_materials']].mean()
    for k in folds:
        PS.append(dict(model=label, split=k + 1, n_structures=SR.n_structures[k], n_materials=SR.n_materials[k],
                       **{f'cls_{c}': SC[c][k] for c in MET}, **{f'reg_{c}': SR[c][k] for c in MET}))
    ci = C.boot_metrics(C.mat_scores(gr, folds), C.mat_scores(gc, folds), THR['reg'], THR['cls'])
    for c in MET:
        t = C.nb(SR[c], SC[c], 'reg', 'cls')
        ms = lambda S: f'{S[c].mean():.3f} ({S[c].std(ddof=1):.3f})'
        row = dict(model=label, metric=NAME[c], Classification=ms(SC), Regression=ms(SR), Difference=round(t['mean_diff'], 4),
                   splits_reg_higher=t['n_A_better'], p=round(t['nb_p'], 4), ci95=f'{ci[c][0]:+.3f} to {ci[c][1]:+.3f}',
                   ci95_lo=ci[c][0], ci95_hi=ci[c][1], nb_ci95=f'{t["ci95_lo"]:+.3f} to {t["ci95_hi"]:+.3f}', n_splits=len(folds),
                   n_test_structures=int(SR.n_structures.sum()), n_test_materials=int(SR.n_materials.sum()))
        (T if c == 'auc' else O).append(row)
    print(T[-1], flush=True)
pd.DataFrame(PR).to_csv(H / 'per_run.csv', index=False)
pd.DataFrame(PS).to_csv(H / 'per_split.csv', index=False)
pd.DataFrame(T).drop(columns='metric').to_csv(H / 'table_s6.csv', index=False)
pd.DataFrame(O).to_csv(H / 'other_metrics.csv', index=False)
