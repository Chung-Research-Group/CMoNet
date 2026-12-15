#!/usr/bin/env python3
"""Table S23: sensitivity to the Ln/Y/Sc structures.

  (a) grouped-split runs with the Ln/Y/Sc structures removed from the test sets only (evaluation only)
  (b) runs trained without the Ln/Y/Sc structures (removed from training, validation and test;
      data/splits/split_lnysc/split_fold<k>.json; the same test sets as (a), checked)
  and the full test sets of the grouped-split runs as reference.
Ln/Y/Sc structures: data/splits/split_lnysc/lnysc_structures_2674.txt (281; checked against 'Metal Types').
A MOF is a (group_id, y_true) pair; metrics per run, split value = seed mean, mean (SD) over splits.
Test (b) against (a): corrected resampled t-test on the split values.
Outputs (analysis/generalization/oms_lnysc/): lnysc_per_run.csv, lnysc_summary.csv, lnysc_tests.csv
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import DATA, DS, LAB, OMS_MODELS, SEEDS, collect, mat_metrics, nb, out_dir   # noqa: E402

O = out_dir('generalization/oms_lnysc')
MET = ('n', 'auc', 'acc', 'mcc', 'rec1', 'rec0')
LNS = set(open(DATA / 'splits/split_lnysc/lnysc_structures_2674.txt').read().split())
LN = set('La Ce Pr Nd Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Y Sc'.split())
ds = pd.read_csv(DS / 'ASR_data_without_error_unlabeled.csv', usecols=['coreid', 'Metal Types']).set_index('coreid')
flag = ds['Metal Types'].fillna('').apply(lambda t: any(x.strip() in LN for x in t.split(',')))
import json   # noqa: E402
ids = set(LAB)   # the 2,674 structures of the data set
assert len(LNS) == 281 and LNS == set(flag.index[flag]) & ids, 'Ln/Y/Sc list differs from Metal Types'
VA, VB = '(a) Ln/Y/Sc removed from test only', '(b) Ln/Y/Sc removed from train, val and test'
rows = []
for pre, lab in ((v, k) for k, v in OMS_MODELS.items()):
    ga, _ = collect('group', pre, label=f'{lab} (a) group runs')
    gb, _ = collect('lnysc_removed', f'{pre}_lnysc', label=f'{lab} (b) Ln/Y/Sc-free runs')
    for k in range(5):
        tb = json.loads((DATA / f'splits/split_lnysc/split_fold{k}.json').read_text())['test']
        for s in SEEDS:
            if (k, s) in ga:
                t = ga[(k, s)]
                rows.append(dict(model=lab, variant='full test (reference)', split=k, seed=s, **mat_metrics(t)))
                rows.append(dict(model=lab, variant=VA, split=k, seed=s, **mat_metrics(t[~t.mof_id.isin(LNS)])))
                if (k, s) in gb:
                    b = gb[(k, s)]
                    assert not b.mof_id.isin(LNS).any() and set(b.mof_id) == set(t.mof_id) - LNS == set(tb), (lab, k, s)
            if (k, s) in gb:
                rows.append(dict(model=lab, variant=VB, split=k, seed=s, **mat_metrics(gb[(k, s)])))
R = pd.DataFrame(rows); R.to_csv(O / 'lnysc_per_run.csv', index=False)
tests = []
if len(R):
    c = R.groupby(['model', 'variant', 'split']).seed.nunique(); R = R.set_index(['model', 'variant', 'split']).loc[lambda x: x.index.isin(c[c == 3].index)].reset_index()
    fm = R.groupby(['model', 'variant', 'split'])[list(MET)].mean()
    S = fm.groupby(['model', 'variant']).agg(['mean', 'std']); S.columns = [f'{a}_{b}' for a, b in S.columns]
    S['n_splits'] = fm.groupby(['model', 'variant']).size(); S.round(4).to_csv(O / 'lnysc_summary.csv')
    for lab in OMS_MODELS:
        if (lab, VA) in S.index and (lab, VB) in S.index:
            ks = sorted(set(fm.loc[(lab, VA)].index) & set(fm.loc[(lab, VB)].index))
            for m in MET[1:]:
                a, b = fm.loc[(lab, VA), m].loc[ks], fm.loc[(lab, VB), m].loc[ks]
                t = nb(b, a, f'{lab} {VB}', f'{lab} {VA}')
                tests.append(dict(model=lab, metric=m, n_splits=len(ks), a=a.mean(), b=b.mean(), diff_b_minus_a=t['mean_diff'],
                                  splits_b_higher=t['n_A_better'], p_nb=t['nb_p'], ci95_lo=t['ci95_lo'], ci95_hi=t['ci95_hi']))
T = pd.DataFrame(tests); T.round(4).to_csv(O / 'lnysc_tests.csv', index=False)
