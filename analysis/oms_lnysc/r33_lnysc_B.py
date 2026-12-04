#!/usr/bin/env python3
"""R33 2-2 Ln/Y/Sc sensitivity (instruction 26; stage B copy of the 2-2 part of results_revision_v3/R33_oms/r33_analyze.py).
  (a) stage B group runs runs/group/{best_none,abl_graphonly}_f<k>_s<seed> with the Ln/Y/Sc structures removed from the
      test set only (evaluation only; = 2-2a of summary_tables)
  (b) runs runs/R33_lnysc/{best_none,abl_graphonly}_lnysc_f<k>_s<seed>: Ln/Y/Sc removed from train, val and test
      (folds stageB_input/split_lnysc/split_fold<k>.json; same test set as (a), asserted as in v3)
  plus the full-test reference of the group runs.
Changes from v3 only: stage B runs / groups_2676; Ln/Y/Sc list = stageB_input/split_lnysc/lnysc_structures_2674.txt (281,
checked against 'Metal Types' of the v3 bundle table); score = log10_KH_pred, hydrophilic if >= -3 (v3: y_pred_proba >= 0.5);
missing runs -> splits skipped; if no split has (a) and (b) with all 3 seeds: '계산 불가 (runs missing)'.
Unit: material = (group_id, y_true) of the test structures used; per run metrics; split value = seed mean; mean (SD).
Test (b) vs (a): Nadeau-Bengio corrected t on the split-wise seed means (1/J + 0.2/0.7, df J-1; J = 5 when complete).
Outputs: $STAGEB_OUT/R33_lnysc/{r33_lnysc_per_run.csv, r33_lnysc_summary.csv, r33_lnysc_tests.csv, r33_lnysc.md}"""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(legacy('revision/stageB/analysis_gcca')))
from common_B import I, DS_V3, LAB, OMS_MODELS, SEEDS, collect, complete_folds, mat_metrics, nb, out_dir, split_json   # noqa: E402

O = out_dir('oms_lnysc'); MET = ('n', 'auc', 'acc', 'mcc', 'rec1', 'rec0')
LNS = set(open(I / 'split_lnysc/lnysc_structures_2674.txt').read().split())
LN = set('La Ce Pr Nd Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Y Sc'.split())
ds = pd.read_csv(DS_V3 / 'ASR_data_without_error_unlabeled.csv', usecols=['coreid', 'Metal Types']).set_index('coreid')
flag = ds['Metal Types'].fillna('').apply(lambda t: any(x.strip() in LN for x in t.split(',')))
import json   # noqa: E402
ids = set(LAB)   # the 2,674 v3 noOMS structures
assert len(LNS) == 281 and LNS == set(flag.index[flag]) & ids, 'Ln/Y/Sc list differs from Metal Types'
VA, VB = '(a) Ln/Y/Sc removed from test only', '(b) Ln/Y/Sc removed from train, val and test'
rows, notes = [], []
for pre, lab in ((v, k) for k, v in OMS_MODELS.items()):
    ga, _ = collect('group', pre, label=f'{lab} (a) group runs')
    gb, _ = collect('R33_lnysc', f'{pre}_lnysc', label=f'{lab} (b) Ln/Y/Sc-free runs')
    for k in range(5):
        tb = json.loads((I / f'split_lnysc/split_fold{k}.json').read_text())['test']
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
R = pd.DataFrame(rows); R.to_csv(O / 'r33_lnysc_per_run.csv', index=False)
md = ['# R33 2-2: Ln/Y/Sc sensitivity (stage B regression)', '',
      f'Ln/Y/Sc structures: {len(LNS)} of 2,674. Score = predicted log10 K_H, hydrophilic if >= -3; material level.', '']
tests = []
if len(R):
    c = R.groupby(['model', 'variant', 'split']).seed.nunique(); R = R.set_index(['model', 'variant', 'split']).loc[lambda x: x.index.isin(c[c == 3].index)].reset_index()
    fm = R.groupby(['model', 'variant', 'split'])[list(MET)].mean()
    S = fm.groupby(['model', 'variant']).agg(['mean', 'std']); S.columns = [f'{a}_{b}' for a, b in S.columns]
    S['n_splits'] = fm.groupby(['model', 'variant']).size(); S.round(4).to_csv(O / 'r33_lnysc_summary.csv')
    md += ['## Summary (mean (SD) over splits of the seed means)', '', S.round(3).reset_index().to_markdown(index=False), '']
    for lab in OMS_MODELS:
        if (lab, VA) in S.index and (lab, VB) in S.index:
            ks = sorted(set(fm.loc[(lab, VA)].index) & set(fm.loc[(lab, VB)].index))
            for m in MET[1:]:
                a, b = fm.loc[(lab, VA), m].loc[ks], fm.loc[(lab, VB), m].loc[ks]
                t = nb(b, a, f'{lab} {VB}', f'{lab} {VA}')
                tests.append(dict(model=lab, metric=m, n_splits=len(ks), a=a.mean(), b=b.mean(), diff_b_minus_a=t['mean_diff'],
                                  splits_b_higher=t['n_A_better'], p_nb=t['nb_p'], ci95_lo=t['ci95_lo'], ci95_hi=t['ci95_hi']))
        else:
            notes.append(f'{lab}: 계산 불가 (runs missing) — (b) Ln/Y/Sc-free runs not finished for any split with 3 seeds')
T = pd.DataFrame(tests); T.round(4).to_csv(O / 'r33_lnysc_tests.csv', index=False)
md += ['## (b) vs (a), Nadeau-Bengio corrected t on split-wise seed means', '',
       T.round(4).to_markdown(index=False) if len(T) else '계산 불가 (runs missing)', ''] + [f'- {n}' for n in notes]
(O / 'r33_lnysc.md').write_text('\n'.join(md) + '\n'); print('\n'.join(md))
