#!/usr/bin/env python3
"""R72 final aggregation (no training). R72 = mask grid, aux target = mean over accessible points (instr36/runs/r72_*);
R72b = mask grid, aux target = mean over all 125 points (instr36/r72b/runs/r72b_*). 5 splits x seeds 22/32/42.
Same evaluation as Table S12 / S13 and instr36/r72b/code/r72b_analyze.py: material = (group_id, y_true), mean predicted
log10 K_H, hydrophilic if >= -3 (common_B). Per metric: split value = seed mean; mean over 5 splits of the A - B split
differences, splits where A is higher, NB corrected t (1/J + 0.2/0.7, df 4; common_B.nb), hierarchical bootstrap 95 %
(instr35/code/analyze.py boot: splits resampled, then MOFs within each drawn split, same MOFs for both models and all seeds;
2,000 draws, rng 0). Stops (exit 2) if the ROC-AUC rows differ from the values reported before.
Table S13 rows: per split, ROC-AUC mean +- SD (3 seeds), accuracy mean +- SD, min-max % of test MOFs predicted hydrophilic."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(legacy('revision/stageB/analysis_gcca')))
sys.path.insert(0, str(legacy('revision/stageB_final_gcca') / 'instr35/code'))
import common_B as C
import analyze as A35
O = legacy('revision/stageB_final_gcca/instr36/r72_final'); I36 = O.parent
NAME = {'auc': 'ROC-AUC', 'acc': 'Accuracy', 'mcc': 'MCC', 'rec1': 'Recall (hydrophilic)'}


def own(root, pre):
    got = {}
    for k in C.FOLDS:
        for s in C.SEEDS:
            d = root / f'{pre}_f{k}_s{s}'; assert C.done(d), d
            got[(k, s)] = C.read_pred(d, C.THR, True)
    return got


M = {'R72': own(I36 / 'runs', 'r72'), 'R72b': own(I36 / 'r72b/runs', 'r72b')}
for lab, pre in (('w/o charge (GCCA)', 'abl_nochg_gcca'), ('Graph only w/o charge', 'abl_graphonly_nochg')):
    g, miss = C.collect('group', pre, quiet=True); assert not miss, miss; M[lab] = g
PR = []
for m, g in M.items():
    for (k, s), d in sorted(g.items()):
        q = C.mat(d); x = C.metrics(q.y_true, q.score, None, thr=C.THR)
        PR.append(dict(model=m, split=k + 1, seed=s, n_mof=len(q), **{c: x[c] for c in NAME}, pred_hydrophilic_pct=100 * x['pred_hydrophilic_frac']))
PR = pd.DataFrame(PR); PR.to_csv(O / 'per_run.csv', index=False)
SP = PR.groupby(['model', 'split'])[list(NAME)].mean()
rows = []; RAW = {}
for a in ('R72', 'R72b'):
    for b in ('w/o charge (GCCA)', 'Graph only w/o charge'):
        ci = A35.boot(C.mat_scores(M[a]), C.mat_scores(M[b]), C.THR, C.THR)
        for c in NAME:
            t = C.nb(SP.loc[a][c], SP.loc[b][c], a, b)
            RAW[(a, b, c)] = (t['mean_diff'], t['n_A_better'], t['nb_p'], ci[c][0], ci[c][1])
            rows.append(dict(A=a, B=b, metric=NAME[c], mean_A=round(t['mean_A'], 4), mean_B=round(t['mean_B'], 4), mean_diff=round(t['mean_diff'], 4),
                             splits_A_higher=t['n_A_better'], nb_p=round(t['nb_p'], 4), boot_ci95_lo=round(ci[c][0], 4), boot_ci95_hi=round(ci[c][1], 4),
                             cell=f"{t['mean_diff']:+.3f} ({t['n_A_better'].split('/')[0]}; {t['nb_p']:.3f}) [{ci[c][0]:+.3f}, {ci[c][1]:+.3f}]",
                             **{f'diff_split{k + 1}': round(t[f'diff_fold{k + 1}'] if f'diff_fold{k + 1}' in t else t[f'diff_fold{k}'], 4) for k in C.FOLDS}))
T = pd.DataFrame(rows)
# check against the values reported before (ROC-AUC, 3 decimals)
REF = {('R72', 'w/o charge (GCCA)'): (-0.073, '0/5', 0.011, -0.099, -0.049), ('R72b', 'w/o charge (GCCA)'): (-0.066, '0/5', 0.002, -0.085, -0.046),
       ('R72', 'Graph only w/o charge'): (-0.038, '0/5', 0.030, -0.058, -0.018), ('R72b', 'Graph only w/o charge'): (-0.031, '0/5', 0.034, -0.048, -0.012)}
bad = []
for (a, b), (d, n, p, lo, hi) in REF.items():
    r = RAW[(a, b, 'auc')]
    got = (round(r[0], 3), r[1], round(r[2], 3), round(r[3], 3), round(r[4], 3))
    if got != (d, n, p, lo, hi):  # raw values rounded once to 3 decimals
        bad.append(f'{a} - {b}: reported {(d, n, p, lo, hi)}, now {got}')
T.to_csv(O / 'tableS12_mask_rows.csv', index=False)
s13 = []
for m in ('R72', 'R72b'):
    for k in range(1, 6):
        x = PR[(PR.model == m) & (PR.split == k)]
        s13.append(dict(model=m, split=k, roc_auc=f'{x.auc.mean():.3f} ± {x.auc.std(ddof=1):.3f}', accuracy=f'{x.acc.mean():.3f} ± {x.acc.std(ddof=1):.3f}',
                        pred_hydrophilic_pct_min_max=f'{x.pred_hydrophilic_pct.min():.1f}–{x.pred_hydrophilic_pct.max():.1f}',
                        roc_auc_mean=round(x.auc.mean(), 4), roc_auc_sd=round(x.auc.std(ddof=1), 4), acc_mean=round(x.acc.mean(), 4), acc_sd=round(x.acc.std(ddof=1), 4)))
pd.DataFrame(s13).to_csv(O / 'tableS13_mask_rows.csv', index=False)
(O / 'reference_check.txt').write_text('ROC-AUC rows vs reported values: ' + ('all equal\n' if not bad else 'DIFFERENT\n' + '\n'.join(bad) + '\n'))
print(open(O / 'reference_check.txt').read())
sys.exit(2 if bad else 0)
