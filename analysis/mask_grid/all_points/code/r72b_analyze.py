#!/usr/bin/env python3
"""Instruction 36 R72b: same analysis as instr36/code/r72_analyze.py (unchanged), with R72 (existing, instr36/runs) and R72b
(patch aux target = mean over all 125 points, instr36/r72b/runs) side by side. Material = (group_id, y_true) mean predicted
log10 K_H; hydrophilic if >= -3. Per run metrics -> seed mean per split -> mean (SD) over 5 splits. Comparisons vs
w/o charge (GCCA) and Graph only w/o charge (+ R72b - R72): mean difference, splits where the first model is higher, NB corrected
p (common_B.nb, df 4), fold-cluster bootstrap 95% CI (instr35/code/analyze.py boot; 2,000 draws, rng 0)."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(legacy('revision/stageB/analysis_gcca')))
sys.path.insert(0, str(legacy('revision/stageB_final_gcca') / 'instr35/code'))
import common_B as C
import analyze as A35            # boot(), MET only (main() not run)
O = legacy('revision/stageB_final_gcca/instr36/r72b'); I36 = O.parent


def own(root, pre):
    got, miss = {}, []
    for k in C.FOLDS:
        for s in C.SEEDS:
            d = root / f'{pre}_f{k}_s{s}'
            if C.done(d): got[(k, s)] = C.read_pred(d, C.THR, True)
            else: miss.append(d.name)
    return got, miss


R72, R72B, BA, BB = 'R72 (patch target: accessible mean = 1)', 'R72b (patch target: 125-point mean)', 'w/o charge (GCCA)', 'Graph only w/o charge'
M = {R72: own(I36 / 'runs', 'r72'), R72B: own(O / 'runs', 'r72b'), BA: C.collect('group', 'abl_nochg_gcca', quiet=True),
     BB: C.collect('group', 'abl_graphonly_nochg', quiet=True)}
for m, (g, miss) in M.items(): assert not miss, (m, miss)
PR = []
for m, (g, _) in M.items():
    for (k, s), d in sorted(g.items()):
        q = C.mat(d); x = C.metrics(q.y_true, q.score, None, thr=C.THR)
        PR.append(dict(model=m, split=k, seed=s, n_structures=len(d), n_materials=len(q), **{c: x[c] for c in A35.MET}))
PR = pd.DataFrame(PR); PR.to_csv(O / 'per_run.csv', index=False)
SP = PR.groupby(['model', 'split'])[A35.MET].mean()
for m, v in {BA: 0.884, BB: 0.849, R72: 0.811}.items():
    got = SP.loc[m].auc.mean(); assert round(got, 3) == v, (m, got)      # baselines and existing R72 reproduced
old = pd.read_csv(I36 / 'r72_per_split.csv').set_index(['model', 'split'])
assert (old.loc['R72 (mask-only grid)'].auc.round(4).values == SP.loc[R72].auc.round(4).values).all()
rows = []
for m in M:
    x = SP.loc[m]; rows.append(dict(row='summary', model=m, **{c: f'{x[c].mean():.3f} ({x[c].std(ddof=1):.3f})' for c in A35.MET},
                                    **{f'auc_split{k}': round(x.auc[k], 4) for k in C.FOLDS}))
for a, b in [(R72, BA), (R72B, BA), (R72, BB), (R72B, BB), (R72B, R72)]:
    ci = A35.boot(C.mat_scores(M[a][0]), C.mat_scores(M[b][0]), C.THR, C.THR)
    for c in A35.MET:
        t = C.nb(SP.loc[a][c], SP.loc[b][c], a, b)
        rows.append(dict(row='comparison', model=f'{a.split(" (")[0]} - {b}', metric=c, mean_diff=round(t['mean_diff'], 4),
                         splits_first_higher=t['n_A_better'], nb_p=round(t['nb_p'], 4), boot_ci95=f'{ci[c][0]:+.3f} to {ci[c][1]:+.3f}',
                         nb_ci95=f'{t["ci95_lo"]:+.3f} to {t["ci95_hi"]:+.3f}',
                         **{f'diff_split{k}': round(t[f'diff_fold{k}'], 4) for k in C.FOLDS}))
T = pd.DataFrame(rows); T.to_csv(O / 'r72b_table.csv', index=False)
SP.round(4).to_csv(O / 'r72b_per_split.csv')
pd.set_option('display.width', 300); pd.set_option('display.max_columns', 30)
print(T[T.row == 'summary'].dropna(axis=1).to_string(index=False))
print(T[(T.row == 'comparison') & (T.metric == 'auc')].dropna(axis=1).to_string(index=False))
print(T[(T.row == 'comparison') & (T.metric != 'auc')][['model', 'metric', 'mean_diff', 'splits_first_higher', 'nb_p', 'boot_ci95']].to_string(index=False))
print(SP.auc.unstack(0).round(4))
