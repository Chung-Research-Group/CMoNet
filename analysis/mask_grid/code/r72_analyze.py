#!/usr/bin/env python3
"""Instruction 36 R72: mask-only grid (instr36/runs/r72_f<k>_s<seed>) vs w/o charge (GCCA) and Graph only w/o charge
(stage B runs, read with common_B). Material = (group_id, y_true) mean predicted log10 K_H; hydrophilic if >= -3.
Per run ROC-AUC / accuracy / MCC / recall -> seed mean per split -> mean (SD) over 5 splits. Comparisons: mean difference,
splits where R72 is higher, NB corrected p (common_B.nb, df 4), fold-cluster bootstrap 95% CI (instr35/code/analyze.py
boot: splits resampled, then materials present in both, same draw for both models and all seeds; 2,000 draws, rng 0)."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(legacy('revision/stageB/analysis_gcca')))
sys.path.insert(0, str(legacy('revision/stageB_final_gcca') / 'instr35/code'))
import common_B as C
import analyze as A35            # boot(), MET only (main() not run)
O = legacy('revision/stageB_final_gcca/instr36')
def r72():
    got, miss = {}, []
    for k in C.FOLDS:
        for s in C.SEEDS:
            d = O / 'runs' / f'r72_f{k}_s{s}'
            if C.done(d): got[(k, s)] = C.read_pred(d, C.THR, True)
            else: miss.append(d.name)
    return got, miss
M = {'R72 (mask-only grid)': r72(), 'w/o charge (GCCA)': C.collect('group', 'abl_nochg_gcca', quiet=True),
     'Graph only w/o charge': C.collect('group', 'abl_graphonly_nochg', quiet=True)}
for m, (g, miss) in M.items(): assert not miss, (m, miss)
PR = []
for m, (g, _) in M.items():
    for (k, s), d in sorted(g.items()):
        q = C.mat(d); x = C.metrics(q.y_true, q.score, None, thr=C.THR)
        PR.append(dict(model=m, split=k, seed=s, n_structures=len(d), n_materials=len(q), **{c: x[c] for c in A35.MET}))
PR = pd.DataFrame(PR); PR.to_csv(O / 'per_run.csv', index=False)
SP = PR.groupby(['model', 'split'])[A35.MET].mean()
base = {'w/o charge (GCCA)': 0.884, 'Graph only w/o charge': 0.849}
for m, v in base.items():
    got = SP.loc[m].auc.mean(); assert round(got, 3) == v, (m, got)
tab = []
for m in M:
    x = SP.loc[m]; tab.append(dict(row='summary', model=m, **{f'{c}': f'{x[c].mean():.3f} ({x[c].std(ddof=1):.3f})' for c in A35.MET}))
R = M['R72 (mask-only grid)'][0]
for b in ('w/o charge (GCCA)', 'Graph only w/o charge'):
    ci = A35.boot(C.mat_scores(R), C.mat_scores(M[b][0]), C.THR, C.THR)
    for c in A35.MET:
        t = C.nb(SP.loc['R72 (mask-only grid)'][c], SP.loc[b][c], 'R72', b)
        tab.append(dict(row='comparison', model=f'R72 - {b}', metric=c, mean_diff=round(t['mean_diff'], 4), splits_R72_higher=t['n_A_better'],
                        nb_p=round(t['nb_p'], 4), boot_ci95=f'{ci[c][0]:+.3f} to {ci[c][1]:+.3f}', nb_ci95=f'{t["ci95_lo"]:+.3f} to {t["ci95_hi"]:+.3f}'))
T = pd.DataFrame(tab); T.to_csv(O / 'r72_table.csv', index=False)
SP.round(4).to_csv(O / 'r72_per_split.csv')
pd.set_option('display.width', 250); print(T.to_string(index=False)); print(SP.auc.unstack(0).round(4))
