#!/usr/bin/env python3
"""Instruction 33 R65 statistics: Table 1 metrics (material unit; split = seed mean; mean (SD) over 5 splits; common_B.mat_metrics)
and NB-corrected t tests on split-wise ROC-AUC (common_B.nb, 1/J + 0.2/0.7, df 4), plus (d) before/after the 'unknown' fix:
before = stageB/runs/rf (Descriptor RF) and instr31/1_rf_charge/runs (RF + PACMAN), after = r65/runs."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import sys
from pathlib import Path
import pandas as pd
R = legacy('revision'); sys.path.insert(0, str(R / 'stageB/analysis_gcca'))
from common_B import collect, read_pred, mat_metrics, nb   # noqa: E402
O = legacy('revision/stageB_final_gcca/instr33') / 'r65'; I31 = O.parents[1] / 'instr31/1_rf_charge/runs'
SRC = {'Descriptor RF': lambda k, s: O / f'runs/rf/rf_f{k}_s{s}', 'RF + PACMAN': lambda k, s: O / f'runs/rf_pacman/rf_pacman_f{k}_s{s}',
       'RF + EQeq': lambda k, s: O / f'runs/rf_eqeq/rf_eqeq_f{k}_s{s}',
       'Descriptor RF (before fix)': lambda k, s: R / f'stageB/runs/rf/rf_f{k}_s{s}', 'RF + PACMAN (before fix)': lambda k, s: I31 / f'rf_chg_f{k}_s{s}'}
rows = []
got, miss = collect('group', 'best_gcca', label='GCCA'); assert not miss
rows += [dict(model='CMoNet (GCCA)', fold=k, seed=s, **mat_metrics(d)) for (k, s), d in got.items()]
for lab, f in SRC.items():
    rows += [dict(model=lab, fold=k, seed=s, **mat_metrics(read_pred(f(k, s)))) for k in range(5) for s in (22, 32, 42)]
P = pd.DataFrame(rows); P.to_csv(O / 'per_run.csv', index=False)
MET = ['auc', 'acc', 'f1w', 'mcc', 'rec1', 'mae', 'r2']
F = P.groupby(['model', 'fold'])[MET].mean(); F.round(6).to_csv(O / 'per_split.csv')
S = F.groupby('model').agg(['mean', 'std'])
order = ['CMoNet (GCCA)', 'RF + PACMAN', 'RF + EQeq', 'Descriptor RF', 'RF + PACMAN (before fix)', 'Descriptor RF (before fix)']
T = pd.DataFrame({m: {c: f"{S.loc[m, (c, 'mean')]:.3f} ({S.loc[m, (c, 'std')]:.3f})" for c in MET} for m in order}).T
T.columns = ['ROC-AUC', 'Accuracy', 'F1 (weighted)', 'MCC', 'Recall (hydrophilic)', 'MAE', 'R2']; T.to_csv(O / 'table1_rows.csv')
a = F['auc'].unstack(0)
pairs = [('RF + PACMAN', 'Descriptor RF'), ('RF + EQeq', 'Descriptor RF'), ('RF + PACMAN', 'RF + EQeq'), ('CMoNet (GCCA)', 'RF + PACMAN'),
         ('Descriptor RF', 'Descriptor RF (before fix)'), ('RF + PACMAN', 'RF + PACMAN (before fix)')]
N = pd.DataFrame([nb(a[x], a[y], x, y) for x, y in pairs]); N.to_csv(O / 'nb_tests.csv', index=False)
print(T.to_markdown()); print(a[order].round(4).to_string())
print(N[['A', 'B', 'mean_diff', 'n_A_better', 'nb_p', 'ci95_lo', 'ci95_hi']].round(4).to_string())
