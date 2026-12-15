#!/usr/bin/env python3
"""Table 1 rows of the descriptor random forests (alone, + PACMAN, + EQeq charge statistics) and their tests.

Runs: results/runs/regression/rf (Descriptor RF) and results/runs/descriptor_rf/rf_{pacman,eqeq}
(benchmarks/wrappers/train_rf_reg.py [--charge_stats pacman|eqeq]); CMoNet (GCCA) for reference.
Per MOF; split value = mean over the three seeds; mean (SD) over the five splits; corrected resampled t-tests on the
split values of the ROC-AUC.
Outputs (analysis/main_results/descriptor_rf/): per_run.csv, per_split.csv, table1_rows.csv, nb_tests.csv
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import ROOT, RUNS, collect, mat_metrics, nb, out_dir, read_pred  # noqa: E402

O = out_dir('main_results/descriptor_rf')
SRC = {'Descriptor RF': lambda k, s: RUNS / f'rf/rf_f{k}_s{s}',
       'RF + PACMAN': lambda k, s: ROOT / f'results/runs/descriptor_rf/rf_pacman/rf_pacman_f{k}_s{s}',
       'RF + EQeq': lambda k, s: ROOT / f'results/runs/descriptor_rf/rf_eqeq/rf_eqeq_f{k}_s{s}'}
got, miss = collect('group', 'best_gcca', label='GCCA')
assert not miss
rows = [dict(model='CMoNet (GCCA)', fold=k, seed=s, **mat_metrics(d)) for (k, s), d in got.items()]
for lab, f in SRC.items():
    rows += [dict(model=lab, fold=k, seed=s, **mat_metrics(read_pred(f(k, s)))) for k in range(5) for s in (22, 32, 42)]
P = pd.DataFrame(rows)
P.to_csv(O / 'per_run.csv', index=False)
MET = ['auc', 'acc', 'f1w', 'mcc', 'rec1', 'mae', 'r2']
F = P.groupby(['model', 'fold'])[MET].mean()
F.round(6).to_csv(O / 'per_split.csv')
S = F.groupby('model').agg(['mean', 'std'])
order = ['CMoNet (GCCA)', 'RF + PACMAN', 'RF + EQeq', 'Descriptor RF']
T = pd.DataFrame({m: {c: f"{S.loc[m, (c, 'mean')]:.3f} ({S.loc[m, (c, 'std')]:.3f})" for c in MET} for m in order}).T
T.columns = ['ROC-AUC', 'Accuracy', 'F1 (weighted)', 'MCC', 'Recall (hydrophilic)', 'MAE', 'R2']
T.to_csv(O / 'table1_rows.csv')
a = F['auc'].unstack(0)
pairs = [('RF + PACMAN', 'Descriptor RF'), ('RF + EQeq', 'Descriptor RF'), ('RF + PACMAN', 'RF + EQeq'), ('CMoNet (GCCA)', 'RF + PACMAN')]
pd.DataFrame([nb(a[x], a[y], x, y) for x, y in pairs]).to_csv(O / 'nb_tests.csv', index=False)
print(T.to_string())
