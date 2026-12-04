#!/usr/bin/env python3
"""[Stage B copy of results_revision_v3/main_comparison/make_tables.py. Changes only: input = stats_cv5_B.py /
paper_extras_B.py outputs of the stage B regression runs; the Descriptor RF row is the stage B RF regression (runs/rf; instruction 25) instead of the PI / R38 rows;
models without finished runs are written as 'not run yet'; outputs in $STAGEB_OUT/main_comparison/tables.]
Tables 1, 2, S6, S7 in the format of MEFNet_package/figures/tables/*.csv (paper format, 2 dp, classification metrics).
Value = mean over the split means (seed-averaged) and, in parentheses, SD (ddof=1) of the split means; material level.
The full metric set incl. MAE / RMSE / R2 / Spearman is in ../summary_tables/."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import shutil, sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(legacy('revision/stageB/analysis_gcca')))
from common_B import OUT as _O   # noqa: E402

H = _O / 'main_comparison'; (H / 'tables').mkdir(parents=True, exist_ok=True)
R = pd.read_csv(H / 'analysis/nested_per_run.csv')
COLS = [('auc', 'ROC-AUC'), ('acc', 'Accuracy'), ('f1w', 'F1-score'), ('mcc', 'MCC'), ('rec1', 'Recall (hydrophilic)')]
fm = R.groupby(['model', 'fold'])[[c for c, _ in COLS]].mean()
S = fm.groupby('model').agg(['mean', 'std']); NS = fm.groupby('model').size()
LAB = {'Mean': 'CMoNet (Mean)', 'GCCA': 'CMoNet (GCCA)', 'Gate': 'CMoNet (Gate)', 'PMT': 'PMTransformer'}
cell = lambda m, c: ('not run yet' if m not in S.index else
                     f"{S.loc[m, (c, 'mean')]:.2f} ({S.loc[m, (c, 'std')]:.2f})" + ('' if NS[m] == 5 else f' [{NS[m]}/5 splits]'))
T1 = ['GCCA', 'Mean', 'Gate', 'PMT', 'CGCNN', 'MOFormer', 'Descriptor RF']
pd.DataFrame([{'Model': LAB.get(m, m), **{h: cell(m, c) for c, h in COLS}} for m in T1]).to_csv(H / 'tables/Table1.csv', index=False)
T2 = [('GCCA', '✓✓✓✓'), ('w/o volume', '✓✓✓–'), ('w/o charge', '✓–✓✓'), ('w/o grid', '✓✓–✓'), ('Graph only', '✓✓––'),
      ('Graph only w/o charge', '✓–––'), ('w/o graph', '––✓✓'), ('Grid only', '––✓–')]
pd.DataFrame([{'Model': LAB.get(m, m), **dict(zip(['Graph', 'Charge', 'Grid', 'Volume'], f)), **{h: cell(m, c) for c, h in COLS}}
              for m, f in T2]).to_csv(H / 'tables/Table2.csv', index=False)
num = S.copy(); num.columns = [f'{c}_{s}' for c, s in num.columns]; num['n_splits'] = NS; num.round(4).to_csv(H / 'tables/Table1_2_numeric.csv')
shutil.copy(H / 'analysis/TableS6_pairwise.csv', H / 'tables/TableS6.csv')
shutil.copy(H / 'analysis/TableS7_per_split.csv', H / 'tables/TableS7.csv')
for t in ('Table1', 'Table2'):
    print(pd.read_csv(H / f'tables/{t}.csv').to_string(index=False))
