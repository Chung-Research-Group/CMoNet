#!/usr/bin/env python3
"""R47 (stage B copy of results_revision_v3/duplicate_label_effects/r47_mechanism.py). Changes only:
  * input: stage B ../predictions/predictions_{group_cv,ungrouped}.csv and ../leakage/lookup_pairs.csv
    (lookup_pairs_B.py); score = predicted log10 K_H, class at >= -3 instead of 0.5
  * mean_p_true_class_* (probability of the true class) has no regression counterpart; replaced by
    mean_margin_true_class_* = mean of (score + 3) for hydrophilic and (-3 - score) for hydrophobic units (log10 units,
    > 0 = correct side)
  * models: those with stage B ungrouped runs (CMoNet (GCCA); instruction 25: + the benchmarks)
Figure 4b units (ungrouped test units with a same-group duplicate in train/val) by the labels of those duplicates, and
how the predicted class changes from the group-based to the ungrouped split. Unit = (ungrouped split, group_id, y_true);
scores averaged over the unit's structures, paired with the group-based score of the same (group_id, y_true) and seed,
then averaged over seeds and classified. Duplicates: 'all opposite' / 'mixed' / 'all same'."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(legacy('revision/stageB/analysis_gcca')))
from common_B import OUT as RR, THR, out_dir   # noqa: E402

H = out_dir('duplicate_label_effects')
G = pd.read_csv(RR / 'predictions/predictions_group_cv.csv'); U = pd.read_csv(RR / 'predictions/predictions_ungrouped.csv')
LK = pd.read_csv(RR / 'leakage/lookup_pairs.csv').rename(columns={'g': 'group_id', 'fold': 'split'})
LK = LK[LK.leak]
f, y = LK.lookup_frac_hydrophilic, LK.y_true
LK['duplicates'] = np.where(((y == 0) & (f == 1)) | ((y == 1) & (f == 0)), 'all opposite',
                            np.where(((y == 0) & (f == 0)) | ((y == 1) & (f == 1)), 'all same', 'mixed'))
units, rows = [], []
for m in ['CMoNet (GCCA)', 'PMTransformer', 'CGCNN', 'MOFormer']:
    if not ((U.model == m).any() and (G.model == m).any()):
        print(f'[skip] {m}: no stage B ungrouped (or group) run'); continue
    r = U[U.model == m]; ok = r.groupby('split').seed.nunique(); r = r[r.split.isin(ok[ok == 3].index)]
    rm = r.groupby(['seed', 'split', 'group_id', 'y_true'], as_index=False).score.mean()
    gm = G[G.model == m].groupby(['seed', 'group_id', 'y_true'], as_index=False).score.mean()
    J = rm.merge(gm, on=['seed', 'group_id', 'y_true'], suffixes=('_u', '_g'))
    J = J.groupby(['split', 'group_id', 'y_true'], as_index=False)[['score_u', 'score_g']].mean()
    J = J.merge(LK[['split', 'group_id', 'y_true', 'duplicates', 'lookup_frac_hydrophilic', 'n_trainval_same_group']], on=['split', 'group_id', 'y_true'])
    J['model'] = m
    J['correct_group'] = (J.score_g >= THR) == (J.y_true == 1); J['correct_ungrouped'] = (J.score_u >= THR) == (J.y_true == 1)
    units.append(J)
    sgn = lambda x, c: np.where(x.y_true == 1, x[c] - THR, THR - x[c])
    for d, x in list(J.groupby('duplicates')) + [('all', J)]:
        rows.append(dict(model=m, duplicates=d, n_units=len(x), hydrophilic_share=x.y_true.mean(),
                         acc_group=x.correct_group.mean(), acc_ungrouped=x.correct_ungrouped.mean(),
                         correct_to_correct=int((x.correct_group & x.correct_ungrouped).sum()),
                         correct_to_wrong=int((x.correct_group & ~x.correct_ungrouped).sum()),
                         wrong_to_correct=int((~x.correct_group & x.correct_ungrouped).sum()),
                         wrong_to_wrong=int((~x.correct_group & ~x.correct_ungrouped).sum()),
                         mean_margin_true_class_group=float(sgn(x, 'score_g').mean()),
                         mean_margin_true_class_ungrouped=float(sgn(x, 'score_u').mean()),
                         ungrouped_splits=','.join(map(str, sorted(J.split.unique())))))
if units:
    pd.concat(units).to_csv(H / 'r47_units.csv', index=False)
T = pd.DataFrame(rows); T.round(4).to_csv(H / 'r47_transitions.csv', index=False)
pd.set_option('display.width', 250); print(T.round(3).to_string(index=False))
