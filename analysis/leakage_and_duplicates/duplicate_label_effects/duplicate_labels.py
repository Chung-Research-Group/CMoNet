#!/usr/bin/env python3
"""Figure 4b: test MOFs of the ungrouped splits with a duplicate in training, by the labels of those duplicates.

Unit = (ungrouped split, group_id, y_true) with a same-group structure in training or validation (lookup_pairs.csv);
scores averaged over the unit's structures, paired with the grouped-split score of the same (group_id, y_true) and seed,
averaged over seeds and classified at -3. Duplicates: 'all opposite' / 'mixed' / 'all same' label. For each group:
accuracy under both splits, the change of the predicted class, and the mean margin on the side of the true class
(score + 3 for hydrophilic, -3 - score for hydrophobic units, in log10 units; > 0 = correct side).
Inputs: analysis/main_results/predictions/predictions_{group_cv,ungrouped}.csv, ../leakage/lookup_pairs.csv.
Outputs (analysis/leakage_and_duplicates/duplicate_label_effects/): units.csv, transitions.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import OUT as RR, THR, out_dir   # noqa: E402

H = out_dir('leakage_and_duplicates/duplicate_label_effects')
G = pd.read_csv(RR / 'main_results/predictions/predictions_group_cv.csv')
U = pd.read_csv(RR / 'main_results/predictions/predictions_ungrouped.csv')
LK = pd.read_csv(RR / 'leakage_and_duplicates/leakage/lookup_pairs.csv').rename(columns={'g': 'group_id', 'fold': 'split'})
LK = LK[LK.leak]
f, y = LK.lookup_frac_hydrophilic, LK.y_true
LK['duplicates'] = np.where(((y == 0) & (f == 1)) | ((y == 1) & (f == 0)), 'all opposite',
                            np.where(((y == 0) & (f == 0)) | ((y == 1) & (f == 1)), 'all same', 'mixed'))
units, rows = [], []
for m in ['CMoNet (GCCA)', 'PMTransformer', 'CGCNN', 'MOFormer']:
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
    pd.concat(units).to_csv(H / 'units.csv', index=False)
T = pd.DataFrame(rows); T.round(4).to_csv(H / 'transitions.csv', index=False)
pd.set_option('display.width', 250); print(T.round(3).to_string(index=False))
