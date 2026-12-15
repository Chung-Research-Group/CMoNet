#!/usr/bin/env python3
"""Long tables of the test predictions of every run, one per evaluation setting.

Outputs (analysis/main_results/predictions/): predictions_group_cv.csv (all models of the five grouped splits),
predictions_ungrouped.csv (ungrouped splits), predictions_charge_control.csv (Graph only with other charges), and
predictions_inventory.csv (number of runs, structures and MOFs per model).
One row per (model, split, seed, test structure): split = k of split_fold{k}.json, score = predicted log10 K_H,
log10_KH = reference log10 K_H, y_true = 1 if hydrophilic, group_id = duplicate group of data/groups/groups.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import CHARGE_MODELS, GID, GROUP_MODELS, KH, LAB, UNG_MODELS, collect, out_dir  # noqa: E402

H = out_dir('main_results/predictions')
CC = {k: v for k, v in CHARGE_MODELS.items() if v[0] == 'charge_controls'}


def build(spec, name):
    """Write the table of the runs in spec ({model: (experiment, run prefix)}) and return its inventory rows."""
    out = []
    for model, (exp, pre) in spec.items():
        got, _ = collect(exp, pre, label=model, check_gid=not exp.startswith('ungrouped'))
        for (k, s), d in sorted(got.items()):
            assert (d.y_true.values == d.mof_id.map(LAB).values).all(), (model, k, s)
            assert np.allclose(d.log10_KH_true, d.mof_id.map(KH))
            out.append(pd.DataFrame(dict(model=model, split=k, seed=s, mof_id=d.mof_id, group_id=d.mof_id.map(GID).astype(int),
                                         y_true=d.y_true.astype(int), score=d.score, log10_KH=d.mof_id.map(KH))))
    T = pd.concat(out, ignore_index=True)
    assert T.notna().all().all()
    T.to_csv(H / name, index=False, float_format='%.8g')
    g = T.groupby(['model', 'split', 'seed'])
    s = pd.DataFrame(dict(n_rows=T.groupby('model').size(), n_runs=g.size().groupby('model').size(),
                          n_structures_per_run=g.size().groupby('model').mean(),
                          n_materials_per_split=g.apply(lambda x: x[['group_id', 'y_true']].drop_duplicates().shape[0])
                          .groupby('model').mean()))
    s = s.reset_index()
    s.insert(0, 'file', name)
    return s


S = pd.concat([build(GROUP_MODELS, 'predictions_group_cv.csv'), build(UNG_MODELS, 'predictions_ungrouped.csv'),
               build(CC, 'predictions_charge_control.csv')])
S.to_csv(H / 'predictions_inventory.csv', index=False)
print(S.to_string(index=False))
