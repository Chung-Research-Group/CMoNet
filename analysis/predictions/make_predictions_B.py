#!/usr/bin/env python3
"""R13 (stage B): one long table of test predictions per evaluation setting.
Copy of results_revision_v3/predictions/make_predictions.py with only the necessary changes:
  * runs: stage B regression runs (stageB/runs/{group,cgcnn,pmt,moformer,rf,ungrouped,ungrouped_bench/*,R48}) instead of pkg_v3 / runs_v3
  * score column 'score' = predicted log10 K_H (log10_KH_pred) instead of y_pred_proba; log10_KH = true log10 K_H
    (target_v3.csv; = test_predictions.csv log10_KH_true, checked)
  * group_id = stage B CrystalNets group (groups_2676) for every file, also the ungrouped one; labels = labels_v3.csv
  * missing runs are skipped with a note (the v3 script asserted 15 runs per model); predictions_inventory.csv gives
    the number of runs per model
One row per (model, split, seed, test structure). split = fold index k of split_fold{k}.json (= Split k+1)."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(legacy('revision/stageB/analysis_gcca')))
from common_B import GROUP_MODELS, UNG_MODELS, R48_MODELS, GID, LAB, KH, collect, out_dir   # noqa: E402

H = out_dir('predictions')
CC = {k: v for k, v in R48_MODELS.items() if v[0] == 'R48'}


def build(spec, name):
    out = []
    for model, (exp, pre) in spec.items():
        got, miss = collect(exp, pre, label=model, check_gid=not exp.startswith('ungrouped'))
        for (k, s), d in sorted(got.items()):
            assert (d.y_true.values == d.mof_id.map(LAB).values).all(), (model, k, s)
            assert np.allclose(d.log10_KH_true, d.mof_id.map(KH))
            out.append(pd.DataFrame(dict(model=model, split=k, seed=s, mof_id=d.mof_id, group_id=d.mof_id.map(GID).astype(int),
                                         y_true=d.y_true.astype(int), score=d.score, log10_KH=d.mof_id.map(KH))))
    if not out:
        print(f'[skip] {name}: no finished run'); return pd.DataFrame()
    T = pd.concat(out, ignore_index=True)
    assert T.notna().all().all()
    T.to_csv(H / name, index=False, float_format='%.8g')
    g = T.groupby(['model', 'split', 'seed'])
    s = pd.DataFrame(dict(n_rows=T.groupby('model').size(), n_runs=g.size().groupby('model').size(),
                          n_structures_per_run=g.size().groupby('model').mean(),
                          n_materials_per_split=g.apply(lambda x: x[['group_id', 'y_true']].drop_duplicates().shape[0]).groupby('model').mean()))
    s = s.reset_index(); s.insert(0, 'file', name)
    return s


S = pd.concat([build(GROUP_MODELS, 'predictions_group_cv.csv'), build(UNG_MODELS, 'predictions_ungrouped.csv'),
               build(CC, 'predictions_charge_control.csv')])
S.to_csv(H / 'predictions_inventory.csv', index=False)
print(S.to_string(index=False))
