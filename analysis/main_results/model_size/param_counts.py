#!/usr/bin/env python3
"""Trainable parameters of every CMoNet variant and benchmark per split (results.json n_params; the three seeds of a
split share the hyperparameters). Output: analysis/main_results/model_size/param_counts.csv
"""
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import RUNS, FOLDS, out_dir   # noqa: E402
import pandas as pd   # noqa: E402
O = out_dir('main_results/model_size')
V = [('CMoNet (GCCA)', 'group', 'best_gcca'), ('CMoNet (Mean)', 'group', 'best_none'), ('CMoNet (Gate)', 'group', 'best_gate'),
     ('w/o volume (GCCA)', 'group', 'abl_novol_gcca'), ('w/o volume (Mean)', 'group', 'abl_novol_mean'),
     ('w/o charge (GCCA)', 'group', 'abl_nochg_gcca'), ('w/o charge (Mean)', 'group', 'abl_nochg_mean'),
     ('w/o grid', 'group', 'abl_nogrid'), ('Graph only', 'group', 'abl_graphonly'), ('Graph only w/o charge', 'group', 'abl_graphonly_nochg'),
     ('w/o graph', 'group', 'abl_nograph'), ('Grid only', 'group', 'abl_gridonly'),
     ('CGCNN', 'cgcnn', 'cgcnn'), ('MOFormer', 'moformer', 'moformer'), ('PMTransformer', 'pmt', 'pmt')]
P = []
for lab, e, pre in V:
    r = {'model': lab}
    for k in FOLDS:
        v = sorted({json.load(open(f)).get('n_params') for f in glob.glob(str(RUNS / e / f'{pre}_f{k}_s??/results.json'))} - {None})
        r[f'split{k + 1}'] = (v[0] if len(v) == 1 else '/'.join(map(str, v))) if v else 'not available (no n_params)'
    nums = [x for k in FOLDS for x in ([r[f'split{k + 1}']] if isinstance(r[f'split{k + 1}'], int) else [])]
    r['min'], r['max'] = (min(nums), max(nums)) if nums else ('', '')
    P.append(r)
pd.DataFrame(P).to_csv(O / 'param_counts.csv', index=False)
print(pd.DataFrame(P).to_string())
