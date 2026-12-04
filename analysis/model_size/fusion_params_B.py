#!/usr/bin/env python3
"""Instruction 28 steps 1 and 3: (a) which model variants use the graph-grid fusion module (models/model.py: the fusion
module (_fuse_grid: 'none' = Mean, 'gate', 'gcca') acts only when use_graph AND use_grid; otherwise the fusion_type flag is
inert), read from each run's config.json; (b) trainable parameter counts (results.json n_params, per split; all seeds of a
split share the hyperparameters) of every CMoNet variant and benchmark."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import glob, json, sys
from pathlib import Path
sys.path.insert(0, str(legacy('revision/stageB/analysis_gcca')))
from common_B import RUNS, FOLDS, out_dir   # noqa: E402
import pandas as pd   # noqa: E402
O = out_dir('model_size')
V = [('CMoNet (GCCA)', 'group', 'best_gcca'), ('CMoNet (Mean)', 'group', 'best_none'), ('CMoNet (Gate)', 'group', 'best_gate'),
     ('w/o volume (GCCA)', 'group', 'abl_novol_gcca'), ('w/o volume (Mean)', 'group', 'abl_novol_mean'),
     ('w/o charge (GCCA)', 'group', 'abl_nochg_gcca'), ('w/o charge (Mean)', 'group', 'abl_nochg_mean'),
     ('w/o grid', 'group', 'abl_nogrid'), ('Graph only', 'group', 'abl_graphonly'), ('Graph only w/o charge', 'group', 'abl_graphonly_nochg'),
     ('w/o graph', 'group', 'abl_nograph'), ('Grid only', 'group', 'abl_gridonly'),
     ('CGCNN', 'cgcnn', 'cgcnn'), ('MOFormer', 'moformer', 'moformer'), ('PMTransformer', 'pmt', 'pmt')]
F, P = [], []
for lab, e, pre in V:
    cf = sorted(glob.glob(str(RUNS / e / f'{pre}_f?_s??/config.json')))
    if pre.startswith(('best_', 'abl_')):
        if cf:
            c = json.load(open(cf[0])); g, gr = bool(c.get('use_graph', True)), bool(c['use_grid'])
            F.append(dict(model=lab, run_prefix=pre, graph=g, grid=gr, volume=bool(c.get('use_volume', True)), charge=bool(c['use_charge_embedding']),
                          fusion_flag=c['fusion_type'], fusion_module_used=g and gr,
                          fusion_used={'none': 'Mean', 'gate': 'Gate', 'gcca': 'GCCA'}[c['fusion_type']] if g and gr else '없음 (graph와 grid 중 하나만 있음)'))
        else:
            F.append(dict(model=lab, run_prefix=pre, fusion_used='계산 불가 (run 없음)'))
    r = {'model': lab}
    for k in FOLDS:
        v = sorted({json.load(open(f)).get('n_params') for f in glob.glob(str(RUNS / e / f'{pre}_f{k}_s??/results.json'))} - {None})
        r[f'split{k + 1}'] = (v[0] if len(v) == 1 else '/'.join(map(str, v))) if v else '계산 불가 (n_params 없음)'
    nums = [x for k in FOLDS for x in ([r[f'split{k + 1}']] if isinstance(r[f'split{k + 1}'], int) else [])]
    r['min'], r['max'] = (min(nums), max(nums)) if nums else ('', '')
    P.append(r)
pd.DataFrame(F).to_csv(O / 'fusion_usage.csv', index=False); pd.DataFrame(P).to_csv(O / 'param_counts.csv', index=False)
print(pd.DataFrame(F).to_string()); print(pd.DataFrame(P).to_string())
