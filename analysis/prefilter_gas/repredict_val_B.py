#!/usr/bin/env python3
"""R50 (stage B copy of results_revision_v3/prefilter_gas/repredict_val.py): val (and test, for the sanity check)
predictions of the stage B CMoNet (GCCA) regression runs (stageB/runs/group/best_gcca_f<k>_s<seed>) with the stored best.pt
(no training). stageA_regression/code/train_reg_A.py saves no val predictions (only test_predictions.csv), so they are
re-predicted here. Changes only: output = predicted log10 K_H (the regression head, n_classes 1, squeeze) instead of the
softmax probability; device is forced to CPU (CUDA_VISIBLE_DEVICES="" is also set by run_all_B.sh; 4 torch threads);
runs without results.json are skipped; output folder $STAGEB_OUT/prefilter_gas/val_predictions.
Inputs = the run's config.json (stage B graphs / grids / norm stats / split / group / label files), num_workers 0, no AMP.
Usage: repredict_val_B.py <run_dir> [...]
Outputs -> val_predictions/<run>_{val,test}.csv (structure level: mof_id, group_id, y_true, log10_KH_pred)"""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import json, os, sys
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import pandas as pd, torch

CODE = legacy('revision/code')
sys.path.insert(0, str(CODE)); sys.path.insert(0, str(legacy('revision/stageB/analysis_gcca')))
from configs.config import config_from_dict   # noqa: E402
from data.dataset import create_dataloaders   # noqa: E402
from models.model import GraphElectrostaticModel   # noqa: E402
from train import model_inputs   # noqa: E402
from common_B import out_dir, done   # noqa: E402

torch.set_num_threads(4)
OUT = out_dir('prefilter_gas/val_predictions')
dev = 'cpu'
for rd in map(Path, sys.argv[1:]):
    if not done(rd):
        print('[skip] not finished:', rd.name, flush=True); continue
    c = OUT / f'{rd.name}_test.csv'   # cache valid only if newer than best.pt (a retrained run keeps the run name)
    if c.exists() and c.stat().st_mtime > (rd / 'best.pt').stat().st_mtime and (OUT / f'{rd.name}_val.csv').exists():
        continue
    cfg = config_from_dict({**json.loads((rd / 'config.json').read_text()), 'num_workers': 0, 'pin_memory': False})
    assert cfg.n_classes == 1, rd
    _, val, test = create_dataloaders(cfg)
    model = GraphElectrostaticModel(cfg); model.load_state_dict(torch.load(rd / 'best.pt', map_location='cpu'))
    model.to(dev).eval()
    for tag, ld in (('val', val), ('test', test)):
        rows = []
        with torch.no_grad():
            for b in ld:
                p = model(**model_inputs(b, dev)).float().squeeze(-1).cpu().numpy()
                rows.append(pd.DataFrame(dict(mof_id=b['mof_id'], group_id=b['group_id'].numpy(), y_true=b['label'].numpy(), log10_KH_pred=p)))
        pd.concat(rows).to_csv(OUT / f'{rd.name}_{tag}.csv', index=False)
    print(rd.name, 'done', flush=True)
