#!/usr/bin/env python3
"""Validation (and test) predictions of the 15 CMoNet (GCCA) runs from their saved weights (no training), for prefilter.py.

The training script saves only the test predictions, so the validation sets are predicted again here with best.pt and
config.json of each run (CPU, no mixed precision). Needs the model inputs of the GitHub release (bash download_data.sh
--only inputs). Usage: python repredict_val.py [run folders] (default: results/runs/regression/group/best_gcca_f*_s*)
Outputs: analysis/screening/prefilter_gas/val_predictions/<run>_{val,test}.csv (mof_id, group_id, y_true, log10_KH_pred)
"""
import json
import os
import sys
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
import pandas as pd  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import ROOT, RUNS, done, out_dir  # noqa: E402

sys.path.insert(0, str(ROOT / 'cmonet'))
from configs.config import config_from_dict  # noqa: E402
from data.dataset import create_dataloaders  # noqa: E402
from models.model import GraphElectrostaticModel  # noqa: E402
from engine import model_inputs  # noqa: E402

torch.set_num_threads(4)
OUT = out_dir('screening/prefilter_gas/val_predictions')
os.chdir(ROOT)                                    # paths in config.json are relative to the repository
runs = [Path(r) for r in sys.argv[1:]] or sorted((RUNS / 'group').glob('best_gcca_f?_s??'))
for rd in runs:
    assert done(rd), rd
    cfg = config_from_dict({**json.loads((rd / 'config.json').read_text()), 'num_workers': 0, 'pin_memory': False})
    assert cfg.n_classes == 1, rd
    _, val, test = create_dataloaders(cfg)
    model = GraphElectrostaticModel(cfg)
    model.load_state_dict(torch.load(rd / 'best.pt', map_location='cpu'))
    model.eval()
    for tag, ld in (('val', val), ('test', test)):
        rows = []
        with torch.no_grad():
            for b in ld:
                p = model(**model_inputs(b, 'cpu')).float().squeeze(-1).cpu().numpy()
                rows.append(pd.DataFrame(dict(mof_id=b['mof_id'], group_id=b['group_id'].numpy(), y_true=b['label'].numpy(),
                                              log10_KH_pred=p)))
        pd.concat(rows).to_csv(OUT / f'{rd.name}_{tag}.csv', index=False)
    print(rd.name, 'done', flush=True)
