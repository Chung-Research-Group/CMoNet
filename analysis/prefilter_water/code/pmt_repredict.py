#!/usr/bin/env python3
"""Instruction 36 (R76): val (and test, for the check) predictions of the stage B PMTransformer regression runs from the
stored best_weights.ckpt (stageB/runs/pmt/<run>/, verified at slim time), no training. Loading, config, normaliser and
decoding as stageB/code/pmt_reg_B.py test_predict() (copied below; that file is imported, not modified); the only change
is the data split (Datamodule 'fit' -> val_dataloader for val, 'test' for test).
  pmt_repredict.py RUN_NAME FOLD SEED  -> r76/val_predictions/<run>_{val,test}.csv"""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import copy, json, sys
from pathlib import Path
import pandas as pd, torch
SB = legacy('revision/stageB')
sys.path.insert(0, str(SB / 'code'))
import pmt_reg_B as P                                     # noqa: E402  (sets the R05 trainer path)
import pytorch_lightning as pl
from moftransformer.config import config as _default_config
from moftransformer.datamodules.datamodule import Datamodule
from moftransformer.modules.module import Module
from moftransformer.modules.module_utils import set_task, Normalizer
from moftransformer.utils.validation import get_valid_config
run, k, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
O = legacy('revision/stageB_final_gcca/instr36') / 'r76'; tmp = O / 'pmt_tmp' / run; tmp.mkdir(parents=True, exist_ok=True)
rd = SB / 'runs/pmt' / run; nrm = json.loads((rd / 'target_norm.json').read_text())
groups = pd.read_csv(legacy('revision/stageB_input/grouping_cn/groups_2676/split_assignment_new.csv'))
gid = dict(zip(groups.iloc[:, 0], groups.group_id)) if 'group_id' in groups else None
for part in ('val', 'test'):
    cfg = copy.deepcopy(_default_config())
    cfg.update({"root_dataset": str(SB / f'data/pmt/fold{k}'), "downstream": 'log10kh', "load_path": str(rd / 'best_weights.ckpt'),
                "loss_names": {"classification": 0, "regression": 1}, "n_targets": 1, "mean": nrm['mean'], "std": nrm['std'],
                "num_workers": 8, "devices": 1, "num_nodes": 1, "test_only": True, "visualize": False,
                "split": "test", "log_dir": str(tmp), "seed": seed})
    cfg = get_valid_config(cfg); pl.seed_everything(seed)
    model = Module(cfg); model.eval(); dm = Datamodule(cfg); set_task(model)
    if part == 'val':
        dm.setup('fit'); loader = dm.val_dataloader()
    else:
        dm.setup('test'); loader = dm.test_dataloader()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); model = model.to(dev); norm = Normalizer(nrm['mean'], nrm['std'], dev)
    ids, pred = [], []
    with torch.no_grad():
        for b in loader:
            b = {kk: (v.to(dev) if torch.is_tensor(v) else [x.to(dev) for x in v] if isinstance(v, (list, tuple)) and v and torch.is_tensor(v[0]) else v)
                 for kk, v in b.items()}
            inf = model.infer(b)
            pred += norm.decode(model.regression_head(inf['cls_feats']).squeeze(-1).float()).cpu().tolist(); ids += list(inf['cif_id'])
    pd.DataFrame(dict(mof_id=ids, log10_KH_pred=pred)).to_csv(O / 'val_predictions' / f'{run}_{part}_raw.csv', index=False)
    print(run, part, len(ids), flush=True)
t = pd.read_csv(O / 'val_predictions' / f'{run}_test_raw.csv').set_index('mof_id'); s = pd.read_csv(rd / 'test_predictions.csv').set_index('mof_id')
assert set(t.index) == set(s.index)
print(run, 'test max|diff| vs stored', float((t.log10_KH_pred - s.log10_KH_pred.loc[t.index]).abs().max()), flush=True)
