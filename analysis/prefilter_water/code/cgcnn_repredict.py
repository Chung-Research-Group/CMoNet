#!/usr/bin/env python3
"""Instruction 36 (R76): val (and test, for the check) predictions of the stage B CGCNN regression runs
(stageB/runs/cgcnn/cgcnn_f<k>_s<seed>) from the stored best.pt, no training. Data, split, model and decoding exactly as
stageB/code/cgcnn_reg_B.py run() (imported, not modified), args from the run's results.json. CPU.
Output r76/val_predictions/cgcnn_f<k>_s<seed>_{val,test}.csv (mof_id, group_id, y_true, log10_KH_pred)."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import json, os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.path.insert(0, str(legacy('revision/stageB/code')))
import cgcnn_reg_B as R
from torch.utils.data import DataLoader, Subset
torch.set_num_threads(8)
O = legacy('revision/stageB_final_gcca/instr36') / 'r76/val_predictions'
for rd in map(Path, sys.argv[1:]):
    import argparse; res = json.loads((rd / 'results.json').read_text()); a = argparse.Namespace()
    for k, v in res['args'].items():
        setattr(a, k, v)
    ds = R.T.CachedCIFData(a.data_root, a.graph_cache) if a.graph_cache else R.CIFData(a.data_root)
    id_list = [ds.id_prop_data[i][0] for i in range(len(ds))]; pos = {m: i for i, m in enumerate(id_list)}
    split = json.loads(Path(a.split_file).read_text()); groups = R.T.load_groups(a.group_file)
    s0 = ds[0][0]
    model = R.CrystalGraphConvNet(s0[0].shape[-1], s0[1].shape[-1], atom_fea_len=a.atom_fea_len, n_conv=a.n_conv,
                                  h_fea_len=a.h_fea_len, n_h=a.n_h, classification=False)
    model.load_state_dict(torch.load(rd / 'best.pt', map_location='cpu')); model.eval()
    mu, sd = res['target_mean'], res['target_sd']
    for part in ('val', 'test'):
        L = DataLoader(Subset(ds, [pos[m] for m in split[part]]), batch_size=64, shuffle=False, num_workers=4, collate_fn=R.collate_pool)
        ids, lab, pred = R.predict(model, L, torch.device('cpu'), mu, sd)
        pd.DataFrame(dict(mof_id=ids, group_id=[groups.get(m, m) for m in ids], y_true=lab, log10_KH_pred=pred)).to_csv(O / f'{rd.name}_{part}.csv', index=False)
    t = pd.read_csv(O / f'{rd.name}_test.csv').set_index('mof_id'); s = pd.read_csv(rd / 'test_predictions.csv').set_index('mof_id')
    print(rd.name, 'test max|diff| vs stored', float((t.log10_KH_pred - s.log10_KH_pred.loc[t.index]).abs().max()), flush=True)
