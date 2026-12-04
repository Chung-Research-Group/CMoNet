"""CMoNet (Mean, v2) inference time per structure from precomputed graph + grid (.npz), batch size 1, no training.
Model: revision/R03_R09_R54_grid/runs_v2/best_none_f0_s22 (config.json + best.pt; fold-0 norm stats).
Per structure: load (npz read, normalise, patchify, collate) and forward (softmax prob), timed separately;
5 repeats, median reported. Usage: time_infer.py cpu|cuda   (cpu: torch threads 1)"""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import json, statistics, sys, time
from pathlib import Path
import pandas as pd
import torch
REV = legacy('revision')
sys.path.insert(0, str(REV / 'code'))
from configs.config import config_from_dict                      # noqa: E402
from data.dataset import (GraphElectrostaticDataset, collate_graph_electrostatic, load_groups, load_labels,
                          load_norm_stats, load_split)           # noqa: E402
from models.model import GraphElectrostaticModel                 # noqa: E402
from train import model_inputs                                   # noqa: E402
dev = sys.argv[1]
if dev == 'cpu':
    torch.set_num_threads(1)
RD = REV / 'R03_R09_R54_grid/runs_v2/best_none_f0_s22'
cfg = config_from_dict({**json.loads((RD / 'config.json').read_text()), 'num_workers': 0, 'pin_memory': False})
sp = load_split(cfg.split_file)
ns = load_norm_stats(cfg.norm_stats_file, sp.train_ids, sp.val_ids, sp.test_ids)
S = pd.read_csv('sample_30.csv')
ds = GraphElectrostaticDataset(list(S.mof_id), load_labels(cfg.label_file), cfg.graph_dir, cfg.grid_dir,
                               load_groups(cfg.group_file), use_grid=True, grid_format=cfg.grid_format,
                               norm_stats=ns, patch_size=cfg.patch_size)
model = GraphElectrostaticModel(cfg); model.load_state_dict(torch.load(RD / 'best.pt', map_location='cpu'))
model.to(dev).eval()
def sync():
    if dev == 'cuda':
        torch.cuda.synchronize()
rows = []
with torch.no_grad():
    for rep in range(6):                       # rep 0 = warm-up
        for i, m in enumerate(S.mof_id):
            t = time.perf_counter(); b = collate_graph_electrostatic([ds[i]]); tl = time.perf_counter() - t
            t = time.perf_counter(); kw = model_inputs(b, dev)
            p = torch.softmax(model(**kw), 1)[:, 1].cpu().item(); sync(); tf = time.perf_counter() - t
            if rep:
                rows.append(dict(mof_id=m, rep=rep, load_s=tl, forward_s=tf, prob=p))
R = pd.DataFrame(rows)
O = R.groupby('mof_id', sort=False).agg(load_s=('load_s', 'median'), forward_s=('forward_s', 'median'),
                                        prob=('prob', 'first')).reset_index()
O = S[['mof_id', 'n_atoms', 'n_points', 'n_accessible']].merge(O, on='mof_id'); O['device'] = dev
O['total_s'] = O.load_s + O.forward_s
O.to_csv(f'time_infer_{dev}.csv', index=False); print(O.round(4).to_string(index=False))
