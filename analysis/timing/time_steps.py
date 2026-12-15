#!/usr/bin/env python3
"""Table S21: wall time of the CMoNet steps per structure on one CPU core, for the 30 structures of raw/sample_30.csv.

  pacman    : PACMAN-charge (DDEC6) prediction, PACMANCharge.pmcharge.predict(cif, charge_type='DDEC6', digits=10,
              atom_type=True, neutral=True, keep_connect=True) on a copy of the CIF (the package reloads its model in
              every call, so this is the time of one command-line call); needs the PACMANCharge package
  graph     : crystal graph, cmonet/features/generate_graphs.py process_cif
  grid      : 0.5 A grid with the accessibility mask, cmonet/features/grid_builder.py build_one (not saved)
  inference : CMoNet (GCCA) of results/runs/regression/group/best_gcca_f0_s22, batch of one structure from the stored
              graph and grid (data/inputs/, from the GitHub release): load (read, standardise, patchify, collate) and
              forward pass; median of 5 repeats after one warm-up pass
Each step after one warm-up call on the first structure; torch and BLAS threads 1 (run it pinned to one core, e.g.
taskset -c 3). Usage: python time_steps.py <step> [cif_dir]   -> raw/time_<step>.csv
"""
import os

for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[v] = '1'
import contextlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'cmonet'))
sys.path.insert(0, str(ROOT / 'cmonet/features'))
S = pd.read_csv(HERE / 'raw/sample_30.csv')
step = sys.argv[1]
CIF = Path(sys.argv[2]) if len(sys.argv) > 2 else None
rows = []
if step == 'pacman':
    from PACMANCharge import pmcharge
    W = Path(tempfile.mkdtemp())

    def run(m):
        """One PACMAN call on a copy of the CIF of m; returns the time."""
        c = W / f'{m}.cif'
        shutil.copy(CIF / f'{m}.cif', c)
        t = time.perf_counter()
        with contextlib.redirect_stdout(io.StringIO()):
            pmcharge.predict(str(c), charge_type='DDEC6', digits=10, atom_type=True, neutral=True, keep_connect=True)
        return time.perf_counter() - t
    run(S.mof_id[0])
    rows = [dict(mof_id=m, pacman_s=run(m)) for m in S.mof_id]
elif step in ('graph', 'grid'):
    import generate_graphs as GG
    import grid_builder as GB
    ari = GG.AtomInitializer(str(ROOT / 'cmonet/features/atom_init.json'))
    gdf = GG.GaussianDistance(dmin=0, dmax=8, step=0.2)
    first = str(CIF / f'{S.mof_id[0]}.cif')
    GG.process_cif(first, ari, gdf) if step == 'graph' else GB.build_one(first, None)
    for m in S.mof_id:
        c = str(CIF / f'{m}.cif')
        t = time.perf_counter()
        if step == 'graph':
            GG.process_cif(c, ari, gdf)
            rows.append(dict(mof_id=m, graph_s=time.perf_counter() - t))
        else:
            _, _, st = GB.build_one(c, None)
            rows.append(dict(mof_id=m, n_points=st['n_points'], grid_s=time.perf_counter() - t, grid_mask_s=st['mask_seconds']))
elif step == 'inference':
    from configs.config import config_from_dict
    from data.dataset import GraphElectrostaticDataset, collate_graph_electrostatic, load_groups, load_labels, load_norm_stats, load_split
    from models.model import GraphElectrostaticModel
    os.chdir(ROOT)
    RD = ROOT / 'results/runs/regression/group/best_gcca_f0_s22'
    cfg = config_from_dict({**json.loads((RD / 'config.json').read_text()), 'num_workers': 0, 'pin_memory': False})
    sp = load_split(cfg.split_file)
    ns = load_norm_stats(cfg.norm_stats_file, sp.train_ids, sp.val_ids, sp.test_ids)
    ds = GraphElectrostaticDataset(list(S.mof_id), load_labels(cfg.label_file), cfg.graph_dir, cfg.grid_dir,
                                   load_groups(cfg.group_file), use_grid=True, norm_stats=ns, patch_size=cfg.patch_size)
    model = GraphElectrostaticModel(cfg)
    model.load_state_dict(torch.load(RD / 'best.pt', map_location='cpu'))
    model.eval()
    keys = ('atom_fea', 'charges', 'nbr_fea', 'nbr_fea_idx', 'crystal_atom_idx', 'volume', 'grid', 'token_mask')
    R = []
    with torch.no_grad():
        for rep in range(6):
            for i, m in enumerate(S.mof_id):
                t = time.perf_counter()
                b = collate_graph_electrostatic([ds[i]])
                tl = time.perf_counter() - t
                t = time.perf_counter()
                p = model(**{k: b.get(k) for k in keys}).float().squeeze().item()
                tf = time.perf_counter() - t
                if rep:
                    R.append(dict(mof_id=m, load_s=tl, forward_s=tf, log10_KH_pred=p))
    X = (pd.DataFrame(R).groupby('mof_id', sort=False)
         .agg(load_s=('load_s', 'median'), forward_s=('forward_s', 'median'), log10_KH_pred=('log10_KH_pred', 'first')).reset_index())
    X['infer_s'] = X.load_s + X.forward_s
    rows = X[['mof_id', 'load_s', 'forward_s', 'infer_s', 'log10_KH_pred']].to_dict('records')
else:
    sys.exit('step: pacman, graph, grid or inference')
pd.DataFrame(rows).to_csv(HERE / f'raw/time_{step}.csv', index=False)
print(pd.DataFrame(rows).to_string(index=False))
