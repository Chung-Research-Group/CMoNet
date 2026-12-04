"""Instruction 31 item 5 (Table S19, stage B): per-structure wall time on 1 CPU core (taskset, torch/BLAS threads 1)
for the 30 structures of results_revision/R31_cost/sample_30.csv (the R31 / Table S19 sample).
  grid : revision/code/features/generate_grids_fixed05.py build_one (0.5 A fixed grid + 1.4 A probe mask, not saved;
         the generator of the stage B grids), CIF = MEFNet_package/data/cifs; once per structure after a warm-up.
  infer: CMoNet (GCCA) stage B regression run stageB/runs/group/best_gcca_f0_s22 (config.json + best.pt, fold-0 norm
         stats), batch 1, from the stored graph (.npz) + grid (.npz): load (npz read, normalise, patchify, collate) and
         forward (predicted log10 K_H); 5 repeats after one warm-up pass, median.
Usage: time_stageB.py grid|infer"""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import os
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[v] = '1'
import json, sys, time
from pathlib import Path
import pandas as pd
import torch
torch.set_num_threads(1)
ROOT = legacy(''); REV = ROOT / 'revision'
O = legacy('revision/stageB_final_gcca/instr31') / '5_timing'
S = pd.read_csv(REV / 'results_revision/R31_cost/sample_30.csv')
mode = sys.argv[1]
if mode == 'grid':
    sys.path.insert(0, str(REV / 'code/features'))
    import generate_grids_fixed05 as GF   # noqa: E402
    CIF = ROOT / 'MEFNet_package/data/cifs'
    GF.build_one(str(CIF / f'{S.mof_id[0]}.cif'), None)
    rows = []
    for m in S.mof_id:
        t = time.perf_counter(); _, _, st = GF.build_one(str(CIF / f'{m}.cif'), None); tr = time.perf_counter() - t
        rows.append(dict(mof_id=m, n_atoms=st['n_atoms'], n_points=st['n_points'], grid_s=tr, grid_mask_s=st['mask_seconds']))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(O / 'time_grid_cpu1.csv', index=False)
else:
    sys.path.insert(0, str(REV / 'code'))
    from configs.config import config_from_dict   # noqa: E402
    from data.dataset import (GraphElectrostaticDataset, collate_graph_electrostatic, load_groups, load_labels,
                              load_norm_stats, load_split)   # noqa: E402
    from models.model import GraphElectrostaticModel   # noqa: E402
    sys.path.insert(0, str(REV / 'stageA_regression/code'))
    RD = REV / 'stageB/runs/group/best_gcca_f0_s22'
    cfg = config_from_dict({**json.loads((RD / 'config.json').read_text()), 'num_workers': 0, 'pin_memory': False})
    assert cfg.fusion_type == 'gcca' and cfg.n_classes == 1
    sp = load_split(cfg.split_file); ns = load_norm_stats(cfg.norm_stats_file, sp.train_ids, sp.val_ids, sp.test_ids)
    ds = GraphElectrostaticDataset(list(S.mof_id), load_labels(cfg.label_file), cfg.graph_dir, cfg.grid_dir,
                                   load_groups(cfg.group_file), use_grid=True, grid_format=cfg.grid_format,
                                   norm_stats=ns, patch_size=cfg.patch_size)
    model = GraphElectrostaticModel(cfg); model.load_state_dict(torch.load(RD / 'best.pt', map_location='cpu')); model.eval()

    def inputs(b):
        return dict(atom_fea=b['atom_fea'], charges=b['charges'], nbr_fea=b['nbr_fea'], nbr_fea_idx=b['nbr_fea_idx'],
                    crystal_atom_idx=b['crystal_atom_idx'], volume=b['volume'], grid=b.get('grid'), token_mask=b.get('token_mask'))
    rows = []
    with torch.no_grad():
        for rep in range(6):
            for i, m in enumerate(S.mof_id):
                t = time.perf_counter(); b = collate_graph_electrostatic([ds[i]]); tl = time.perf_counter() - t
                t = time.perf_counter(); p = model(**inputs(b)).float().squeeze().item(); tf = time.perf_counter() - t
                if rep:
                    rows.append(dict(mof_id=m, rep=rep, load_s=tl, forward_s=tf, log10_KH_pred=p))
    R = pd.DataFrame(rows)
    X = R.groupby('mof_id', sort=False).agg(load_s=('load_s', 'median'), forward_s=('forward_s', 'median'),
                                            log10_KH_pred=('log10_KH_pred', 'first')).reset_index()
    X['infer_s'] = X.load_s + X.forward_s
    tp = pd.read_csv(RD / 'test_predictions.csv').set_index('mof_id').log10_KH_pred
    X['stored_test_pred'] = X.mof_id.map(tp)   # sanity: equal where the structure is in fold-0 test
    X.to_csv(O / 'time_infer_gcca_cpu1.csv', index=False); print(X.round(5).to_string(index=False))
