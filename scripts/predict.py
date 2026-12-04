#!/usr/bin/env python3
"""Predict log10 K_H of water with the trained CMoNet (GCCA) models.

Inputs are the graph (.npz) and grid (.npz) files made by cmonet/features/generate_graphs.py and
cmonet/features/generate_grids_fixed05.py. Each of the 15 trained models (5 splits x 3 seeds) standardizes the grid
with the statistics of its own training set, as in training. The output lists the prediction of every model, their
mean and standard deviation, and the class from the mean (hydrophilic when the predicted log10 K_H >= -3).

Example:
    export CMONET_ROOT=$(pwd)
    python scripts/predict.py --graph_dir examples/graphs --grid_dir examples/grids --out examples/predictions.csv
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(os.environ.get('CMONET_ROOT') or next(p for p in Path(__file__).resolve().parents
                                                   if (p / '.cmonet_root').exists()))
sys.path.insert(0, str(ROOT / 'cmonet'))
from configs.config import Config, fields  # noqa: E402
from data.dataset import GraphElectrostaticDataset, collate_graph_electrostatic  # noqa: E402
from models.model import GraphElectrostaticModel  # noqa: E402

THRESHOLD = -3.0
DEFAULT_RUNS = 'results/runs/regression/group/best_gcca_f*_s*'


def model_inputs(batch, device):
    kw = dict(atom_fea=batch['atom_fea'].to(device), charges=batch['charges'].to(device),
              nbr_fea=batch['nbr_fea'].to(device), nbr_fea_idx=batch['nbr_fea_idx'].to(device),
              crystal_atom_idx=batch['crystal_atom_idx'].to(device), volume=batch['volume'].to(device),
              grid=None, token_mask=None)
    if 'grid' in batch:
        kw['grid'] = batch['grid'].to(device)
        kw['token_mask'] = batch['token_mask'].to(device)
    return kw


def load_config(run_dir):
    with open(os.path.join(run_dir, 'config.json'), encoding='utf-8') as f:
        raw = json.load(f)
    names = {f.name for f in fields(Config)}
    return Config(**{k: v for k, v in raw.items() if k in names})


def predict_run(run_dir, ids, graph_dir, grid_dir, device, batch_size):
    config = load_config(run_dir)
    weights = os.path.join(run_dir, 'best.pt')
    if not os.path.exists(weights):
        raise FileNotFoundError(f'{weights} (unpack the weights bundle first, see download_data.sh)')
    with open(ROOT / config.norm_stats_file, encoding='utf-8') as f:
        stats = json.load(f)
    labels = {i: {'label': 0} for i in ids}          # placeholder; not used for prediction
    ds = GraphElectrostaticDataset(ids, labels, graph_dir, grid_dir, use_grid=config.use_grid,
                                   grid_format=config.grid_format, norm_stats=stats,
                                   patch_size=config.patch_size)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_graph_electrostatic)
    model = GraphElectrostaticModel(config).to(device)
    model.load_state_dict(torch.load(weights, map_location=device))
    model.eval()
    out_ids, preds = [], []
    with torch.no_grad():
        for batch in dl:
            out = model(**model_inputs(batch, device)).float().squeeze(-1)
            preds.extend(out.cpu().numpy().tolist())
            out_ids.extend(batch['mof_id'])
    return dict(zip(out_ids, preds))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--graph_dir', required=True)
    p.add_argument('--grid_dir', required=True)
    p.add_argument('--out', required=True, help='output csv')
    p.add_argument('--runs', default=DEFAULT_RUNS, help='glob of trained run folders (config.json + best.pt)')
    p.add_argument('--ids', nargs='*', default=None, help='structure ids (default: every graph in --graph_dir)')
    p.add_argument('--batch_size', type=int, default=8)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = p.parse_args()

    ids = a.ids or sorted(Path(f).stem for f in glob.glob(os.path.join(a.graph_dir, '*.npz')))
    missing = [i for i in ids if not os.path.exists(os.path.join(a.grid_dir, f'{i}.npz'))]
    if missing:
        sys.exit(f'grid file missing for {len(missing)} structures, e.g. {missing[:3]}')
    runs = sorted(glob.glob(str(ROOT / a.runs)))
    if not runs:
        sys.exit(f'no run folders match {ROOT / a.runs}')
    device = torch.device(a.device)

    table = pd.DataFrame(index=ids)
    for r in runs:
        name = os.path.basename(r)
        table[name] = pd.Series(predict_run(r, ids, a.graph_dir, a.grid_dir, device, a.batch_size))
        print(f'{name}: done')
    cols = list(table.columns)
    table['log10_KH_pred_mean'] = table[cols].mean(axis=1)
    table['log10_KH_pred_std'] = table[cols].std(axis=1, ddof=1)
    table['class'] = np.where(table['log10_KH_pred_mean'] >= THRESHOLD, 'hydrophilic', 'hydrophobic')
    table.index.name = 'id'
    table.to_csv(a.out)
    print(f'{len(ids)} structures, {len(cols)} models -> {a.out}')


if __name__ == '__main__':
    main()
