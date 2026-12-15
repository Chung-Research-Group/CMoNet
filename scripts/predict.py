#!/usr/bin/env python3
"""Predict log10 K_H of water with trained CMoNet models.

By default the 15 final CMoNet (GCCA) models of the paper are used (results/runs/regression/group/best_gcca_f*_s*,
5 splits x 3 seeds); --model_dir takes run folders written by train.py instead. Each model standardizes the grid with
the statistics of its own training set. The output CSV has the prediction of every model, their mean
(log10_KH_pred_mean) and standard deviation, and the class from the mean (hydrophilic when >= --threshold).
With --label_file the predictions are evaluated (structure level; material level with --group_file).

Examples:
    python scripts/predict.py --graph_dir examples/graphs --grid_dir examples/grids --output examples/predictions.csv
    python scripts/predict.py --model_dir results/train/example --graph_dir data/graphs --grid_dir data/grids \
        --split_file data/split/split.json --subset test --label_file examples/labels_regression.csv \
        --output results/train/example/test_pred.csv
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'cmonet'))
import engine as E  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from data.dataset import load_split  # noqa: E402

DEFAULT_RUNS = 'results/runs/regression/group/best_gcca_f*_s*'


def main():
    """Predict with the given (or the 15 final) models and optionally evaluate."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--graph_dir', required=True)
    p.add_argument('--grid_dir', required=True)
    p.add_argument('--output', required=True, help='output CSV')
    p.add_argument('--model_dir', nargs='*', default=None,
                   help='run folders with config.json and best.pt (default: the 15 final CMoNet models)')
    p.add_argument('--ids', nargs='*', default=None, help='structure ids (default: every graph in --graph_dir)')
    p.add_argument('--split_file', default=None, help='predict one subset of this split.json')
    p.add_argument('--subset', default='test', choices=['train', 'val', 'test'])
    p.add_argument('--label_file', default=None, help='evaluate against these targets (as in train.py)')
    p.add_argument('--target_col', default=None)
    p.add_argument('--log10', action='store_true')
    p.add_argument('--group_file', default=None, help='split_assignment.csv for material-level metrics')
    p.add_argument('--threshold', type=float, default=E.THRESHOLD)
    p.add_argument('--batch_size', type=int, default=8)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = p.parse_args()

    if a.ids:
        ids = a.ids
    elif a.split_file:
        sp = load_split(a.split_file)
        ids = {'train': sp.train_ids, 'val': sp.val_ids, 'test': sp.test_ids}[a.subset]
    else:
        ids = sorted(Path(f).stem for f in glob.glob(os.path.join(a.graph_dir, '*.npz')))
    ids, drop = E.available(ids, a.graph_dir, a.grid_dir, True)
    if drop:
        print(f'{len(drop)} structures without a graph or grid file are skipped, e.g. {drop[:3]}')
    if not ids:
        sys.exit('no structure to predict')
    runs = a.model_dir or sorted(glob.glob(str(E.ROOT / DEFAULT_RUNS)))
    if not runs:
        sys.exit('no trained model found')
    device = torch.device(a.device)
    groups = E.read_groups(a.group_file, ids)

    table = pd.DataFrame(index=ids)
    for r in runs:
        model, config, stats = E.load_run(r, device)
        config.graph_dir, config.grid_dir = a.graph_dir, a.grid_dir
        config.batch_size, config.num_workers = a.batch_size, 0
        loader = E.make_loader(ids, {}, groups, config, stats, False, a.threshold)
        pr = E.predict_loader(model, loader, device)
        name = os.path.basename(os.path.normpath(r))
        table[name] = pd.Series(pr.log10_KH_pred.values, index=pr.id.values)
        print(f'{name}: done')
    cols = list(table.columns)
    table['log10_KH_pred_mean'] = table[cols].mean(axis=1)
    table['log10_KH_pred_std'] = table[cols].std(axis=1, ddof=1) if len(cols) > 1 else np.nan
    table['class'] = np.where(table['log10_KH_pred_mean'] >= a.threshold, 'hydrophilic', 'hydrophobic')
    table.index.name = 'id'
    os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
    table.to_csv(a.output)
    print(f'{len(ids)} structures, {len(cols)} models -> {a.output}')

    if a.label_file:
        target, _ = E.read_targets(a.label_file, a.target_col, a.log10)
        known = [m for m in ids if m in target]
        pr = pd.DataFrame(dict(id=known, group_id=[groups[m] for m in known],
                               log10_KH_pred=table.loc[known, 'log10_KH_pred_mean'].values))
        m, _ = E.evaluate(pr, target, a.threshold)
        out = os.path.splitext(a.output)[0] + '_metrics.json'
        json.dump(m, open(out, 'w'), indent=2)
        for k in ('mae', 'rmse', 'r2', 'spearman', 'auc', 'accuracy', 'mcc'):
            if f'{k}_structure' in m:
                print(f'{k:9s} structure {m[k + "_structure"]:.4f}' +
                      (f'   material {m[k + "_material"]:.4f}' if a.group_file else ''))
        print(f'metrics -> {out}')


if __name__ == '__main__':
    main()
