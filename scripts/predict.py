#!/usr/bin/env python3
"""Predict a property with trained CMoNet models and average them.

By default the 15 final CMoNet (GCCA) models of the paper are used (results/runs/regression/group/best_gcca_f*_s*,
5 splits x 3 seeds; log10 K_H of water, hydrophilic when >= -3); --model_dir takes run folders written by train.py
instead (all of one task, read from their task.json). Each model standardizes the grid with the statistics of its own
training set.
Regression output: the prediction of every model, their mean (<name>_pred_mean) and standard deviation
(<name>_pred_std), and, when the task has a threshold, the class of the mean.
Classification output: the predicted class of every model, the mean class probabilities (prob_<class>) and the class
of the highest mean probability (<name>_pred).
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
    p.add_argument('--threshold', type=float, default=None,
                   help='regression: class boundary of the mean prediction (default: that of the models)')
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
    tasks = [E.load_task(r).to_dict() for r in runs]
    if any({k: t[k] for k in ('task', 'classes')} != {k: tasks[0][k] for k in ('task', 'classes')} for t in tasks):
        sys.exit('the models have different tasks or classes (task.json)')
    task = E.Task.from_dict(tasks[0])
    if a.threshold is not None and task.kind == 'regression':
        task = E.Task('regression', task.name, a.threshold, None, None, task.target_mean, task.target_std)
    device = torch.device(a.device)
    groups = E.read_groups(a.group_file, ids)

    n = task.name
    per_model, probs = pd.DataFrame(index=ids), []
    for r in runs:
        model, config, stats, _ = E.load_run(r, device)
        config.graph_dir, config.grid_dir = a.graph_dir, a.grid_dir
        config.batch_size, config.num_workers = a.batch_size, 0
        loader = E.make_loader(ids, {}, groups, config, stats, False, task)
        pr = E.predict_loader(model, loader, device, task).set_index('id').loc[ids]
        name = os.path.basename(os.path.normpath(r))
        if task.kind == 'classification':
            P = pr[[f'prob_{k}' for k in range(task.n_out)]].values
            probs.append(P)
            per_model[name] = [task.classes[k] for k in P.argmax(axis=1)]
        else:
            per_model[name] = pr['pred'].values
        print(f'{name}: done')
    cols = list(per_model.columns)
    table = per_model.copy()
    if task.kind == 'classification':
        P = np.mean(probs, axis=0)
        for k, c in enumerate(task.classes):
            table[f'prob_{c}'] = P[:, k]
        table[f'{n}_pred'] = [task.classes[k] for k in P.argmax(axis=1)]
    else:
        table[f'{n}_pred_mean'] = table[cols].mean(axis=1)
        table[f'{n}_pred_std'] = table[cols].std(axis=1, ddof=1) if len(cols) > 1 else np.nan
        if task.threshold is not None:
            table['class'] = np.where(table[f'{n}_pred_mean'] >= task.threshold, task.classes[1], task.classes[0])
    table.index.name = 'id'
    os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
    table.to_csv(a.output)
    print(f'{len(ids)} structures, {len(cols)} models -> {a.output}')

    if a.label_file:
        target, _, _ = E.read_targets(a.label_file, a.target_col, a.log10, task.kind,
                                      task.threshold if task.kind == 'classification' else None, task.classes)
        known = [m for m in ids if m in target]
        pr = pd.DataFrame(dict(id=known, group_id=[groups[m] for m in known]))
        if task.kind == 'classification':
            for k, c in enumerate(task.classes):
                pr[f'prob_{k}'] = table.loc[known, f'prob_{c}'].values
        else:
            pr['pred'] = table.loc[known, f'{n}_pred_mean'].values
        m, _ = E.evaluate(pr, target, task)
        out = os.path.splitext(a.output)[0] + '_metrics.json'
        json.dump(m, open(out, 'w'), indent=2)
        for k in ('mae', 'rmse', 'r2', 'spearman', 'auc', 'accuracy', 'f1_macro', 'mcc'):
            if f'{k}_structure' in m:
                print(f'{k:9s} structure {m[k + "_structure"]:.4f}' +
                      (f'   material {m[k + "_material"]:.4f}' if a.group_file else ''))
        print(f'metrics -> {out}')


if __name__ == '__main__':
    main()
