#!/usr/bin/env python3
"""Train CMoNet on log10 K_H of water and evaluate it on the test set of the split.

Defaults are the final CMoNet of the paper: GCCA pooling, hyperparameters of split 1
(configs/regression/params_runs/group/best_gcca_fold0.json), up to 300 epochs with patience 30, epoch chosen by the
material-level validation ROC-AUC. Outputs in <result_dir>/<run_name>/: best.pt, config.json, norm_stats.json,
history.json, results.json, test_predictions.csv.

Example:
    python scripts/train.py --run_name example --label_file examples/labels_regression.csv \
        --split_file data/split/split.json --group_file data/split/split_assignment.csv
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'cmonet'))
import engine as E  # noqa: E402
import torch  # noqa: E402


def main():
    """Train one run and evaluate it on the test set of the split."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run_name', required=True)
    p.add_argument('--result_dir', default='results/train')
    E.add_data_args(p)
    p.add_argument('--params_json', default=str(E.PAPER_PARAMS),
                   help='best_params.json from tune.py (default: the paper hyperparameters of split 1)')
    p.add_argument('--max_epochs', type=int, default=None, help='default 300')
    p.add_argument('--patience', type=int, default=None, help='default 30')
    p.add_argument('--batch_size', type=int, default=None, help='overrides the value in --params_json')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--select_by', default='auc', choices=['auc', 'mae'],
                   help='epoch selection: material-level validation ROC-AUC (paper) or MAE')
    a = p.parse_args()

    out = os.path.join(a.result_dir, a.run_name)
    os.makedirs(out, exist_ok=True)
    target, groups, split = E.prepare_data(a)

    config = E.apply_params(E.new_config(a), a.params_json)
    if a.batch_size:
        config.batch_size = a.batch_size
    config.random_seed = a.seed
    stats = None
    if config.use_grid:
        if a.norm_stats_file:
            stats = json.load(open(a.norm_stats_file, encoding='utf-8'))
            E.check_norm_stats(stats, split['train'], split['val'] + split['test'])
            config.norm_stats_file = os.path.abspath(a.norm_stats_file)
        else:
            config.norm_stats_file = os.path.abspath(os.path.join(out, 'norm_stats.json'))
            stats = E.compute_norm_stats(split['train'], a.grid_dir, config.norm_stats_file)
            print(f'grid statistics of the training structures -> {config.norm_stats_file}')
    E.save_config(config, os.path.join(out, 'config.json'))

    E.set_seed(a.seed)
    device = torch.device(a.device)
    model, best, hist = E.train_model(config, target, groups, split, stats, device, a.threshold, out, a.select_by)
    json.dump(hist, open(os.path.join(out, 'history.json'), 'w'), indent=2)

    res = dict(run_name=a.run_name, seed=a.seed, best_val_score=best, select_by=a.select_by, threshold=a.threshold,
               n_params=sum(q.numel() for q in model.parameters() if q.requires_grad))
    if split['test']:
        loader = E.make_loader(split['test'], target, groups, config, stats, False, a.threshold)
        m, d = E.evaluate(E.predict_loader(model, loader, device), target, a.threshold)
        d[['id', 'group_id', 'y_true', 'log10_KH_true', 'log10_KH_pred']].to_csv(
            os.path.join(out, 'test_predictions.csv'), index=False)
        res.update(m)
        for k in ('mae', 'rmse', 'r2', 'spearman', 'auc', 'accuracy', 'mcc'):
            if f'{k}_material' in m:
                print(f'test {k:9s} material {m[k + "_material"]:.4f}   structure {m[k + "_structure"]:.4f}')
    json.dump(res, open(os.path.join(out, 'results.json'), 'w'), indent=2)
    print(f'saved to {out}')


if __name__ == '__main__':
    main()
