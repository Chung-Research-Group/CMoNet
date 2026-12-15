#!/usr/bin/env python3
"""Hyperparameter search for CMoNet (Optuna, TPE sampler with seed 42).

Search space, objective and training settings of the paper (paper/training/tune_paper.py): each trial trains
up to --max_epochs (default 100) with patience --patience (default 10) and is scored by the best material-level
validation metric of --select_by (as in train.py; the paper: ROC-AUC with --threshold -3). The test set is not used.
Outputs in --output: best_params.json (input of train.py --params_json),
all_trials.csv, norm_stats.json.

Example:
    python scripts/tune.py --output results/tune --n_trials 100 --label_file examples/labels_regression.csv --threshold -3 \
        --split_file data/split/split.json --group_file data/split/split_assignment.csv
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'cmonet'))
import engine as E  # noqa: E402
import optuna  # noqa: E402
import torch  # noqa: E402

SEARCH_SPACE = {                                   # as in paper/training/tune_paper.py
    'lr': (('float', 3e-5, 1e-3), None),
    'weight_decay': (('float', 1e-4, 1.0), None),
    'batch_size': ([32, 64, 128, 256], None),
    'dropout': ([0.10, 0.15, 0.20, 0.30], None),
    'embed_dim': ([128, 256], None),
    'fusion_hidden_dim': ([128, 256], None),
    'atom_fea_len': ([64, 128, 256], 'graph'),
    'n_conv': ([3, 4, 5], 'graph'),
    'graph_hidden_dim': ([128, 256, 512], 'graph'),
    'grid_hidden_dim': ([128, 256, 512], 'grid'),
    'n_attn_heads': ([2, 4, 8], 'gcca'),
}
FIXED_PARAMS = {'charge_embed_dim': 16}


def suggest(trial, config):
    """Draw the hyperparameters of one trial into config."""
    cond = {'graph': config.use_graph, 'grid': config.use_grid,
            'gcca': config.use_grid and config.use_graph and config.fusion_type == 'gcca'}
    chosen = {}
    for k, v in FIXED_PARAMS.items():
        setattr(config, k, v)
    for name, (spec, need) in SEARCH_SPACE.items():
        if need is not None and not cond[need]:
            continue
        if isinstance(spec, tuple):
            val = trial.suggest_float(name, spec[1], spec[2], log=True)
        else:
            choices = [c for c in spec if name != 'n_attn_heads' or config.grid_hidden_dim % c == 0]
            val = trial.suggest_categorical(name, choices)
        setattr(config, name, val)
        chosen[name] = val
    return chosen


def main():
    """Optuna study of the hyperparameters on one split."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--output', required=True)
    p.add_argument('--n_trials', type=int, default=100)
    p.add_argument('--max_epochs', type=int, default=100)
    p.add_argument('--patience', type=int, default=10)
    p.add_argument('--seed', type=int, default=42)
    E.add_data_args(p)
    a = p.parse_args()

    os.makedirs(a.output, exist_ok=True)
    task, target, groups, split = E.prepare_data(a)
    base = E.new_config(a, task)
    stats = None
    if base.use_grid:
        if a.norm_stats_file:
            stats = json.load(open(a.norm_stats_file, encoding='utf-8'))
            E.check_norm_stats(stats, split['train'], split['val'] + split['test'])
        else:
            stats = E.compute_norm_stats(split['train'], a.grid_dir, os.path.join(a.output, 'norm_stats.json'))
    device = torch.device(a.device)

    def objective(trial):
        """Best validation score of one trial."""
        config = E.new_config(a, task)
        params = suggest(trial, config)
        E.set_seed(a.seed)
        _, best, _ = E.train_model(config, target, groups, split, stats, device, task, log=lambda *x: None)
        print(f'trial {trial.number}: val score {best:.4f} {params}', flush=True)
        return best

    study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=a.n_trials)
    best = dict(best_params=study.best_params, fixed_params=FIXED_PARAMS, best_value=study.best_value,
                n_trials=a.n_trials, fusion_type=a.fusion_type, **task.to_dict(),
                split_file=os.path.abspath(a.split_file))
    json.dump(best, open(os.path.join(a.output, 'best_params.json'), 'w'), indent=2)
    study.trials_dataframe().to_csv(os.path.join(a.output, 'all_trials.csv'), index=False)
    print(f'best value {study.best_value:.4f}: {study.best_params}\nsaved to {a.output}')


if __name__ == '__main__':
    main()
