"""Optuna hyperparameter search for MEFNet classification (material-level val AUC).
Package copy of the cv5_nested tuning script (itself a copy of PI_package tune_hyperparams_v2.py).
Search space, sampler, objective and training loop are unchanged. Cleanup (CHANGES_code_cleanup.md): the cross-attention fusion is
named 'gcca'; the unused Lennard-Jones channel and the extra scalar-target option (never active in the paper runs) are removed.
Added only: --split_file/--group_file/--label_file/--graph_dir/--grid_dir (data paths, previously Config defaults),
--n_strong/--n_weak (class weights from the fold's train set), --storage (study DB, a new study each run),
and the Optuna version / data paths recorded in best_params.json.
Revision copy (instruction 3, R41): only the data/model interface follows revision/code (instruction 2): fixed-0.5 A grids
(--grid_format/--norm_stats_file), packed valid patches + token_mask (train.model_inputs), patch auxiliary loss on
accessible patches (models.model.patch_aux_loss). Search space, sampler, objective, epochs, patience unchanged."""
import os
import gc
import json
import random
import numpy as np
import torch

torch.multiprocessing.set_sharing_strategy('file_system')
try:
    import resource
    _soft, _hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if _soft < _hard:
        resource.setrlimit(resource.RLIMIT_NOFILE, (_hard, _hard))
except Exception:
    pass

import torch.nn as nn
import torch.nn.functional as F
import optuna
import pandas as pd
from configs.config import Config
from data.dataset import create_dataloaders
from models.model import GraphElectrostaticModel, patch_aux_loss as masked_patch_aux_loss
from train import model_inputs


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_auc(model, loader, device):
    from sklearn.metrics import roc_auc_score
    model.eval()
    all_labels, all_probs, all_groups = [], [], []
    with torch.no_grad():
        for batch in loader:
            logits = model(**model_inputs(batch, device))
            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            all_probs.extend(probs)
            all_labels.extend(batch['label'].cpu().numpy())
            all_groups.extend(batch['group_id'].cpu().numpy())
    labels = np.asarray(all_labels)
    probs  = np.asarray(all_probs)
    groups = np.asarray(all_groups)
    if len(np.unique(labels)) < 2:
        return float('nan')
    keys = np.array([f"{g}_{l}" for g, l in zip(groups, labels)])
    uniq = np.unique(keys)
    g_prob  = np.array([probs[keys == k].mean() for k in uniq])
    g_label = np.array([labels[keys == k][0] for k in uniq])
    if len(np.unique(g_label)) < 2:
        return float('nan')
    return float(roc_auc_score(g_label, g_prob))


def train_and_evaluate(config, device):
    """Train one trial and return the best material-level val AUC."""
    set_seed(config.random_seed)
    train_loader, val_loader, _ = create_dataloaders(config)
    group_weight = getattr(train_loader, 'group_weight', None)
    model = GraphElectrostaticModel(config).to(device)
    weights = torch.tensor(config.class_weights, dtype=torch.float32, device=device)
    criterion_cls = nn.CrossEntropyLoss(reduction='none')
    class_weight = weights
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.max_epochs, eta_min=1e-6
    )

    best_val_auc    = -float('inf')
    patience_counter = 0

    for epoch in range(config.max_epochs):
        model.train()
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            outputs = model(**model_inputs(batch, device), return_aux=True)

            labels          = batch['label'].to(device)
            per_sample      = criterion_cls(outputs['logits'], labels)
            w = class_weight[labels]
            if group_weight is not None:
                gids = batch['group_id'].cpu().numpy()
                labs = labels.cpu().numpy()
                gw = torch.as_tensor(
                    [group_weight.get((int(g), int(l)), 1.0) for g, l in zip(gids, labs)],
                    dtype=per_sample.dtype, device=per_sample.device)
                w = w * gw
            cls_loss = (per_sample * w).sum() / w.sum().clamp_min(1e-12)

            if config.use_grid:
                patch_aux_loss = masked_patch_aux_loss(outputs['patch_recon_pred'], batch['patch_target'].to(device),
                                                       batch['patch_mask'].to(device))
            else:
                patch_aux_loss = torch.zeros((), device=device)

            total_loss = (config.cls_weight       * cls_loss +
                          config.patch_aux_weight * patch_aux_loss)

            total_loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optimizer.step()

        scheduler.step()
        val_auc = compute_auc(model, val_loader, device)

        if val_auc > best_val_auc:
            best_val_auc     = val_auc
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= config.patience:
            break

    for _ld in (train_loader, val_loader):
        it = getattr(_ld, '_iterator', None)
        if it is not None:
            try:
                it._shutdown_workers()
            except Exception:
                pass
        _ld._iterator = None
    del train_loader, val_loader, model, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    return best_val_auc


SEARCH_SPACE = {
    'lr':                (('float', 3e-5, 1e-3), None),
    'weight_decay':      (('float', 1e-4, 1.0),  None),

    'batch_size':        ([32, 64, 128, 256],       None),
    'dropout':           ([0.10, 0.15, 0.20, 0.30], None),
    'embed_dim':         ([128, 256],               None),
    'fusion_hidden_dim': ([128, 256],               None),

    'atom_fea_len':      ([64, 128, 256],   'graph'),
    'n_conv':            ([3, 4, 5],        'graph'),
    'graph_hidden_dim':  ([128, 256, 512],  'graph'),

    'grid_hidden_dim':   ([128, 256, 512],  'grid'),

    'n_attn_heads':      ([2, 4, 8],        'gcca'),
}

FIXED_PARAMS = {
    'charge_embed_dim': 16,
}


def active_conditions(config):
    use_graph = bool(getattr(config, 'use_graph', True))
    use_grid = bool(config.use_grid)
    return {
        'graph':  use_graph,
        'charge': use_graph and bool(config.use_charge_embedding),
        'grid':   use_grid,
        'gcca':   use_grid and use_graph and config.fusion_type == 'gcca',
    }


def suggest_params(trial, config):
    """Sample the active hyperparameters for one trial."""
    cond = active_conditions(config)
    chosen = {}

    for name, val in FIXED_PARAMS.items():
        setattr(config, name, val)

    for name, (spec, need) in SEARCH_SPACE.items():
        if need is not None and not cond[need]:
            continue

        if isinstance(spec, tuple) and spec and spec[0] == 'float':
            _, low, high = spec
            val = trial.suggest_float(name, low, high, log=True)
        else:
            choices = list(spec)
            if name == 'n_attn_heads':
                choices = [c for c in choices if config.grid_hidden_dim % c == 0]
                if not choices:
                    choices = [1]
            val = trial.suggest_categorical(name, choices)

        setattr(config, name, val)
        chosen[name] = val
    return chosen


def build_config(trial, args):
    config = Config()

    config.use_grid = not args.no_grid
    config.use_graph = not args.no_graph
    config.use_volume = not args.no_volume
    config.use_charge_embedding = not args.no_charge
    config.fusion_type = args.fusion_type

    config.split_file = args.split_file
    config.group_file = args.group_file
    config.label_file = args.label_file
    config.graph_dir = args.graph_dir
    config.grid_dir = args.grid_dir
    config.grid_format = args.grid_format
    config.norm_stats_file = args.norm_stats_file
    config.n_strong = args.n_strong
    config.n_weak = args.n_weak

    config.grad_clip = 1.0
    config.patience = args.patience
    config.max_epochs = args.max_epochs
    config.use_amp = False

    trial_params = suggest_params(trial, config)
    return config, trial_params


def objective(trial):
    args = objective.args
    config, chosen = build_config(trial, args)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    try:
        val_auc = train_and_evaluate(config, device)
    except Exception as e:
        print(f"  Trial {trial.number} failed: {e}")
        return 0.0
    if val_auc != val_auc:
        return 0.0
    return val_auc


def print_callback(study, trial):
    print(f"\nTrial {trial.number:03d} done")
    print(f"  val_auc: {trial.value:.4f}")
    print(f"  params:  {trial.params}")
    print(f"  current best: {study.best_value:.4f} (Trial #{study.best_trial.number})")


def main():
    import argparse
    parser = argparse.ArgumentParser(
        description='MEFNet hyperparameter tuning.\n'
                    'Ablation switches shrink the search space accordingly.',
        formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('--n_trials', type=int, default=100)
    parser.add_argument('--study_name', type=str, default='mefnet_tuning')
    parser.add_argument('--output', type=str, required=True,
                        help='output folder')
    parser.add_argument('--no_grid', action='store_true')
    parser.add_argument('--no_graph', action='store_true')
    parser.add_argument('--no_volume', action='store_true')
    parser.add_argument('--no_charge', action='store_true')
    parser.add_argument('--fusion_type', type=str, default='gate',
                        choices=['gate', 'gcca', 'none'])
    parser.add_argument('--max_epochs', type=int, default=100)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--split_file', type=str, required=True)
    parser.add_argument('--group_file', type=str, required=True)
    parser.add_argument('--label_file', type=str, required=True)
    parser.add_argument('--graph_dir', type=str, required=True)
    parser.add_argument('--grid_dir', type=str, required=True)
    parser.add_argument('--grid_format', type=str, default='fixed05', choices=['fixed05', 'legacy_npy'])
    parser.add_argument('--norm_stats_file', type=str, default='')
    parser.add_argument('--n_strong', type=int, required=True)
    parser.add_argument('--n_weak', type=int, required=True)
    parser.add_argument('--storage', type=str, required=True,
                        help='e.g. sqlite:////abs/path/study.db; must not hold this study yet')
    args = parser.parse_args()

    if args.no_grid and args.no_graph:
        print('[STOP] --no_grid and --no_graph cannot be used together')
        return 2
    objective.args = args

    os.makedirs(args.output, exist_ok=True)

    probe = Config()
    probe.use_grid = not args.no_grid
    probe.use_graph = not args.no_graph
    probe.use_charge_embedding = not args.no_charge
    probe.fusion_type = args.fusion_type
    cond = active_conditions(probe)
    active = [n for n, (_, need) in SEARCH_SPACE.items()
              if need is None or cond[need]]
    skipped = [n for n, (_, need) in SEARCH_SPACE.items()
               if need is not None and not cond[need]]
    n_comb, n_cont = 1, 0
    for n in active:
        spec = SEARCH_SPACE[n][0]
        if isinstance(spec, tuple) and spec and spec[0] == 'float':
            n_cont += 1
        else:
            n_comb *= len(spec)
    print('=' * 60)
    print(f"setting : grid={probe.use_grid} graph={probe.use_graph} "
          f"volume={not args.no_volume} charge={probe.use_charge_embedding} "
          f"fusion={probe.fusion_type}")
    print(f"searching {len(active)} parameters / {len(active)} total")
    for n in active:
        spec = SEARCH_SPACE[n][0]
        if isinstance(spec, tuple) and spec and spec[0] == 'float':
            print(f"    {n:20s} [{spec[1]:.1e}, {spec[2]:.1e}]  continuous, log scale")
        else:
            print(f"    {n:20s} {spec}")
    if FIXED_PARAMS:
        print(f"pinned {len(FIXED_PARAMS)} (importance < 0.01)")
        for k, v in FIXED_PARAMS.items():
            print(f"    {k:20s} = {v}")
    if skipped:
        print(f"skipped {len(skipped)} (branch is off)")
        for n in skipped:
            print(f"    {n:20s} (condition '{SEARCH_SPACE[n][1]}' not met)")
    print(f"categorical combinations {n_comb:,}   continuous {n_cont}   trials {args.n_trials}")
    print('=' * 60)
    print()

    study = optuna.create_study(
        direction='maximize',
        sampler=optuna.samplers.TPESampler(seed=args.seed),
        study_name=args.study_name,
        storage=args.storage,
        load_if_exists=False,
    )

    study.optimize(
        objective,
        n_trials=args.n_trials,
        callbacks=[print_callback],
    )

    print(f"\n{'='*60}")
    print(f"Optimization finished: {args.n_trials} trials")
    print(f"{'='*60}")
    print(f"Best val AUC: {study.best_value:.4f}")
    print(f"Best Trial:   #{study.best_trial.number}")
    print(f"\nBest parameters:")
    for k, v in study.best_params.items():
        print(f"  {k:20s}: {v}")

    print(f"\n{'='*60}")
    print("Top 10 trials:")
    print(f"{'='*60}")
    sorted_trials = sorted(
        study.trials,
        key=lambda t: t.value if t.value is not None else 0,
        reverse=True
    )
    for i, t in enumerate(sorted_trials[:10]):
        print(f"\nRank {i+1} | Trial #{t.number:03d} | val_auc={t.value:.4f}")
        for k, v in t.params.items():
            print(f"  {k:20s}: {v}")

    result = {
        'best_val_auc': study.best_value,
        'best_trial':   study.best_trial.number,
        'best_params':  study.best_params,
        'n_trials':     args.n_trials,
        'ablation': {
            'use_grid':   not args.no_grid,
            'use_graph':  not args.no_graph,
            'use_volume': not args.no_volume,
            'use_charge_embedding': not args.no_charge,
            'fusion_type': args.fusion_type,
        },
        'searched_params': active,
        'fixed_params':    dict(FIXED_PARAMS),
        'skipped_params':  skipped,
        'max_epochs': args.max_epochs,
        'patience':   args.patience,
        'seed':       args.seed,
        'optuna_version': optuna.__version__,
        'torch_version':  torch.__version__,
        'data': {k: getattr(args, k) for k in ('split_file', 'group_file', 'label_file',
                                               'graph_dir', 'grid_dir', 'grid_format', 'norm_stats_file',
                                               'n_strong', 'n_weak', 'storage')},
    }
    with open(os.path.join(args.output, 'best_params.json'), 'w') as f:
        json.dump(result, f, indent=2)

    trials_data = []
    for t in study.trials:
        row = {'trial': t.number, 'val_auc': t.value}
        row.update(t.params)
        trials_data.append(row)
    df = pd.DataFrame(trials_data).sort_values('val_auc', ascending=False)
    df.to_csv(os.path.join(args.output, 'all_trials.csv'), index=False)

    try:
        importances = optuna.importance.get_param_importances(study)
        print(f"\n{'='*60}")
        print("Parameter importances:")
        print(f"{'='*60}")
        for k, v in importances.items():
            bar = '█' * int(v * 30)
            print(f"  {k:20s}: {bar} {v:.4f}")
        with open(os.path.join(args.output, 'param_importances.json'), 'w') as f:
            json.dump(dict(importances), f, indent=2)
    except Exception as e:
        print(f"Importance computation failed: {e}")

    print(f"\n{'='*60}")
    print(f"Saved to {args.output}")
    print(f"{'='*60}")
    return 0


if __name__ == '__main__':
    import sys
    sys.exit(main() or 0)
