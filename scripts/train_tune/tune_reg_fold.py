"""Instruction 20 (stage B, R59-1): regression copy of revision/code/tune_mefnet_fold.py. Changes, nothing else:
  * target log10 K_H from --target_file (fig1 format: coreid, 'K_H(mmol/g) Pa)'), not normalised; asserted to agree with
    the binary label (1 <=> log10 K_H > -3); head with 1 output (config.n_classes = 1), as train_reg_A.py / R37
  * loss: SmoothL1 (beta 1) weighted by the (group_id, label) group weights only (no class weights); patch aux unchanged
  * objective / epoch selection: val ROC-AUC at material level with the predicted log10 K_H as score (mean over the
    structures of each (group_id, label) unit) - same function as classification with the probability replaced
  * runs from any directory (revision/code put on sys.path); --n_strong / --n_weak optional (unused, no class weight)
Search space, sampler, seed, optimizer (AdamW), cosine schedule, grad clip, max_epochs 100, patience 10 unchanged.
Original docstring:
Optuna hyperparameter search for MEFNet classification (material-level val AUC).
Package copy of the cv5_nested tuning script (itself a copy of PI_package tune_hyperparams_v2.py).
Search space, sampler, objective and training loop are unchanged. Cleanup (CHANGES_code_cleanup.md): the cross-attention fusion is
named 'gcca'; the unused Lennard-Jones channel and the extra scalar-target option (never active in the paper runs) are removed.
Added only: --split_file/--group_file/--label_file/--graph_dir/--grid_dir (data paths, previously Config defaults),
--n_strong/--n_weak (class weights from the fold's train set), --storage (study DB, a new study each run),
and the Optuna version / data paths recorded in best_params.json.
Revision copy (instruction 3, R41): only the data/model interface follows revision/code (instruction 2): fixed-0.5 A grids
(--grid_format/--norm_stats_file), packed valid patches + token_mask (train.model_inputs), patch auxiliary loss on
accessible patches (models.model.patch_aux_loss). Search space, sampler, objective, epochs, patience unchanged."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import os
import sys
import gc
sys.path.insert(0, str(legacy('revision/code')))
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
sys.path.insert(0, str(legacy('revision/stageB/code')))
import oom_common as OC   # instruction 20 supplement 2
import pandas as pd
from configs.config import Config
from data.dataset import create_dataloaders
from models.model import GraphElectrostaticModel, patch_aux_loss as masked_patch_aux_loss
from train import model_inputs


TARGET = {}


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
            probs = logits.float().squeeze(-1).cpu().numpy()      # score = predicted log10 K_H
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


def _chunks(loader, k):
    """instruction 25: consecutive micro-batches of a shuffled loader; k batches of B = one batch of k*B (same samples)"""
    buf = []
    for b in loader:
        buf.append(b)
        if len(buf) == k:
            yield buf; buf = []
    if buf:
        yield buf


def train_and_evaluate(config, device):
    """Train one trial and return the best material-level val AUC."""
    set_seed(config.random_seed)
    train_loader, val_loader, _ = create_dataloaders(config)
    group_weight = getattr(train_loader, 'group_weight', None)
    model = GraphElectrostaticModel(config).to(device)
    criterion_cls = nn.SmoothL1Loss(reduction='none', beta=1.0)       # regression, group weights only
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
        k_acc = int(getattr(config, 'grad_accum', 1))     # instruction 25: gradient accumulation (1 = original loop)
        for micro in _chunks(train_loader, k_acc):
            optimizer.zero_grad(set_to_none=True)
            W, N = [], []
            for batch in micro:                          # normalisers of the effective batch (exact for k_acc = 1)
                w = torch.ones(len(batch['mof_id']), dtype=torch.float32)
                if group_weight is not None:
                    w = torch.as_tensor([group_weight.get((int(g), int(l)), 1.0) for g, l in
                                         zip(batch['group_id'].cpu().numpy(), batch['label'].cpu().numpy())], dtype=torch.float32)
                W.append(float(w.sum())); N.append(int((batch['patch_mask'].sum(dim=1) > 0).sum()) if config.use_grid else 0)
            Wt, Nt = sum(W), sum(N)
            for j, batch in enumerate(micro):
                outputs = model(**model_inputs(batch, device), return_aux=True)
                labels          = batch['label'].to(device)
                target = torch.as_tensor([TARGET[m] for m in batch['mof_id']], dtype=torch.float32, device=device)
                per_sample      = criterion_cls(outputs['logits'].float().squeeze(-1), target)
                w = torch.ones_like(per_sample)
                if group_weight is not None:
                    gids = batch['group_id'].cpu().numpy()
                    labs = labels.cpu().numpy()
                    gw = torch.as_tensor(
                        [group_weight.get((int(g), int(l)), 1.0) for g, l in zip(gids, labs)],
                        dtype=per_sample.dtype, device=per_sample.device)
                    w = w * gw
                if k_acc == 1:
                    cls_loss = (per_sample * w).sum() / w.sum().clamp_min(1e-12)
                else:
                    cls_loss = (per_sample * w).sum() / max(Wt, 1e-12)
                if config.use_grid:
                    patch_aux_loss = masked_patch_aux_loss(outputs['patch_recon_pred'], batch['patch_target'].to(device),
                                                           batch['patch_mask'].to(device))
                    if k_acc != 1:
                        patch_aux_loss = patch_aux_loss * (N[j] / Nt if Nt else 0.0)
                else:
                    patch_aux_loss = torch.zeros((), device=device)
                total_loss = (config.cls_weight       * cls_loss +
                              config.patch_aux_weight * patch_aux_loss)
                total_loss.backward()
                del outputs, total_loss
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
    config.n_classes = 1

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
        bs0 = config.batch_size; val_auc = None
        for k_acc in (1, 2, 4, 8):                         # instruction 25: 256 -> 128x2 -> 64x4 -> 32x8 (effective batch kept)
            if k_acc > 1:
                if not args.accum_on_oom or bs0 % k_acc or bs0 // k_acc < 1:
                    break
                gc.collect(); torch.cuda.empty_cache() if torch.cuda.is_available() else None
                print(f"  Trial {trial.number} OOM -> retry {bs0 // k_acc} x {k_acc} accumulation "
                      f"(allocated after cleanup {torch.cuda.memory_allocated() / 2**30:.2f} GiB)", flush=True)
                config.batch_size = bs0 // k_acc; config.grad_accum = k_acc
                trial.set_user_attr('grad_accum', k_acc); trial.set_user_attr('micro_batch', config.batch_size)
            oom_here = False
            try:
                val_auc = train_and_evaluate(config, device)
            except Exception as e0:
                if not OC.is_oom(e0):
                    raise
                if not args.accum_on_oom or k_acc == 8:
                    raise
                oom_here = True                            # retried outside the except block (frees this attempt)
            if not oom_here:
                break
    except Exception as e:
        if OC.is_oom(e):                                   # instruction 20 supplement 2: OOM -> FAIL, not 0
            print(f"  Trial {trial.number} OOM -> FAIL: {e}")
            gc.collect(); torch.cuda.empty_cache() if torch.cuda.is_available() else None
            OC.record(args.output, trial.number, chosen, e)
            raise OC.OOMTrial(str(e))
        print(f"  Trial {trial.number} failed: {e}")
        return 0.0
    if val_auc != val_auc:
        return 0.0
    return val_auc


def print_callback(study, trial):
    if trial.value is None:                                # instruction 20 supplement 2: FAIL (OOM) trial
        print(f"\nTrial {trial.number:03d} FAIL ({trial.state.name})"); return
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
    parser.add_argument('--n_strong', type=int, default=1)
    parser.add_argument('--n_weak', type=int, default=1)
    parser.add_argument('--target_file', type=str, required=True)
    parser.add_argument('--resume', action='store_true', help='continue a stored study (after OOM10)')
    parser.add_argument('--storage', type=str, required=True,
                        help='e.g. sqlite:////abs/path/study.db; must not hold this study yet')
    parser.add_argument('--enqueue_file', default=None, help='instruction 24: JSON list of param dicts; only these are run (n_trials = len)')
    parser.add_argument('--stop_after_oom', action='store_true', help='instruction 24: exit 76 after the first OOM (re-run probe)')
    parser.add_argument('--accum_on_oom', action='store_true', help='instruction 25: OOM -> retry as batch/2 x 2 accumulation')
    parser.add_argument('--n_complete', type=int, default=None, help='instruction 25: run until this many COMPLETE trials')
    parser.add_argument('--lr_range', type=float, nargs=2, default=None, help='instruction 24 (R28): widened lr range')
    parser.add_argument('--wd_range', type=float, nargs=2, default=None, help='instruction 24 (R28): widened weight_decay range')
    args = parser.parse_args()

    if args.lr_range: SEARCH_SPACE['lr'] = (('float', *args.lr_range), None)
    if args.wd_range: SEARCH_SPACE['weight_decay'] = (('float', *args.wd_range), None)
    if args.enqueue_file or args.stop_after_oom or args.lr_range or args.wd_range or args.n_complete: OC.MAX_OOM = 10 ** 9   # re-run / R28: no OOM10 exit (one per GPU already)
    OC.STOP_AFTER_OOM = args.stop_after_oom
    if args.no_grid and args.no_graph:
        print('[STOP] --no_grid and --no_graph cannot be used together')
        return 2
    objective.args = args
    _t = pd.read_csv(args.target_file, usecols=['coreid', 'K_H(mmol/g) Pa)'])
    TARGET.update(zip(_t.coreid, np.log10(_t['K_H(mmol/g) Pa)'].astype(float))))
    _l = pd.read_csv(args.label_file)
    _bad = [m for m, l in zip(_l.iloc[:, 0], _l.iloc[:, 1]) if (TARGET[m] > -3) != bool(l) or TARGET[m] == -3]
    assert not _bad, f'log10 K_H disagrees with the -3 label for {_bad[:5]}'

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
        load_if_exists=args.resume,
    )
    n_run = OC.remaining(study, args.n_trials) if args.resume else args.n_trials

    if args.n_complete:                                        # instruction 25: fill to n COMPLETE trials
        n_run = max(0, args.n_complete - sum(t.state.name == 'COMPLETE' for t in study.trials))
        _target = args.n_complete
        class _StopAtN:
            def __call__(self, st, tr):
                if sum(t.state.name == 'COMPLETE' for t in st.trials) >= _target:
                    st.stop()
        _stop_cb = [_StopAtN()]
        n_run = 3 * n_run + 20 if n_run > 0 else 0          # bounded; stops at n COMPLETE
    else:
        _stop_cb = []
    if args.enqueue_file:                                      # instruction 24: supplement-2 re-run of given settings
        _cfg = json.loads(open(args.enqueue_file).read())
        for _c in _cfg:
            study.enqueue_trial(_c)
        n_run = len(_cfg)
    print(f'trials to run: {n_run} (resume={args.resume}, stored {len(study.trials)})', flush=True)

    study.optimize(
        objective,
        n_trials=n_run, catch=(OC.OOMTrial,),
        callbacks=[print_callback] + _stop_cb,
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
        [t for t in study.trials if t.value is not None],   # instruction 20 supplement 2: FAIL trials left out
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
        'n_complete':   sum(t.state.name == 'COMPLETE' for t in study.trials),   # instruction 25
        'n_fail':       sum(t.state.name == 'FAIL' for t in study.trials),
        'n_grad_accum': sum(t.user_attrs.get('grad_accum', 1) > 1 and t.state.name == 'COMPLETE' for t in study.trials),
        'best_grad_accum': study.best_trial.user_attrs.get('grad_accum', 1),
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
        row = {'trial': t.number, 'val_auc': t.value, 'state': t.state.name}   # state: instruction 20 supplement 2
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
