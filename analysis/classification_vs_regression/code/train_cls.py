"""[Instruction 35 copy of revision/code/train.py: + --grad_accum K (gradient accumulation after CUDA OOM; params_json key
'grad_accum'); K = 1 is the original loop. Imports configs/data/models of revision/code. Nothing else changed.]
Original docstring:
Train and evaluate MEFNet (CMoNet) for binary classification and save results.
Revision (R03/R09/R54, R45) copy of MEFNet_package/code/4_MEFNet/train.py: fixed 0.5 A masked grids as
variable-length valid patch sets (token mask), split-wise train normalisation, masked patch auxiliary loss.
Training settings (epochs, early stopping, class/group weights, scheduler, cudnn) are unchanged.
Run from revision/code; data paths are given as arguments."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import argparse
import json
import os
import sys
sys.path.insert(0, str(legacy('revision/code')))
import random
import time
from dataclasses import asdict

import numpy as np
import pandas as pd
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
from sklearn.metrics import (roc_auc_score, accuracy_score,
                             f1_score, precision_score, recall_score,
                             confusion_matrix,
                             ConfusionMatrixDisplay)
from torch.cuda.amp import GradScaler, autocast
import matplotlib.pyplot as plt

from configs.config import Config
from data.dataset import create_dataloaders
from models.model import GraphElectrostaticModel, patch_aux_loss


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    groups = {
        'graph_encoder':  ('graph_encoder',),
        'grid_encoder':   ('grid_encoder',),
        'fusion_gate':    ('graph_gate', 'grid_attn', 'query_proj'),
        'volume_proj':    ('volume_proj',),
        'fusion_mlp':     ('fusion', 'final_norm'),
        'heads':          ('classifier', 'patch_recon_head'),
    }
    branch = {}
    for name, prefixes in groups.items():
        n = sum(p.numel() for pn, p in model.named_parameters()
                if p.requires_grad and pn.split('.')[0] in prefixes)
        if n:
            branch[name] = n
    return total, branch


def per_class_metrics(y_true, y_pred, prefix=""):
    """Per-class precision, recall and F1 at threshold 0.5."""
    out = {}
    for cls, name in ((0, "weak"), (1, "strong")):
        out[f"{prefix}precision_{name}"] = float(
            precision_score(y_true, y_pred, pos_label=cls, zero_division=0))
        out[f"{prefix}recall_{name}"] = float(
            recall_score(y_true, y_pred, pos_label=cls, zero_division=0))
        out[f"{prefix}f1_{name}"] = float(
            f1_score(y_true, y_pred, pos_label=cls, zero_division=0))
        out[f"{prefix}support_{name}"] = int((np.asarray(y_true) == cls).sum())
    out[f"{prefix}f1_macro"] = float(f1_score(y_true, y_pred, average="macro"))
    return out


def model_inputs(batch, device):
    """Keyword inputs of the model for one collated batch (grid / token_mask only when grids are used)."""
    kw = dict(atom_fea=batch['atom_fea'].to(device), charges=batch['charges'].to(device),
              nbr_fea=batch['nbr_fea'].to(device), nbr_fea_idx=batch['nbr_fea_idx'].to(device),
              crystal_atom_idx=batch['crystal_atom_idx'].to(device), volume=batch['volume'].to(device),
              grid=None, token_mask=None)
    if 'grid' in batch:
        kw['grid'] = batch['grid'].to(device, non_blocking=True)
        kw['token_mask'] = batch['token_mask'].to(device)
    return kw


def compute_metrics(model, loader, device):
    """Structure- and material-level classification metrics (material = mean probability per (group_id, label))."""
    model.eval()
    all_labels, all_probs, all_preds, all_ids = [], [], [], []
    all_groups = []
    with torch.no_grad():
        for batch in loader:
            logits = model(**model_inputs(batch, device))
            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_probs.extend(probs)
            all_preds.extend(preds)
            all_labels.extend(batch['label'].cpu().numpy())
            all_ids.extend(batch['mof_id'])
            all_groups.extend(batch['group_id'].cpu().numpy())

    labels = np.asarray(all_labels)
    probs  = np.asarray(all_probs)
    preds  = np.asarray(all_preds)

    groups = np.asarray(all_groups)

    if len(np.unique(labels)) < 2:
        return None

    out = {
        'auc':         float(roc_auc_score(labels, probs)),
        'accuracy':    float(accuracy_score(labels, preds)),
        'f1_weighted': float(f1_score(labels, preds, average='weighted')),
        **per_class_metrics(labels, preds),
        'labels':      labels,
        'probs':       probs,
        'preds':       preds,
        'ids':         all_ids,
        'groups':      groups,
    }

    keys = np.array([f"{g}_{l}" for g, l in zip(groups, labels)])
    uniq = np.unique(keys)
    g_prob = np.array([probs[keys == k].mean() for k in uniq])
    g_label = np.array([labels[keys == k][0] for k in uniq])
    g_pred = (g_prob >= 0.5).astype(int)
    if len(np.unique(g_label)) >= 2:
        out.update({
            'auc_material':         float(roc_auc_score(g_label, g_prob)),
            'accuracy_material':    float(accuracy_score(g_label, g_pred)),
            'f1_weighted_material': float(f1_score(g_label, g_pred, average='weighted')),
            'n_materials':          int(len(uniq)),
            **per_class_metrics(g_label, g_pred, prefix='mat_'),
        })
    return out


def save_results(metrics, result_dir, run_name, n_params=None, n_params_branch=None):
    """Write results.json, test_predictions.csv and the confusion matrix."""
    result = {
        'run_name':             run_name,
        'seed':                 metrics.get('_seed'),
        'auc_material':         round(metrics.get('auc_material', float('nan')), 4),
        'accuracy_material':    round(metrics.get('accuracy_material', float('nan')), 4),
        'f1_weighted_material': round(metrics.get('f1_weighted_material', float('nan')), 4),
        'f1_macro_material':    round(metrics.get('mat_f1_macro', float('nan')), 4),
        'n_materials':          metrics.get('n_materials'),
        'per_class_material': {
            'weak':   {k: round(metrics.get(f'mat_{k}_weak', float('nan')), 4)
                       if k != 'support' else metrics.get('mat_support_weak')
                       for k in ('precision', 'recall', 'f1', 'support')},
            'strong': {k: round(metrics.get(f'mat_{k}_strong', float('nan')), 4)
                       if k != 'support' else metrics.get('mat_support_strong')
                       for k in ('precision', 'recall', 'f1', 'support')},
        },
        'per_class_structure': {
            'weak':   {k: round(metrics.get(f'{k}_weak', float('nan')), 4)
                       if k != 'support' else metrics.get('support_weak')
                       for k in ('precision', 'recall', 'f1', 'support')},
            'strong': {k: round(metrics.get(f'{k}_strong', float('nan')), 4)
                       if k != 'support' else metrics.get('support_strong')
                       for k in ('precision', 'recall', 'f1', 'support')},
        },
        'auc_structure':        round(metrics['auc'], 4),
        'accuracy_structure':   round(metrics['accuracy'], 4),
        'f1_weighted_structure':round(metrics['f1_weighted'], 4),
        'n_structures':         int(len(metrics['labels'])),
        'n_params':             n_params,
        'n_params_by_branch':   n_params_branch,
    }
    with open(os.path.join(result_dir, 'results.json'), 'w') as f:
        json.dump(result, f, indent=2)
    print(f"Saved: {result_dir}/results.json")

    pred_df = pd.DataFrame({
        'mof_id':       metrics['ids'],
        'group_id':     metrics['groups'],
        'y_true':       metrics['labels'],
        'y_pred':       metrics['preds'],
        'y_pred_proba': metrics['probs'],
    })
    pred_df.to_csv(os.path.join(result_dir, 'test_predictions.csv'), index=False)
    print(f"Saved: {result_dir}/test_predictions.csv")

    cm = confusion_matrix(metrics['labels'], metrics['preds'])
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=['Hydrophobic(0)', 'Hydrophilic(1)']
    )
    fig, ax = plt.subplots(figsize=(6, 6))
    disp.plot(ax=ax, cmap='Blues', colorbar=False)
    ax.set_title(f'Confusion Matrix - {run_name}')
    plt.tight_layout()
    plt.savefig(os.path.join(result_dir, 'confusion_matrix.png'), dpi=150)
    plt.close()
    print(f"Saved: {result_dir}/confusion_matrix.png")


def compute_losses(model, batch, criterion_cls, config, device, group_weight=None,
                   class_weight=None, w_total=None, aux_share=None):
    """Class- and group-weighted classification loss plus the patch auxiliary loss."""
    outputs = model(**model_inputs(batch, device), return_aux=True)
    logits = outputs['logits']
    labels = batch['label'].to(device)
    per_sample = criterion_cls(logits, labels)
    w = torch.ones_like(per_sample)
    if class_weight is not None:
        w = w * class_weight[labels]
    if group_weight is not None:
        gids = batch['group_id'].cpu().numpy()
        labs = batch['label'].cpu().numpy()
        gw = torch.as_tensor(
            [group_weight.get((int(g), int(l)), 1.0) for g, l in zip(gids, labs)],
            dtype=per_sample.dtype, device=per_sample.device)
        w = w * gw
    cls_loss = (per_sample * w).sum() / (w.sum().clamp_min(1e-12) if w_total is None else max(w_total, 1e-12))
    if config.use_grid:
        aux = patch_aux_loss(outputs['patch_recon_pred'], batch['patch_target'].to(device),
                             batch['patch_mask'].to(device))
        if aux_share is not None:
            aux = aux * aux_share
    else:
        aux = torch.zeros((), device=device)
    total_loss = (config.cls_weight * cls_loss +
                  config.patch_aux_weight * aux)
    return total_loss, {
        'cls_loss':       float(cls_loss.detach().item()),
        'patch_aux_loss': float(aux.detach().item()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--no_grid', action='store_true')
    parser.add_argument('--no_graph', action='store_true',
                        help='drop the graph branch (grid only)')
    parser.add_argument('--no_volume', action='store_true')
    parser.add_argument('--no_charge', action='store_true')
    parser.add_argument('--fusion_type', type=str, default='gate', choices=['gate', 'gcca', 'none'],
                        help="grid pooling mode\n"
                             "  gate : channel-wise gate from the graph\n"
                             "  gcca : graph-conditioned cross-attention (per-patch weights)\n"
                             "  none : mean pooling, no conditioning")
    parser.add_argument('--max_epochs', type=int, default=None)
    parser.add_argument('--batch_size', type=int, default=None)
    parser.add_argument('--seed', type=int, default=None,
                        help='training seed; defaults to config.random_seed.\n'
                             'Controls weight init, data shuffling and dropout masks.\n'
                             '')
    parser.add_argument('--params_json', type=str, default=None)
    parser.add_argument('--grad_accum', type=int, default=1, help='instruction 35: gradient accumulation steps')
    parser.add_argument('--label_file', type=str, default=None)
    parser.add_argument('--split_file', type=str, default=None)
    parser.add_argument('--group_file', type=str, default=None)
    parser.add_argument('--graph_dir', type=str, default=None,
                        help='graph .npz folder (default: data/graphs)')
    parser.add_argument('--grid_dir', type=str, default=None,
                        help='grid folder (default: ../grids_fixed05)')
    parser.add_argument('--grid_format', type=str, default=None, choices=['fixed05', 'legacy_npy'])
    parser.add_argument('--norm_stats_file', type=str, default=None,
                        help='split-wise grid statistics json (train accessible points)')
    parser.add_argument('--result_dir', type=str, default=None,
                        help='parent folder of run folders (default: results/mefnet)')
    parser.add_argument('--run_name', type=str, required=True,
                        help='output folder name.\n'
                             '  saved under {result_dir}/{run_name}/\n'
                             '  reusing a name overwrites the previous run.')
    args = parser.parse_args()

    config = Config()
    if args.no_grid:
        config.use_grid = False
    if args.no_graph:
        config.use_graph = False
    if args.no_volume:
        config.use_volume = False
    if args.no_charge:
        config.use_charge_embedding = False
    config.fusion_type = args.fusion_type
    if args.seed is not None:
        config.random_seed = args.seed
    if args.max_epochs is not None:
        config.max_epochs = int(args.max_epochs)
    if args.batch_size is not None:
        config.batch_size = int(args.batch_size)

    if args.params_json:
        import json as _json
        _p = _json.load(open(args.params_json))
        for _k, _v in {**_p.get('fixed_params', {}), **_p['best_params']}.items():
            setattr(config, _k, _v)
        print(f'[params_json] applied {_p["best_params"]}')
        if 'grad_accum' in _p:                       # instruction 35: set by oom_accum_retry_cls.py
            args.grad_accum = int(_p['grad_accum']); print(f'[params_json] grad_accum {args.grad_accum}')
    if args.label_file: config.label_file = args.label_file
    if args.split_file: config.split_file = args.split_file
    if args.group_file: config.group_file = args.group_file
    if args.graph_dir: config.graph_dir = args.graph_dir
    if args.grid_dir: config.grid_dir = args.grid_dir
    if args.grid_format: config.grid_format = args.grid_format
    if args.norm_stats_file: config.norm_stats_file = args.norm_stats_file
    if args.result_dir: config.result_dir = args.result_dir
    run_name = args.run_name

    os.makedirs(config.checkpoint_dir, exist_ok=True)
    os.makedirs(config.result_dir, exist_ok=True)
    result_dir = os.path.join(config.result_dir, run_name)
    os.makedirs(result_dir, exist_ok=True)

    set_seed(config.random_seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    print(f"Run: {run_name}   seed: {config.random_seed}")

    with open(os.path.join(result_dir, 'config.json'), 'w', encoding='utf-8') as f:
        json.dump(asdict(config), f, indent=2)

    train_loader, val_loader, test_loader = create_dataloaders(config)
    model = GraphElectrostaticModel(config).to(device)
    n_params, n_params_branch = count_parameters(model)
    print(f"Trainable parameters: {n_params:,}")
    for k, v in n_params_branch.items():
        print(f"   {k:16s} {v:>10,}  ({100*v/n_params:5.1f}%)")
    weights = torch.tensor(config.class_weights, dtype=torch.float32, device=device)
    criterion_cls = nn.CrossEntropyLoss(reduction='none')
    class_weight = weights
    group_weight = getattr(train_loader, 'group_weight', None)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.max_epochs, eta_min=1e-6)
    scaler = GradScaler(enabled=config.use_amp and device.type == 'cuda')

    best_val_auc = -float('inf')
    patience_counter = 0
    history = {'train_loss': [], 'val_auc': [], 'lr': []}

    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(config.max_epochs):
        t0 = time.time()
        model.train()
        total_loss = 0.0
        n_batches = 0
        meter = {'cls_loss': 0.0, 'patch_aux_loss': 0.0}

        K = int(args.grad_accum)
        if K == 1:
          for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=scaler.is_enabled()):
                loss, loss_dict = compute_losses(model, batch, criterion_cls, config, device,
                                                 group_weight=group_weight,
                                                 class_weight=class_weight)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.item())
            n_batches += 1
            for k in meter:
                meter[k] += loss_dict[k]
        else:                                            # instruction 35: K consecutive micro-batches = one step
          buf = []; cwc = class_weight.detach().cpu()
          for bi, mb in enumerate(train_loader):
            buf.append(mb)
            if len(buf) < K and bi < len(train_loader) - 1:
                continue
            Ws, Ns = [], []
            for b in buf:
                wb = cwc[b['label']]
                if group_weight is not None:
                    wb = wb * torch.as_tensor([group_weight.get((int(g), int(l)), 1.0) for g, l in
                                               zip(b['group_id'].cpu().numpy(), b['label'].cpu().numpy())], dtype=wb.dtype)
                Ws.append(float(wb.sum()))
                Ns.append(int((b['patch_mask'].sum(dim=1) > 0).sum()) if config.use_grid else 0)
            optimizer.zero_grad(set_to_none=True); step_loss = 0.0
            for j, b in enumerate(buf):
                with autocast(enabled=scaler.is_enabled()):
                    loss, loss_dict = compute_losses(model, b, criterion_cls, config, device, group_weight=group_weight,
                                                     class_weight=class_weight, w_total=sum(Ws),
                                                     aux_share=(Ns[j] / sum(Ns) if sum(Ns) else 0.0))
                scaler.scale(loss).backward(); step_loss += float(loss.item())
                for k in meter:
                    meter[k] += loss_dict[k] / len(buf)
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            total_loss += step_loss
            n_batches += 1
            buf = []

        scheduler.step()
        avg_loss = total_loss / max(n_batches, 1)
        val_metrics = compute_metrics(model, val_loader, device)
        val_auc = (val_metrics.get('auc_material', val_metrics['auc'])
                   if val_metrics else float('nan'))
        val_auc_struct = val_metrics['auc'] if val_metrics else float('nan')
        current_lr = scheduler.get_last_lr()[0]
        history['train_loss'].append(avg_loss)
        history['val_auc'].append(val_auc)
        history.setdefault('val_auc_structure', []).append(val_auc_struct)
        history['lr'].append(current_lr)

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(result_dir, 'best.pt'))
        else:
            patience_counter += 1

        print(f"Epoch {epoch+1:03d} | loss={avg_loss:.4f} | "
              f"cls={meter['cls_loss']/max(n_batches,1):.4f} | "
              f"patch={meter['patch_aux_loss']/max(n_batches,1):.4f} | "
              f"val_auc={val_auc:.4f} | lr={current_lr:.2e} | "
              f"{time.time()-t0:.1f}s"
              + (f" | peak_mem={torch.cuda.max_memory_allocated(device)/2**20:.0f}MiB" if device.type == 'cuda' else ''),
              flush=True)
        history.setdefault('epoch_seconds', []).append(time.time() - t0)

        if patience_counter >= config.patience:
            print(f'Early stopping after epoch {epoch+1}')
            break

    if device.type == 'cuda':
        history['peak_mem_MiB'] = torch.cuda.max_memory_allocated(device) / 2**20
    with open(os.path.join(result_dir, 'history.json'), 'w', encoding='utf-8') as f:
        json.dump(history, f, indent=2)

    model.load_state_dict(torch.load(
        os.path.join(result_dir, 'best.pt'), map_location=device))
    test_metrics = compute_metrics(model, test_loader, device)
    test_metrics['_seed'] = int(config.random_seed)
    print(f'\nBest val AUC (material-level): {best_val_auc:.4f}')
    print(f'{"":14s} {"material":>10s} {"structure":>10s}')
    print(f'  Test AUC     {test_metrics.get("auc_material", float("nan")):10.4f} '
          f'{test_metrics["auc"]:10.4f}')
    print(f'  Test Accuracy{test_metrics.get("accuracy_material", float("nan")):10.4f} '
          f'{test_metrics["accuracy"]:10.4f}')
    print(f'  Test F1      {test_metrics.get("f1_weighted_material", float("nan")):10.4f} '
          f'{test_metrics["f1_weighted"]:10.4f}')
    print(f'  n            {test_metrics.get("n_materials", 0):10d} '
          f'{len(test_metrics["labels"]):10d}')
    print()
    print(f'  per class (material)')
    print(f'    {"":10s} {"precision":>10s} {"recall":>9s} {"F1":>9s} {"n":>6s}')
    for name, ko in (('weak', 'weak (0)'), ('strong', 'strong (1)')):
        print(f'    {ko:10s} '
              f'{test_metrics.get(f"mat_precision_{name}", float("nan")):10.4f} '
              f'{test_metrics.get(f"mat_recall_{name}", float("nan")):9.4f} '
              f'{test_metrics.get(f"mat_f1_{name}", float("nan")):9.4f} '
              f'{test_metrics.get(f"mat_support_{name}", 0):6d}')
    print(f'    {"macro F1":10s} {"":10s} {"":9s} '
          f'{test_metrics.get("mat_f1_macro", float("nan")):9.4f}')
    save_results(test_metrics, result_dir, run_name, n_params, n_params_branch)


if __name__ == '__main__':
    main()
