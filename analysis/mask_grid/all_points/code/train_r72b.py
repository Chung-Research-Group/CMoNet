# [Instruction 36 R72b copy made by instr36/r72b/code/make_train_r72b.py from analysis/mask_grid/code/train_r72.py]
# [Instruction 36 copy made by instr36/code/make_train_r72.py from scripts/train_tune/train_reg_B.py]
"""[Instruction 25 (stage B) copy of stageA_regression/code/train_reg_A.py: + --grad_accum K (micro batch = batch_size, effective
batch = K x batch_size; K = 1 is the original loop, unchanged). Nothing else changed.]"""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
"""Instruction 14, stage A (R58): copy of revision/code/regression/train_reg.py (R37). Changes to R37, nothing else:
  * epoch selection / early stopping: val ROC-AUC at material level (score = predicted log10 K_H), higher is better
    (R37: val MAE, lower is better); same max_epochs and patience
  * hydrophilic call: predicted log10 K_H >= -3 (R37: > -3; no true value equals -3, asserted)
  * metrics additionally report F1 (weighted) at that call
  * imports configs/, data/, models/ of revision/code (unchanged) by absolute path
R37 docstring:
R37 (작업 지시 7): log10 K_H regression copy of revision/code/train.py (CMoNet, v2 inputs).
Changes to the classification script, nothing else:
  * output head: same ClassificationHead structure, last Linear has 1 output (config.n_classes = 1)
  * target: log10 K_H from --target_file (fig1_data.csv column 'K_H(mmol/g) Pa)'), not normalised; asserted to agree
    with the binary label (label 1 <=> log10 K_H > -3)
  * loss: SmoothL1 (beta 1) weighted by the same (group_id, label) group weights as classification, no class weights;
    patch auxiliary loss unchanged
  * model selection / early stopping: val MAE at material level ((group_id, y_true), prediction and target = mean
    over its structures), lower is better; same max_epochs and patience
  * outputs: test_predictions.csv (structure level: mof_id, group_id, y_true, log10_KH_true, log10_KH_pred),
    results.json with material-level MAE, RMSE, R2, Spearman, ROC-AUC (prediction as score), accuracy/MCC/recall at -3
Imports configs/, data/, models/ of revision/code unchanged.
Original docstring:
Train and evaluate MEFNet (CMoNet) for binary classification and save results.
Revision (R03/R09/R54, R45) copy of MEFNet_package/code/4_MEFNet/train.py: fixed 0.5 A masked grids as
variable-length valid patch sets (token mask), split-wise train normalisation, masked patch auxiliary loss.
Training settings (epochs, early stopping, class/group weights, scheduler, cudnn) are unchanged.
Run from revision/code; data paths are given as arguments."""
import argparse
import json
import os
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
import sys
sys.path.insert(0, str(legacy('revision/code')))
from scipy.stats import spearmanr
from sklearn.metrics import matthews_corrcoef

from configs.config import Config
from data.dataset import create_dataloaders
import data.dataset as _DS   # instruction 36 (R72)
_patchify_orig = _DS.patchify


def _patchify_full125(grid, acc, patch):
    """R72b: same tokens / valid patches as patchify; target = channel sum over all patch**3 points / patch**3."""
    tok, _, valid = _patchify_orig(grid, acc, patch)
    tgt = (tok.reshape(len(valid), tok.shape[1], patch ** 3).sum(axis=2) / float(patch ** 3)).astype(np.float32)
    return tok, tgt, valid


def _load_grid_mask(self, mof_id):
    """R72: accessibility mask as the only grid channel (1 accessible, 0 not), raw 0/1 (no normalisation)."""
    z = np.load(os.path.join(self.grid_dir, f'{mof_id}.npz'), allow_pickle=False)
    acc = z['accessible'].astype(bool)
    return acc[None].astype(np.float32), acc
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


TARGET = {}


def reg_metrics(y_true_bin, t, p):
    t, p = np.asarray(t, float), np.asarray(p, float); yh = (p >= -3).astype(int); y = np.asarray(y_true_bin, int)
    out = dict(mae=float(np.mean(np.abs(p - t))), rmse=float(np.sqrt(np.mean((p - t) ** 2))),
               r2=float(1 - np.sum((p - t) ** 2) / np.sum((t - t.mean()) ** 2)), spearman=float(spearmanr(t, p).correlation),
               accuracy=float(accuracy_score(y, yh)), f1_weighted=float(f1_score(y, yh, average='weighted')), mcc=float(matthews_corrcoef(y, yh)),
               recall_hydrophilic=float(recall_score(y, yh, zero_division=0)),
               recall_hydrophobic=float(recall_score(1 - y, 1 - yh, zero_division=0)))
    out['auc'] = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float('nan')
    return out


def compute_metrics(model, loader, device):
    """Structure- and material-level regression metrics; material = (group_id, label), mean prediction and mean target."""
    model.eval()
    ids, groups, labels, preds = [], [], [], []
    with torch.no_grad():
        for batch in loader:
            out = model(**model_inputs(batch, device)).float().squeeze(-1)
            preds.extend(out.cpu().numpy().tolist()); ids.extend(batch['mof_id'])
            groups.extend(batch['group_id'].cpu().numpy().tolist()); labels.extend(batch['label'].cpu().numpy().tolist())
    d = pd.DataFrame(dict(mof_id=ids, group_id=groups, y_true=labels, log10_KH_pred=preds))
    d['log10_KH_true'] = d.mof_id.map(TARGET)
    m = d.groupby(['group_id', 'y_true'], as_index=False)[['log10_KH_true', 'log10_KH_pred']].mean()
    res = {f'{k}_material': v for k, v in reg_metrics(m.y_true, m.log10_KH_true, m.log10_KH_pred).items()}
    res.update({f'{k}_structure': v for k, v in reg_metrics(d.y_true, d.log10_KH_true, d.log10_KH_pred).items()})
    res['n_materials'] = int(len(m)); res['n_structures'] = int(len(d)); res['_pred'] = d
    return res


def save_results(metrics, result_dir, run_name, n_params=None, n_params_branch=None):
    d = metrics.pop('_pred')
    d[['mof_id', 'group_id', 'y_true', 'log10_KH_true', 'log10_KH_pred']].to_csv(
        os.path.join(result_dir, 'test_predictions.csv'), index=False)
    out = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in metrics.items()}
    out.update(run_name=run_name, n_params=n_params, n_params_by_branch=n_params_branch)
    json.dump(out, open(os.path.join(result_dir, 'results.json'), 'w'), indent=2)


def compute_losses(model, batch, criterion_cls, config, device, group_weight=None,
                   class_weight=None, w_total=None, aux_share=None):
    """Group-weighted SmoothL1 regression loss on log10 K_H plus the patch auxiliary loss (class_weight unused)."""
    outputs = model(**model_inputs(batch, device), return_aux=True)
    pred = outputs['logits'].float().squeeze(-1)
    target = torch.as_tensor([TARGET[m] for m in batch['mof_id']], dtype=torch.float32, device=device)
    per_sample = criterion_cls(pred, target)
    w = torch.ones_like(per_sample)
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
    parser.add_argument('--grad_accum', type=int, default=1, help='instruction 25: gradient accumulation steps')
    parser.add_argument('--seed', type=int, default=None,
                        help='training seed; defaults to config.random_seed.\n'
                             'Controls weight init, data shuffling and dropout masks.\n'
                             '')
    parser.add_argument('--params_json', type=str, default=None)
    parser.add_argument('--label_file', type=str, default=None)
    parser.add_argument('--target_file', type=str, required=True, help="fig1_data.csv with 'K_H(mmol/g) Pa)'")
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
    parser.add_argument('--grid_mode', choices=['potential', 'mask'], default='potential', help='instruction 36 (R72)')
    parser.add_argument('--patch_target', choices=['accessible_mean', 'full125'], default='accessible_mean', help='instruction 36 (R72b)')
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
        if 'grad_accum' in _p:                       # instruction 25: set by oom_accum_retry.py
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
    if args.grid_mode == 'mask':                      # instruction 36 (R72): mask-only grid
        assert config.grid_format == 'fixed05' and config.use_grid
        config.in_channels = 1; _DS.GraphElectrostaticDataset.load_grid = _load_grid_mask
        print('[R72] grid_mode mask: 1 channel (accessible 1 / inaccessible 0), not normalised')
    if args.patch_target == 'full125':                # instruction 36 (R72b)
        assert config.patch_size == 5, config.patch_size
        _DS.patchify = _patchify_full125
        print('[R72b] patch aux target = channel sum / 125 (accessible fraction for the mask channel)')

    config.n_classes = 1
    _t = pd.read_csv(args.target_file, usecols=['coreid', 'K_H(mmol/g) Pa)'])
    TARGET.update(zip(_t.coreid, np.log10(_t['K_H(mmol/g) Pa)'].astype(float))))
    _l = pd.read_csv(config.label_file)
    _bad = [m for m, l in zip(_l.iloc[:, 0], _l.iloc[:, 1]) if (TARGET[m] > -3) != bool(l) or TARGET[m] == -3]
    assert not _bad, f'log10 K_H disagrees with the -3 label for {_bad[:5]}'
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
    criterion_cls = nn.SmoothL1Loss(reduction='none', beta=1.0)
    class_weight = None
    group_weight = getattr(train_loader, 'group_weight', None)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.max_epochs, eta_min=1e-6)
    scaler = GradScaler(enabled=config.use_amp and device.type == 'cuda')

    best_val_auc = -1.0
    patience_counter = 0
    history = {'train_loss': [], 'val_mae': [], 'lr': []}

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
        else:                                            # instruction 25: K consecutive micro-batches = one step
          buf = []
          for bi, mb in enumerate(train_loader):
            buf.append(mb)
            if len(buf) < K and bi < len(train_loader) - 1:
                continue
            Ws, Ns = [], []
            for b in buf:
                if group_weight is not None:
                    Ws.append(float(sum(group_weight.get((int(g), int(l)), 1.0) for g, l in
                                        zip(b['group_id'].cpu().numpy(), b['label'].cpu().numpy()))))
                else:
                    Ws.append(float(len(b['mof_id'])))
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
        val_mae = val_metrics['mae_material']
        val_auc = val_metrics['auc_material']
        current_lr = scheduler.get_last_lr()[0]
        history['train_loss'].append(avg_loss)
        history['val_mae'].append(val_mae)
        history.setdefault('val_auc_material', []).append(val_auc)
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
              f"val_mae={val_mae:.4f} | val_auc={val_auc:.4f} | lr={current_lr:.2e} | "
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
    test_metrics['seed'] = int(config.random_seed)
    print(f'\nBest val ROC-AUC (material-level): {best_val_auc:.4f}')
    for k in ('mae', 'rmse', 'r2', 'spearman', 'auc', 'accuracy', 'f1_weighted', 'mcc', 'recall_hydrophilic'):
        print(f'  Test {k:20s} material {test_metrics[k + "_material"]:.4f}  structure {test_metrics[k + "_structure"]:.4f}')
    save_results(test_metrics, result_dir, run_name, n_params, n_params_branch)


if __name__ == '__main__':
    main()
