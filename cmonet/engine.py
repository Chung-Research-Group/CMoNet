"""Training, evaluation and prediction of CMoNet on user data (used by train.py, tune.py and predict.py).

Same model, grid handling, loss and epoch selection as the final CMoNet of the paper
(paper/training/train_paper.py): regression of log10 K_H with a SmoothL1 loss (beta 1) weighted by the inverse
size of each (group, class) unit, the masked patch auxiliary loss, AdamW with a cosine schedule, gradient clipping 1,
and the epoch chosen by the material-level validation ROC-AUC of the predicted log10 K_H. A material is the mean over
the structures of one (group, class) pair. The class is hydrophilic when log10 K_H >= threshold (default -3).
"""
import csv
import json
import os
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, recall_score, roc_auc_score
from torch.utils.data import DataLoader

ROOT = Path(os.environ.get('CMONET_ROOT') or next(p for p in Path(__file__).resolve().parents
                                                   if (p / '.cmonet_root').exists()))
sys.path.insert(0, str(ROOT / 'cmonet'))
from configs.config import Config, config_from_dict  # noqa: E402
from data.dataset import (GraphElectrostaticDataset, collate_graph_electrostatic, ids_sha256,  # noqa: E402
                          load_split)
from models.model import GraphElectrostaticModel, patch_aux_loss  # noqa: E402

THRESHOLD = -3.0
ID_COLS = ('id', 'mof_id', 'coreid', 'name')
# hyperparameters of the final CMoNet (GCCA) on split 1 of the paper (configs/regression/params_runs/group/best_gcca_fold0.json)
PAPER_PARAMS = ROOT / 'configs/regression/params_runs/group/best_gcca_fold0.json'


# ----------------------------------------------------------------- inputs
def read_targets(label_file, target_col=None, log10=False):
    """Label CSV -> {id: log10 K_H}. The id column is one of id/mof_id/coreid/name; the target column is --target_col
    or the first other numeric column. log10=True takes log10 of the column (raw K_H)."""
    df = pd.read_csv(label_file)
    id_col = next((c for c in df.columns if c.lower() in ID_COLS), None)
    if id_col is None:
        sys.exit(f'{label_file}: no id column ({"/".join(ID_COLS)}); found {list(df.columns)}')
    if target_col is None:
        num = [c for c in df.columns if c != id_col and pd.api.types.is_numeric_dtype(df[c])]
        if not num:
            sys.exit(f'{label_file}: no numeric target column; found {list(df.columns)}')
        target_col = num[0]
    if target_col not in df.columns:
        sys.exit(f'{label_file}: column {target_col} not found; found {list(df.columns)}')
    df[id_col] = df[id_col].astype(str)
    if df[id_col].duplicated().any():
        sys.exit(f'{label_file}: duplicated ids')
    t = df[target_col].astype(float)
    if log10:
        if (t <= 0).any():
            sys.exit(f'{label_file}: --log10 needs positive values in {target_col}')
        t = np.log10(t)
    bad = df[id_col][t.isna()].tolist()
    if bad:
        sys.exit(f'{label_file}: {len(bad)} missing targets, e.g. {bad[:3]}')
    return dict(zip(df[id_col], t.astype(float))), target_col


def read_groups(group_file, ids):
    """split_assignment.csv (id, group_id) -> {id: group}; without a file every structure is its own group."""
    if not group_file:
        return {m: i for i, m in enumerate(sorted(ids))}
    groups = {}
    with open(group_file, encoding='utf-8') as f:
        r = csv.DictReader(f)
        idc = next((c for c in r.fieldnames if c.lower() in ID_COLS), None)
        gc = next((c for c in r.fieldnames if c.lower() in ('group_id', 'group')), None)
        if idc is None or gc is None:
            sys.exit(f'{group_file}: needs an id column and group_id; found {r.fieldnames}')
        for row in r:
            groups[str(row[idc])] = int(row[gc])
    missing = [m for m in ids if m not in groups]
    if missing:
        sys.exit(f'{len(missing)} structures are not in {group_file}, e.g. {missing[:3]}')
    return groups


def available(ids, graph_dir, grid_dir, use_grid=True):
    """Ids with a graph file (and a grid file when grids are used)."""
    keep, drop = [], []
    for m in ids:
        ok = os.path.exists(os.path.join(graph_dir, f'{m}.npz'))
        if ok and use_grid:
            ok = os.path.exists(os.path.join(grid_dir, f'{m}.npz'))
        (keep if ok else drop).append(m)
    return keep, drop


# ----------------------------------------------------------------- grid statistics
def _moments(path):
    """Number of accessible points, channel means and sums of squared deviations of one grid file."""
    z = np.load(path)
    v = z['grid'][:, z['accessible']].astype(np.float64)
    n = v.shape[1]
    if n == 0:
        return 0, np.zeros(v.shape[0]), np.zeros(v.shape[0])
    m = v.mean(axis=1)
    return n, m, ((v - m[:, None]) ** 2).sum(axis=1)


def compute_norm_stats(train_ids, grid_dir, out_file):
    """Channel mean and population std over the accessible points of the training structures only
    (as cmonet/compute_norm_stats.py). Written with the training ids and their sha256."""
    N, M, S = 0, None, None
    for m in train_ids:
        n, mu, m2 = _moments(os.path.join(grid_dir, f'{m}.npz'))
        if n == 0:
            continue
        if M is None:
            M, S = np.zeros_like(mu), np.zeros_like(mu)
        d = mu - M
        tot = N + n
        M = M + d * n / tot
        S = S + m2 + d ** 2 * N * n / tot
        N = tot
    if N == 0:
        sys.exit('no accessible grid point in the training structures')
    out = dict(channels=['phi', 'Ex', 'Ey', 'Ez'], mean=M.tolist(), std=np.sqrt(S / N).tolist(), n_points=int(N),
               n_train=len(train_ids), grid_dir=os.path.abspath(grid_dir), train_ids_sha256=ids_sha256(train_ids),
               note='population std over accessible points of the training structures only',
               train_ids=sorted(train_ids))
    os.makedirs(os.path.dirname(os.path.abspath(out_file)), exist_ok=True)
    with open(out_file, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1)
    return out


def check_norm_stats(stats, train_ids, other_ids):
    """Stop if the grid statistics were not computed from exactly these training structures."""
    tr = set(stats['train_ids'])
    if tr != set(train_ids) or stats['train_ids_sha256'] != ids_sha256(train_ids):
        sys.exit('the grid statistics were not computed from these training structures')
    if tr & set(other_ids):
        sys.exit('validation or test structures are in the grid statistics')


# ----------------------------------------------------------------- model
def apply_params(config, params_json):
    """Set the hyperparameters of best_params.json (tune.py, or configs/regression/params_runs/...)."""
    with open(params_json, encoding='utf-8') as f:
        p = json.load(f)
    for k, v in {**p.get('fixed_params', {}), **p.get('best_params', p)}.items():
        if k in ('n_strong', 'n_weak'):
            continue
        if not hasattr(config, k):
            sys.exit(f'{params_json}: unknown parameter {k}')
        setattr(config, k, v)
    return config


def set_seed(seed):
    """Seed Python, NumPy and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def model_inputs(batch, device):
    """Move a collated batch to the device as keyword arguments of the model."""
    kw = dict(atom_fea=batch['atom_fea'].to(device), charges=batch['charges'].to(device),
              nbr_fea=batch['nbr_fea'].to(device), nbr_fea_idx=batch['nbr_fea_idx'].to(device),
              crystal_atom_idx=batch['crystal_atom_idx'].to(device), volume=batch['volume'].to(device),
              grid=None, token_mask=None)
    if 'grid' in batch:
        kw['grid'] = batch['grid'].to(device, non_blocking=True)
        kw['token_mask'] = batch['token_mask'].to(device)
    return kw


def make_loader(ids, target, groups, config, stats, shuffle, threshold):
    """DataLoader of the given structures; the class (target >= threshold) is attached as the label."""
    labels = {m: {'label': int(target.get(m, threshold - 1) >= threshold)} for m in ids}
    ds = GraphElectrostaticDataset(ids, labels, config.graph_dir, config.grid_dir, groups, use_grid=config.use_grid,
                                   norm_stats=stats, patch_size=config.patch_size)
    kw = dict(num_workers=config.num_workers, pin_memory=torch.cuda.is_available(),
              collate_fn=collate_graph_electrostatic)
    if config.num_workers > 0:
        kw['prefetch_factor'] = 2
    return DataLoader(ds, batch_size=config.batch_size, shuffle=shuffle, **kw)


def predict_loader(model, loader, device):
    """Predictions of the model for every structure of a loader (ids, groups, predicted targets)."""
    model.eval()
    ids, groups, preds = [], [], []
    with torch.no_grad():
        for batch in loader:
            out = model(**model_inputs(batch, device)).float().squeeze(-1)
            preds.extend(out.cpu().numpy().tolist())
            ids.extend(batch['mof_id'])
            groups.extend(batch['group_id'].cpu().numpy().tolist())
    return pd.DataFrame(dict(id=ids, group_id=groups, log10_KH_pred=preds))


def reg_metrics(t, p, threshold=THRESHOLD):
    """Regression metrics and the classification metrics at the threshold of true and predicted targets."""
    t, p = np.asarray(t, float), np.asarray(p, float)
    y, yh = (t >= threshold).astype(int), (p >= threshold).astype(int)
    out = dict(mae=float(np.mean(np.abs(p - t))), rmse=float(np.sqrt(np.mean((p - t) ** 2))))
    if len(t) > 1 and np.var(t) > 0:
        out['r2'] = float(1 - np.sum((p - t) ** 2) / np.sum((t - t.mean()) ** 2))
        out['spearman'] = float(spearmanr(t, p).correlation)
    out.update(accuracy=float(accuracy_score(y, yh)))
    if len(np.unique(y)) == 2:
        out.update(auc=float(roc_auc_score(y, p)), mcc=float(matthews_corrcoef(y, yh)),
                   f1_weighted=float(f1_score(y, yh, average='weighted')),
                   recall_hydrophilic=float(recall_score(y, yh, zero_division=0)),
                   recall_hydrophobic=float(recall_score(1 - y, 1 - yh, zero_division=0)))
    else:
        out['auc'] = float('nan')
    return out


def evaluate(pred, target, threshold=THRESHOLD):
    """Structure- and material-level metrics; pred has id, group_id, log10_KH_pred."""
    d = pred.copy()
    d['log10_KH_true'] = d['id'].map(target)
    d['y_true'] = (d['log10_KH_true'] >= threshold).astype(int)
    m = d.groupby(['group_id', 'y_true'], as_index=False)[['log10_KH_true', 'log10_KH_pred']].mean()
    res = {f'{k}_material': v for k, v in reg_metrics(m.log10_KH_true, m.log10_KH_pred, threshold).items()}
    res.update({f'{k}_structure': v for k, v in reg_metrics(d.log10_KH_true, d.log10_KH_pred, threshold).items()})
    res.update(n_materials=int(len(m)), n_structures=int(len(d)))
    return res, d


def train_model(config, target, groups, split_ids, stats, device, threshold=THRESHOLD, result_dir=None,
                select_by='auc', log=print):
    """Train one model. Returns (model, best validation score, history). With result_dir, best.pt is written there."""
    tr, va = split_ids['train'], split_ids['val']
    train_loader = make_loader(tr, target, groups, config, stats, True, threshold)
    val_loader = make_loader(va, target, groups, config, stats, False, threshold)
    counts = {}
    for m in tr:
        k = (groups[m], int(target[m] >= threshold))
        counts[k] = counts.get(k, 0) + 1
    gw = {k: 1.0 / c for k, c in counts.items()}
    if select_by == 'auc' and len({int(target[m] >= threshold) for m in va}) < 2:
        log('validation set has one class only: epochs are selected by the validation MAE')
        select_by = 'mae'

    model = GraphElectrostaticModel(config).to(device)
    crit = nn.SmoothL1Loss(reduction='none', beta=1.0)
    opt = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=config.max_epochs, eta_min=1e-6)
    best, best_state, wait = -np.inf, None, 0
    hist = {'train_loss': [], 'val_mae': [], 'val_auc_material': [], 'lr': []}
    for epoch in range(config.max_epochs):
        t0 = time.time()
        model.train()
        tot, nb = 0.0, 0
        for batch in train_loader:
            opt.zero_grad(set_to_none=True)
            out = model(**model_inputs(batch, device), return_aux=True)
            pred = out['logits'].float().squeeze(-1)
            y = torch.as_tensor([target[m] for m in batch['mof_id']], dtype=torch.float32, device=device)
            w = torch.as_tensor([gw.get((int(g), int(l)), 1.0) for g, l in
                                 zip(batch['group_id'].tolist(), batch['label'].tolist())],
                                dtype=torch.float32, device=device)
            loss = config.cls_weight * (crit(pred, y) * w).sum() / w.sum().clamp_min(1e-12)
            if config.use_grid:
                loss = loss + config.patch_aux_weight * patch_aux_loss(
                    out['patch_recon_pred'], batch['patch_target'].to(device), batch['patch_mask'].to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            opt.step()
            tot += float(loss.item())
            nb += 1
        sched.step()
        vm, _ = evaluate(predict_loader(model, val_loader, device), target, threshold)
        score = vm['auc_material'] if select_by == 'auc' else -vm['mae_material']
        hist['train_loss'].append(tot / max(nb, 1))
        hist['val_mae'].append(vm['mae_material'])
        hist['val_auc_material'].append(vm['auc_material'])
        hist['lr'].append(sched.get_last_lr()[0])
        if score > best:
            best, wait = score, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if result_dir:
                torch.save(model.state_dict(), os.path.join(result_dir, 'best.pt'))
        else:
            wait += 1
        log(f'epoch {epoch + 1:03d} | loss {tot / max(nb, 1):.4f} | val MAE {vm["mae_material"]:.4f} | '
            f'val ROC-AUC {vm["auc_material"]:.4f} | {time.time() - t0:.1f} s')
        if wait >= config.patience:
            log(f'early stop after epoch {epoch + 1}')
            break
    model.load_state_dict(best_state)
    return model, float(best), hist


def save_config(config, path):
    """Write the run configuration as JSON."""
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(asdict(config), f, indent=2)


def load_run(run_dir, device):
    """Model and grid statistics of a run folder (config.json, best.pt; train.py output or results/runs/...)."""
    with open(os.path.join(run_dir, 'config.json'), encoding='utf-8') as f:
        config = config_from_dict(json.load(f))
    config.n_classes = 1
    w = os.path.join(run_dir, 'best.pt')
    if not os.path.exists(w):
        sys.exit(f'{w} not found (for the runs of the paper other than the final CMoNet, run download_data.sh)')
    stats = None
    if config.use_grid:
        with open(config.norm_stats_file, encoding='utf-8') as f:
            stats = json.load(f)
    model = GraphElectrostaticModel(config).to(device)
    model.load_state_dict(torch.load(w, map_location=device))
    model.eval()
    return model, config, stats


def new_config(args):
    """Config with the paper's defaults for the final CMoNet and the options of train.py/tune.py."""
    c = Config()
    c.n_classes = 1
    c.fusion_type = args.fusion_type
    c.use_grid, c.use_graph = not args.no_grid, not args.no_graph
    c.use_volume, c.use_charge_embedding = not args.no_volume, not args.no_charge
    c.graph_dir, c.grid_dir = os.path.abspath(args.graph_dir), os.path.abspath(args.grid_dir)
    c.num_workers = args.num_workers
    if getattr(args, 'max_epochs', None):
        c.max_epochs = args.max_epochs
    if getattr(args, 'patience', None):
        c.patience = args.patience
    return c


def add_data_args(p):
    """Command-line options for the data (labels, split, groups, inputs, grid statistics) and the model variant."""
    p.add_argument('--label_file', required=True, help='CSV: id column (id/mof_id/coreid/name) and log10 K_H column')
    p.add_argument('--target_col', default=None, help='target column (default: first numeric column)')
    p.add_argument('--log10', action='store_true', help='the target column holds K_H; take log10')
    p.add_argument('--split_file', required=True, help='split.json with train, val, test ids (split_group.py)')
    p.add_argument('--group_file', default=None,
                   help='split_assignment.csv (id, group_id); default: every structure is its own group')
    p.add_argument('--graph_dir', default='data/graphs')
    p.add_argument('--grid_dir', default='data/grids')
    p.add_argument('--norm_stats_file', default=None,
                   help='grid statistics json of this split (default: computed from the training structures)')
    p.add_argument('--threshold', type=float, default=THRESHOLD,
                   help='hydrophilic when log10 K_H >= threshold (default -3)')
    p.add_argument('--fusion_type', default='gcca', choices=['gcca', 'gate', 'none'],
                   help='grid pooling: gcca (final CMoNet), gate, none (mean)')
    p.add_argument('--no_grid', action='store_true')
    p.add_argument('--no_graph', action='store_true')
    p.add_argument('--no_volume', action='store_true')
    p.add_argument('--no_charge', action='store_true')
    p.add_argument('--num_workers', type=int, default=2)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')


def prepare_data(args, log=print):
    """Targets, groups, split ids restricted to structures with inputs, and grid statistics."""
    target, col = read_targets(args.label_file, args.target_col, args.log10)
    sp = load_split(args.split_file)
    split = {'train': sp.train_ids, 'val': sp.val_ids, 'test': sp.test_ids}
    for k, v in split.items():
        nolab = [m for m in v if m not in target]
        if nolab:
            sys.exit(f'{len(nolab)} {k} structures have no target in {args.label_file}, e.g. {nolab[:3]}')
        keep, drop = available(v, args.graph_dir, args.grid_dir, not args.no_grid)
        if drop:
            log(f'{k}: {len(drop)} structures without input files are skipped, e.g. {drop[:3]}')
        split[k] = keep
    if not split['train'] or not split['val']:
        sys.exit('the training or validation set is empty')
    groups = read_groups(args.group_file, sum(split.values(), []))
    log(f'target {col} | train {len(split["train"])}, val {len(split["val"])}, test {len(split["test"])} structures')
    return target, groups, split
