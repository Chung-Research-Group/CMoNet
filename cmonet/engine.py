"""Training, evaluation and prediction of CMoNet on user data (used by train.py, tune.py and predict.py).

Two tasks on any per-structure property:
- regression: a numeric target, SmoothL1 loss (beta 1);
- classification: class labels (any strings or integers, two or more classes), cross-entropy loss with class weights
  that balance the classes.
Same model, grid handling and optimizer as the final CMoNet of the paper (paper/training/train_paper.py): the masked
patch auxiliary loss, AdamW with a cosine schedule, gradient clipping 1. Every structure is weighted by the inverse size
of its unit, so each unit counts once. A unit ("material") is one group of duplicate structures
(--group_file) and, when classes exist, one class within the group; its prediction is the mean over its structures.

The paper setting is regression of log10 K_H of water with --threshold -3 (class hydrophilic when log10 K_H >= -3):
the threshold splits the groups into units by class and gives classification metrics, and the epoch is chosen by
the material-level validation ROC-AUC of the predicted log10 K_H.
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

THRESHOLD = -3.0   # paper: hydrophilic when log10 K_H >= -3
ID_COLS = ('id', 'mof_id', 'coreid', 'name')
# hyperparameters of the final CMoNet (GCCA) on split 1 of the paper (configs/regression/params_runs/group/best_gcca_fold0.json)
PAPER_PARAMS = ROOT / 'configs/regression/params_runs/group/best_gcca_fold0.json'


# ----------------------------------------------------------------- task
class Task:
    """What is predicted: kind ('regression' or 'classification'), name (prefix of the output columns), threshold
    (regression: optional class boundary; classification: turns a numeric column into two classes), classes (class
    names; classification, or regression with a threshold), select_by (epoch selection: 'auc', 'mae' or 'f1'),
    target_mean and target_std (regression with --standardize_target: the model learns (target - mean) / std of the
    training set and its outputs are converted back to the original unit)."""

    def __init__(self, kind='regression', name='target', threshold=None, classes=None, select_by=None,
                 target_mean=None, target_std=None):
        """Set the task; select_by defaults to 'auc' when classes exist, else 'mae'."""
        self.kind, self.name, self.threshold = kind, name, threshold
        self.target_mean, self.target_std = target_mean, target_std
        if classes is None and kind == 'regression' and threshold is not None:
            classes = ['below', 'above']
        self.classes = list(classes) if classes is not None else None
        self.select_by = select_by or ('auc' if self.classes else 'mae')
        if self.select_by == 'auc' and not self.classes:
            sys.exit('--select_by auc needs classes: --threshold for regression, or --task classification')
        if self.select_by == 'mae' and kind != 'regression':
            sys.exit('--select_by mae is for regression')

    @property
    def n_out(self):
        """Number of model outputs."""
        return len(self.classes) if self.kind == 'classification' else 1

    def scale(self, y):
        """Target in the unit the model learns (standardized when target_std is set)."""
        return (y - self.target_mean) / self.target_std if self.target_std else y

    def unscale(self, y):
        """Model output in the original unit of the target."""
        return y * self.target_std + self.target_mean if self.target_std else y

    def cls(self, value):
        """Class index of a target value (0 when the task has no classes)."""
        if self.kind == 'classification':
            return int(value)
        return int(value >= self.threshold) if self.threshold is not None else 0

    def to_dict(self):
        """JSON form (task.json of a run)."""
        return dict(task=self.kind, target_name=self.name, threshold=self.threshold, classes=self.classes,
                    select_by=self.select_by, target_mean=self.target_mean, target_std=self.target_std)

    @classmethod
    def from_dict(cls, d):
        """Task from task.json."""
        return cls(d['task'], d['target_name'], d.get('threshold'), d.get('classes'), d.get('select_by'),
                   d.get('target_mean'), d.get('target_std'))


# runs of the paper have no task.json: regression of log10 K_H, hydrophilic when >= -3
PAPER_TASK = dict(task='regression', target_name='log10_KH', threshold=THRESHOLD,
                  classes=['hydrophobic', 'hydrophilic'], select_by='auc')


def make_task(args, target_col, classes=None):
    """Task from the command-line options and the classes of the labels; the output name defaults to the target
    column."""
    name = args.target_name or ('log10_' + target_col if args.log10 else target_col)
    name = ''.join(c if c.isalnum() or c in '_-.' else '_' for c in str(name)).strip('_') or 'target'
    return Task(args.task, name, args.threshold, classes, args.select_by)


# ----------------------------------------------------------------- inputs
def read_targets(label_file, target_col=None, log10=False, task_kind='regression', threshold=None, classes=None):
    """Label CSV -> ({id: target}, target column, class names). The id column is one of id/mof_id/coreid/name; the
    target column is --target_col or the first other column (the first numeric one for regression).
    Regression: float targets (log10=True takes log10 of the column). Classification: class indices; the classes are
    the sorted distinct labels, or 'below'/'above' --threshold for a numeric column, or the given class names
    (those of a trained model)."""
    df = pd.read_csv(label_file)
    id_col = next((c for c in df.columns if c.lower() in ID_COLS), None)
    if id_col is None:
        sys.exit(f'{label_file}: no id column ({"/".join(ID_COLS)}); found {list(df.columns)}')
    if target_col is None:
        cand = [c for c in df.columns if c != id_col and
                (task_kind == 'classification' or pd.api.types.is_numeric_dtype(df[c]))]
        if not cand:
            sys.exit(f'{label_file}: no target column; found {list(df.columns)}')
        target_col = cand[0]
    if target_col not in df.columns:
        sys.exit(f'{label_file}: column {target_col} not found; found {list(df.columns)}')
    df[id_col] = df[id_col].astype(str)
    if df[id_col].duplicated().any():
        sys.exit(f'{label_file}: duplicated ids')
    bad = df[id_col][df[target_col].isna()].tolist()
    if bad:
        sys.exit(f'{label_file}: {len(bad)} missing targets, e.g. {bad[:3]}')
    if task_kind == 'classification' and threshold is None:
        lab = df[target_col].astype(str)
        classes = list(classes) if classes is not None else sorted(lab.unique(), key=_natural)
        unknown = sorted(set(lab) - set(classes))
        if unknown:
            sys.exit(f'{label_file}: labels {unknown[:5]} are not among the classes {classes}')
        if len(classes) < 2:
            sys.exit(f'{label_file}: classification needs at least two classes; found {classes}')
        idx = {c: i for i, c in enumerate(classes)}
        return dict(zip(df[id_col], lab.map(idx).astype(int))), target_col, classes
    try:
        t = df[target_col].astype(float)
    except ValueError:
        sys.exit(f'{label_file}: column {target_col} is not numeric (for class labels use --task classification)')
    if log10:
        if (t <= 0).any():
            sys.exit(f'{label_file}: --log10 needs positive values in {target_col}')
        t = np.log10(t)
    if task_kind == 'classification':                 # numeric column split at the threshold
        return dict(zip(df[id_col], (t >= threshold).astype(int))), target_col, list(classes or ['below', 'above'])
    return dict(zip(df[id_col], t.astype(float))), target_col, classes


def _natural(x):
    """Sort key: numbers by value, then strings."""
    try:
        return (0, float(x), '')
    except ValueError:
        return (1, 0.0, x)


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


def make_loader(ids, target, groups, config, stats, shuffle, task):
    """DataLoader of the given structures; the class of each structure (0 without classes or target) is the label."""
    labels = {m: {'label': task.cls(target[m]) if m in target else 0} for m in ids}
    ds = GraphElectrostaticDataset(ids, labels, config.graph_dir, config.grid_dir, groups, use_grid=config.use_grid,
                                   norm_stats=stats, patch_size=config.patch_size)
    kw = dict(num_workers=config.num_workers, pin_memory=torch.cuda.is_available(),
              collate_fn=collate_graph_electrostatic)
    if config.num_workers > 0:
        kw['prefetch_factor'] = 2
    return DataLoader(ds, batch_size=config.batch_size, shuffle=shuffle, **kw)


def predict_loader(model, loader, device, task):
    """Predictions of the model for every structure of a loader: id, group_id and 'pred' (regression) or the class
    probabilities 'prob_<k>' (classification)."""
    model.eval()
    ids, groups, outs = [], [], []
    with torch.no_grad():
        for batch in loader:
            out = model(**model_inputs(batch, device)).float()
            if task.kind == 'classification':
                out = torch.softmax(out, dim=-1)
            outs.append(out.cpu().numpy().reshape(len(batch['mof_id']), -1))
            ids.extend(batch['mof_id'])
            groups.extend(batch['group_id'].cpu().numpy().tolist())
    o = np.concatenate(outs) if outs else np.zeros((0, task.n_out))
    d = pd.DataFrame(dict(id=ids, group_id=groups))
    if task.kind == 'classification':
        for k in range(task.n_out):
            d[f'prob_{k}'] = o[:, k]
    else:
        d['pred'] = task.unscale(o[:, 0])
    return d


def reg_metrics(t, p, threshold=None, classes=('below', 'above')):
    """Regression metrics; with a threshold also the classification metrics of true and predicted targets
    (classes: names of the classes below and above the threshold)."""
    t, p = np.asarray(t, float), np.asarray(p, float)
    out = dict(mae=float(np.mean(np.abs(p - t))), rmse=float(np.sqrt(np.mean((p - t) ** 2))))
    if len(t) > 1 and np.var(t) > 0:
        out['r2'] = float(1 - np.sum((p - t) ** 2) / np.sum((t - t.mean()) ** 2))
        out['spearman'] = float(spearmanr(t, p).correlation)
    if threshold is None:
        return out
    y, yh = (t >= threshold).astype(int), (p >= threshold).astype(int)
    out.update(accuracy=float(accuracy_score(y, yh)))
    if len(np.unique(y)) == 2:
        out.update(auc=float(roc_auc_score(y, p)), mcc=float(matthews_corrcoef(y, yh)),
                   f1_weighted=float(f1_score(y, yh, average='weighted')),
                   **{f'recall_{classes[1]}': float(recall_score(y, yh, zero_division=0)),
                      f'recall_{classes[0]}': float(recall_score(1 - y, 1 - yh, zero_division=0))})
    else:
        out['auc'] = float('nan')
    return out


def cls_metrics(y, prob, classes):
    """Classification metrics of true class indices y and class probabilities prob (n x K)."""
    y, prob = np.asarray(y, int), np.asarray(prob, float)
    yh = prob.argmax(axis=1)
    K = len(classes)
    out = dict(accuracy=float(accuracy_score(y, yh)), mcc=float(matthews_corrcoef(y, yh)) if len(y) > 1 else float('nan'),
               f1_macro=float(f1_score(y, yh, average='macro', labels=range(K), zero_division=0)),
               f1_weighted=float(f1_score(y, yh, average='weighted', labels=range(K), zero_division=0)))
    present = np.unique(y)
    if len(present) < 2:
        out['auc'] = float('nan')
    elif K == 2:
        out['auc'] = float(roc_auc_score(y, prob[:, 1]))
    else:                                   # one-vs-rest, mean over the classes present
        out['auc'] = float(np.mean([roc_auc_score(y == k, prob[:, k]) for k in present]))
    for k, c in enumerate(classes):
        out[f'recall_{c}'] = float(recall_score(y == k, yh == k, zero_division=0)) if (y == k).any() else float('nan')
    return out


def evaluate(pred, target, task):
    """Structure- and material-level metrics of predict_loader output. Returns (metrics, per-structure frame with
    id, group_id, y_true (when classes exist), <name>_true and <name>_pred or the class probabilities)."""
    d = pred.copy()
    n = task.name
    if task.kind == 'classification':
        pc = [f'prob_{k}' for k in range(task.n_out)]
        d['y_true'] = d['id'].map(target).astype(int)
        m = d.groupby(['group_id', 'y_true'], as_index=False)[pc].mean()
        res = {f'{k}_material': v for k, v in cls_metrics(m.y_true, m[pc].values, task.classes).items()}
        res.update({f'{k}_structure': v for k, v in cls_metrics(d.y_true, d[pc].values, task.classes).items()})
        d[f'{n}_true'] = [task.classes[k] for k in d.y_true]
        d[f'{n}_pred'] = [task.classes[k] for k in d[pc].values.argmax(axis=1)]
        d = d.rename(columns={f'prob_{k}': f'prob_{c}' for k, c in enumerate(task.classes)})
    else:
        d['true'] = d['id'].map(target)
        keys = ['group_id']
        if task.threshold is not None:
            d['y_true'] = (d['true'] >= task.threshold).astype(int)
            keys.append('y_true')
        m = d.groupby(keys, as_index=False)[['true', 'pred']].mean()
        res = {f'{k}_material': v for k, v in reg_metrics(m.true, m.pred, task.threshold, task.classes).items()}
        res.update({f'{k}_structure': v for k, v in reg_metrics(d.true, d.pred, task.threshold, task.classes).items()})
        d = d.rename(columns={'true': f'{n}_true', 'pred': f'{n}_pred'})
    res.update(n_materials=int(len(m)), n_structures=int(len(d)))
    return res, d


def output_columns(d, task):
    """Columns of test_predictions.csv."""
    cols = ['id', 'group_id'] + (['y_true'] if 'y_true' in d else []) + [f'{task.name}_true', f'{task.name}_pred']
    if task.kind == 'classification':
        cols += [f'prob_{c}' for c in task.classes]
    return d[cols]


def train_model(config, target, groups, split_ids, stats, device, task, result_dir=None, log=print):
    """Train one model. Returns (model, best validation score, history). With result_dir, best.pt is written there."""
    tr, va = split_ids['train'], split_ids['val']
    train_loader = make_loader(tr, target, groups, config, stats, True, task)
    val_loader = make_loader(va, target, groups, config, stats, False, task)
    counts = {}
    for m in tr:
        k = (groups[m], task.cls(target[m]))
        counts[k] = counts.get(k, 0) + 1
    gw = {k: 1.0 / c for k, c in counts.items()}
    select_by = task.select_by
    if task.kind == 'classification':
        n_units = np.bincount([c for _, c in counts], minlength=task.n_out).astype(float)
        if (n_units == 0).any():
            sys.exit(f'classes without training structures: {[task.classes[k] for k in np.where(n_units == 0)[0]]}')
        cw = n_units.sum() / (task.n_out * n_units)          # each class counts equally
        gw = {k: v * cw[k[1]] for k, v in gw.items()}
        crit = nn.CrossEntropyLoss(reduction='none')
    else:
        crit = nn.SmoothL1Loss(reduction='none', beta=1.0)
    if select_by == 'auc' and len({task.cls(target[m]) for m in va}) < 2:
        select_by = 'mae' if task.kind == 'regression' else 'f1'
        log(f'validation set has one class only: epochs are selected by the validation {select_by}')

    model = GraphElectrostaticModel(config).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=config.max_epochs, eta_min=1e-6)
    best, best_state, wait = -np.inf, None, 0
    shown = ['mae', 'auc'] if task.kind == 'regression' and task.classes else (
        ['mae'] if task.kind == 'regression' else ['auc', 'f1_macro', 'accuracy'])
    hist = {'train_loss': [], 'val_score': [], 'lr': [], **{f'val_{k}_material': [] for k in shown}}
    for epoch in range(config.max_epochs):
        t0 = time.time()
        model.train()
        tot, nb = 0.0, 0
        for batch in train_loader:
            opt.zero_grad(set_to_none=True)
            out = model(**model_inputs(batch, device), return_aux=True)
            if task.kind == 'classification':
                pred = out['logits'].float()
                y = torch.as_tensor([target[m] for m in batch['mof_id']], dtype=torch.long, device=device)
            else:
                pred = out['logits'].float().squeeze(-1)
                y = torch.as_tensor([task.scale(target[m]) for m in batch['mof_id']], dtype=torch.float32,
                                    device=device)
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
        vm, _ = evaluate(predict_loader(model, val_loader, device, task), target, task)
        score = {'auc': vm.get('auc_material'), 'f1': vm.get('f1_macro_material'),
                 'mae': -vm['mae_material'] if 'mae_material' in vm else None}[select_by]
        score = -np.inf if score is None or np.isnan(score) else score
        hist['train_loss'].append(tot / max(nb, 1))
        hist['val_score'].append(float(score))
        for k in shown:
            hist[f'val_{k}_material'].append(vm[f'{k}_material'])
        hist['lr'].append(sched.get_last_lr()[0])
        if score > best or best_state is None:
            best, wait = score, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if result_dir:
                torch.save(model.state_dict(), os.path.join(result_dir, 'best.pt'))
        else:
            wait += 1
        log(f'epoch {epoch + 1:03d} | loss {tot / max(nb, 1):.4f} | ' +
            ' | '.join(f'val {k} {vm[k + "_material"]:.4f}' for k in shown) + f' | {time.time() - t0:.1f} s')
        if wait >= config.patience:
            log(f'early stop after epoch {epoch + 1}')
            break
    model.load_state_dict(best_state)
    return model, float(best), hist


def save_config(config, path):
    """Write the run configuration as JSON."""
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(asdict(config), f, indent=2)


def save_task(task, run_dir):
    """Write task.json of a run."""
    with open(os.path.join(run_dir, 'task.json'), 'w', encoding='utf-8') as f:
        json.dump(task.to_dict(), f, indent=2)


def load_task(run_dir):
    """Task of a run folder; the runs of the paper (no task.json) are regression of log10 K_H at threshold -3."""
    f = os.path.join(run_dir, 'task.json')
    if os.path.exists(f):
        with open(f, encoding='utf-8') as fh:
            return Task.from_dict(json.load(fh))
    return Task.from_dict(PAPER_TASK)


def load_run(run_dir, device):
    """Model, config, grid statistics and task of a run folder (config.json, best.pt, task.json; train.py output or
    results/runs/...)."""
    with open(os.path.join(run_dir, 'config.json'), encoding='utf-8') as f:
        config = config_from_dict(json.load(f))
    task = load_task(run_dir)
    config.n_classes = task.n_out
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
    return model, config, stats, task


def new_config(args, task):
    """Config with the paper's defaults for the final CMoNet and the options of train.py/tune.py."""
    c = Config()
    c.n_classes = task.n_out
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
    p.add_argument('--label_file', required=True, help='CSV: id column (id/mof_id/coreid/name) and the target column')
    p.add_argument('--target_col', default=None,
                   help='target column (default: the first other column; the first numeric one for regression)')
    p.add_argument('--task', default='regression', choices=['regression', 'classification'],
                   help='regression of a numeric target, or classification of class labels')
    p.add_argument('--target_name', default=None,
                   help='prefix of the output columns, <name>_true and <name>_pred (default: the target column name)')
    p.add_argument('--log10', action='store_true', help='take log10 of the target column (positive values)')
    p.add_argument('--split_file', required=True, help='split.json with train, val, test ids (split_group.py)')
    p.add_argument('--group_file', default=None,
                   help='split_assignment.csv (id, group_id); default: every structure is its own group')
    p.add_argument('--graph_dir', default='data/graphs')
    p.add_argument('--grid_dir', default='data/grids')
    p.add_argument('--norm_stats_file', default=None,
                   help='grid statistics json of this split (default: computed from the training structures)')
    p.add_argument('--threshold', type=float, default=None,
                   help='class boundary of a numeric target (class "above" when target >= threshold). Regression: '
                        'units per class, classification metrics, epoch selection by ROC-AUC (paper: -3 for '
                        'log10 K_H). Classification: makes two classes from a numeric column')
    p.add_argument('--standardize_target', action='store_true',
                   help='regression: learn (target - mean) / std of the training set; predictions are converted '
                        'back to the original unit (use for targets far from order 1)')
    p.add_argument('--select_by', default=None, choices=['auc', 'mae', 'f1'],
                   help='epoch selection by a material-level validation metric: auc (ROC-AUC; default with classes), '
                        'mae (default for regression without --threshold) or f1 (macro F1)')
    p.add_argument('--fusion_type', default='gcca', choices=['gcca', 'gate', 'none'],
                   help='grid pooling: gcca (final CMoNet), gate, none (mean)')
    p.add_argument('--no_grid', action='store_true')
    p.add_argument('--no_graph', action='store_true')
    p.add_argument('--no_volume', action='store_true')
    p.add_argument('--no_charge', action='store_true')
    p.add_argument('--num_workers', type=int, default=2)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')


def prepare_data(args, log=print):
    """Task, targets, groups and split ids restricted to structures with inputs."""
    if args.task == 'classification' and args.select_by == 'mae':
        sys.exit('--select_by mae is for regression')
    if args.task == 'classification' and args.standardize_target:
        sys.exit('--standardize_target is for regression')
    target, col, classes = read_targets(args.label_file, args.target_col, args.log10, args.task, args.threshold)
    task = make_task(args, col, classes if args.task == 'classification' else None)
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
    log(f'{task.kind} of {col} (output columns {task.name}_*)' +
        (f', classes {task.classes}' if task.classes else '') +
        f' | train {len(split["train"])}, val {len(split["val"])}, test {len(split["test"])} structures')
    if args.standardize_target:
        t = np.array([target[m] for m in split['train']], float)
        task.target_mean, task.target_std = float(t.mean()), float(t.std())
        if not task.target_std > 0:
            sys.exit('--standardize_target: the training targets are all equal')
        log(f'target standardized with the training set: mean {task.target_mean:.4g}, std {task.target_std:.4g}')
    if task.classes:
        cnt = np.bincount([task.cls(target[m]) for m in split['train']], minlength=len(task.classes))
        log('training structures per class: ' + ', '.join(f'{c} {n}' for c, n in zip(task.classes, cnt)))
    return task, target, groups, split
