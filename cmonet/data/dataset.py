"""Dataset, collate function and DataLoader construction for graph + grid + volume inputs.

Grid input (0.5 A grids made by scripts/generate_grids.py):
  <grid_dir>/<id>.npz : grid float32 (4,n1,n2,n3) raw values, accessible bool (n1,n2,n3)
  -> accessible points (x - mu_c) / sigma_c with split-wise train statistics, inaccessible points 0
  -> pad every axis at the end to a multiple of patch_size (padded points = inaccessible, value 0)
  -> 5x5x5 patches in C order (p1, p2, p3); keep only patches with >= 1 accessible point (valid tokens)
  -> patch target = channel mean over the accessible points of the patch (normalised values)
Collate pads the token axis to the largest number of valid tokens IN THE BATCH and builds token_mask (B, Tmax).
use_grid=False: grid files are neither checked (_filter) nor read (__getitem__).
"""
import csv
import hashlib
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


@dataclass
class SplitData:
    train_ids: List[str]
    val_ids: List[str]
    test_ids: List[str]


def load_labels(label_file: str):
    """Read the label file (columns mof_id/id/name and label/target/y) -> {id: {'label': int}}."""
    labels = {}
    if label_file.endswith('.json'):
        with open(label_file, 'r', encoding='utf-8') as f:
            raw = json.load(f)
        for k, v in raw.items():
            labels[str(k)] = {'label': int(v['label'] if isinstance(v, dict) else v)}
        return labels

    with open(label_file, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        key_cols = [c for c in reader.fieldnames if c.lower() in ('mof_id', 'id', 'name')]
        label_cols = [c for c in reader.fieldnames if c.lower() in ('label', 'target', 'y')]
        if not key_cols or not label_cols:
            raise ValueError('label_file must contain mof_id/id/name and label/target/y columns')
        for row in reader:
            labels[str(row[key_cols[0]])] = {'label': int(row[label_cols[0]])}
    return labels


def load_groups(group_file: str) -> Dict[str, int]:
    """Read structure id -> group_id."""
    groups: Dict[str, int] = {}
    with open(group_file, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        id_cols = [c for c in reader.fieldnames
                   if c.lower() in ('coreid', 'mof_id', 'id', 'name')]
        g_cols = [c for c in reader.fieldnames if c.lower() in ('group_id', 'group')]
        if not id_cols or not g_cols:
            raise ValueError(
                f"group_file must contain an id column (coreid/mof_id/id/name) and "
                f"group_id; found {reader.fieldnames}")
        for row in reader:
            groups[str(row[id_cols[0]])] = int(row[g_cols[0]])
    return groups


def load_split(split_file: str) -> SplitData:
    """Read train/val/test ids from a split JSON."""
    with open(split_file, 'r', encoding='utf-8') as f:
        split = json.load(f)
    return SplitData(train_ids=list(split['train']), val_ids=list(split['val']), test_ids=list(split['test']))


def ids_sha256(ids) -> str:
    """SHA-256 of the sorted structure ids (records which structures the grid statistics come from)."""
    return hashlib.sha256('\n'.join(sorted(ids)).encode()).hexdigest()


# ----------------------------------------------------------------- grid -> tokens
def patchify(grid: np.ndarray, acc: np.ndarray, patch: int):
    """grid (C,n1,n2,n3) already normalised with inaccessible = 0, acc bool (n1,n2,n3).
    Returns tokens (T,C,p,p,p) of valid patches, targets (T,C), patch index (T,) in C order of all patches."""
    c = grid.shape[0]
    n = np.array(acc.shape)
    m = -(-n // patch)
    if (m * patch != n).any():
        g = np.zeros((c, *(m * patch)), dtype=np.float32)
        a = np.zeros(tuple(m * patch), dtype=bool)
        g[:, :n[0], :n[1], :n[2]] = grid
        a[:n[0], :n[1], :n[2]] = acc
    else:
        g, a = grid, acc
    g = g.reshape(c, m[0], patch, m[1], patch, m[2], patch).transpose(1, 3, 5, 0, 2, 4, 6)
    g = g.reshape(-1, c, patch, patch, patch)                      # (P, C, p, p, p), C order of (p1,p2,p3)
    a = a.reshape(m[0], patch, m[1], patch, m[2], patch).transpose(0, 2, 4, 1, 3, 5).reshape(-1, patch ** 3)
    cnt = a.sum(axis=1)
    valid = np.nonzero(cnt > 0)[0]
    tok = np.ascontiguousarray(g[valid], dtype=np.float32)
    # inaccessible points are 0, so sum / count = mean over accessible points
    tgt = (tok.reshape(len(valid), c, patch ** 3).sum(axis=2) / cnt[valid, None]).astype(np.float32)
    return tok, tgt, valid


class GraphElectrostaticDataset(Dataset):
    """Loads one structure: graph (.npz), grid tokens (if use_grid), volume and label."""
    def __init__(self, mof_ids, labels, graph_dir, grid_dir, groups=None, use_grid=True,
                 norm_stats=None, patch_size=5):
        """Structures, labels, input folders and the grid statistics used for standardization."""
        self.mof_ids = list(mof_ids)
        self.labels = labels
        self.groups = groups or {}
        self.graph_dir = graph_dir
        self.grid_dir = grid_dir
        self.use_grid = bool(use_grid)
        self.patch = int(patch_size)
        if self.use_grid:
            if norm_stats is None:
                raise ValueError('the grids need norm_stats (grid statistics of the training structures)')
            self.mu = np.asarray(norm_stats['mean'], dtype=np.float32).reshape(-1, 1, 1, 1)
            self.sd = np.asarray(norm_stats['std'], dtype=np.float32).reshape(-1, 1, 1, 1)

    def __len__(self):
        """Number of structures."""
        return len(self.mof_ids)

    def _load_graph(self, mof_id):
        """Read the crystal graph of one structure (.npz) and check its arrays."""
        path = os.path.join(self.graph_dir, f'{mof_id}.npz')
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        g = np.load(path, allow_pickle=False)
        required = ['atom_fea', 'charges', 'nbr_fea', 'nbr_fea_idx', 'volume']
        missing = [k for k in required if k not in g]
        if missing:
            raise KeyError(f'{path} missing keys: {missing}')
        if g['atom_fea'].shape[0] != g['charges'].shape[0]:
            raise ValueError(f'{mof_id}: atom count != charge count')
        return {
            'atom_fea': g['atom_fea'].astype(np.float32),
            'charges': g['charges'].astype(np.float32),
            'nbr_fea': g['nbr_fea'].astype(np.float32),
            'nbr_fea_idx': g['nbr_fea_idx'].astype(np.int64),
            'volume': np.array([float(g['volume'])], dtype=np.float32),
        }

    def load_grid(self, mof_id):
        """-> normalised grid (C,n1,n2,n3) with inaccessible = 0, accessible mask."""
        z = np.load(os.path.join(self.grid_dir, f'{mof_id}.npz'), allow_pickle=False)
        acc = z['accessible']
        grid = np.where(acc[None], (z['grid'].astype(np.float32) - self.mu) / self.sd, np.float32(0.0))
        return grid.astype(np.float32), acc

    def __getitem__(self, idx):
        """Graph, grid tokens (if the grid is used), volume, label and group of one structure."""
        mof_id = self.mof_ids[idx]
        graph = self._load_graph(mof_id)
        item = {
            'mof_id': mof_id,
            'atom_fea': graph['atom_fea'],
            'charges': graph['charges'],
            'nbr_fea': graph['nbr_fea'],
            'nbr_fea_idx': graph['nbr_fea_idx'],
            'volume': graph['volume'],
            'label': int(self.labels[mof_id]['label']),
            'group_id': int(self.groups.get(mof_id, -1)),
        }
        if self.use_grid:
            grid, acc = self.load_grid(mof_id)
            tok, tgt, _ = patchify(grid, acc, self.patch)
            item['grid_tokens'] = tok
            item['patch_target'] = tgt
        return item


def collate_graph_electrostatic(batch, pad_to=None, packed=True):
    """Batch variable-size crystal graphs together with variable-length grid token sets and labels.
    token_mask (B, Tmax) with Tmax = max valid tokens in this batch (pad_to: fixed Tmax, tests only).
    packed=True : grid = (N, C, p, p, p), the valid patches of all structures concatenated in (structure, token)
                  order (= the order of token_mask.nonzero()); no padded patch is materialised.
    packed=False: grid = (B, Tmax, C, p, p, p) zero-padded (tests only)."""
    atom_fea_list, charge_list, nbr_fea_list, nbr_idx_list = [], [], [], []
    crystal_atom_idx_list = []
    volume_list, label_list = [], []
    group_list = []
    mof_ids = []
    atom_offset = 0
    for crystal_id, item in enumerate(batch):
        atom_fea = torch.as_tensor(item['atom_fea'], dtype=torch.float32)
        charges = torch.as_tensor(item['charges'], dtype=torch.float32)
        nbr_fea = torch.as_tensor(item['nbr_fea'], dtype=torch.float32)
        nbr_idx = torch.as_tensor(item['nbr_fea_idx'], dtype=torch.long)
        n_atoms = atom_fea.shape[0]
        atom_fea_list.append(atom_fea)
        charge_list.append(charges)
        nbr_fea_list.append(nbr_fea)
        nbr_idx_list.append(nbr_idx + atom_offset)
        crystal_atom_idx_list.append(torch.full((n_atoms,), crystal_id, dtype=torch.long))
        volume_list.append(torch.as_tensor(item['volume'], dtype=torch.float32))
        label_list.append(int(item['label']))
        group_list.append(int(item.get('group_id', -1)))
        mof_ids.append(item['mof_id'])
        atom_offset += n_atoms
    out = {
        'mof_id': mof_ids,
        'atom_fea': torch.cat(atom_fea_list, dim=0),
        'charges': torch.cat(charge_list, dim=0),
        'nbr_fea': torch.cat(nbr_fea_list, dim=0),
        'nbr_fea_idx': torch.cat(nbr_idx_list, dim=0),
        'crystal_atom_idx': torch.cat(crystal_atom_idx_list, dim=0),
        'volume': torch.stack(volume_list, dim=0),
        'label': torch.as_tensor(label_list, dtype=torch.long),
        'group_id': torch.as_tensor(group_list, dtype=torch.long),
    }
    if 'grid_tokens' in batch[0]:
        lens = [it['grid_tokens'].shape[0] for it in batch]
        tmax = max(max(lens), 1) if pad_to is None else int(pad_to)
        c, p = batch[0]['grid_tokens'].shape[1], batch[0]['grid_tokens'].shape[2]
        B = len(batch)
        target = torch.zeros((B, tmax, c), dtype=torch.float32)
        mask = torch.zeros((B, tmax), dtype=torch.bool)
        for i, it in enumerate(batch):
            L = lens[i]
            if L:
                target[i, :L] = torch.from_numpy(it['patch_target'])
                mask[i, :L] = True
        if packed:
            tokens = torch.from_numpy(np.concatenate([it['grid_tokens'] for it in batch], axis=0))
        else:
            tokens = torch.zeros((B, tmax, c, p, p, p), dtype=torch.float32)
            for i, it in enumerate(batch):
                if lens[i]:
                    tokens[i, :lens[i]] = torch.from_numpy(it['grid_tokens'])
        out.update(grid=tokens, token_mask=mask, patch_target=target, patch_mask=mask.clone())
    return out


def load_norm_stats(path, train_ids, val_ids, test_ids):
    """Load split-wise grid statistics and assert they come from exactly this split's train structures (T5)."""
    with open(path, 'r', encoding='utf-8') as f:
        st = json.load(f)
    tr = set(st['train_ids'])
    assert tr == set(train_ids), f'{path}: statistics were not computed from this split\'s train ids'
    assert st['train_ids_sha256'] == ids_sha256(train_ids), f'{path}: train id hash mismatch'
    assert not (tr & set(val_ids)), f'{path}: val ids in statistics'
    assert not (tr & set(test_ids)), f'{path}: test ids in statistics'
    return st


def create_dataloaders(config, return_datasets=False) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Build train/val/test loaders and per-(group, label) loss weights."""
    labels = load_labels(config.label_file)
    split = load_split(config.split_file)
    groups = load_groups(config.group_file)
    use_grid = bool(config.use_grid)
    ext = '.npz'

    def _filter(ids):
        """Keep the structures that have a label, a graph and (if used) a grid file."""
        kept = []
        for mof_id in ids:
            g = os.path.join(config.graph_dir, f'{mof_id}.npz')
            ok = mof_id in labels and os.path.exists(g)
            if ok and use_grid:
                ok = os.path.exists(os.path.join(config.grid_dir, f'{mof_id}{ext}'))
            if ok:
                kept.append(mof_id)
        return kept

    train_ids = _filter(split.train_ids)
    val_ids = _filter(split.val_ids)
    test_ids = _filter(split.test_ids)
    missing_g = [m for m in train_ids + val_ids + test_ids if m not in groups]
    if missing_g:
        raise KeyError(
            f"{len(missing_g)} structures are not in group_file "
            f"({config.group_file}); e.g. {missing_g[:3]}")

    norm_stats = None
    if use_grid:
        if not config.norm_stats_file:
            raise ValueError('norm_stats_file is required when the grid is used')
        norm_stats = load_norm_stats(config.norm_stats_file, split.train_ids, split.val_ids, split.test_ids)

    def ds(ids):
        """Dataset of the given structures with the shared settings."""
        return GraphElectrostaticDataset(ids, labels, config.graph_dir, config.grid_dir, groups,
                                         use_grid=use_grid,
                                         norm_stats=norm_stats, patch_size=config.patch_size)
    train_ds, val_ds, test_ds = ds(train_ids), ds(val_ids), ds(test_ids)
    kwargs = dict(num_workers=config.num_workers, pin_memory=config.pin_memory,
                  collate_fn=collate_graph_electrostatic)
    if config.num_workers > 0:
        kwargs['persistent_workers'] = bool(getattr(config, 'persistent_workers', True))
        kwargs['prefetch_factor'] = int(getattr(config, 'prefetch_factor', 2))
    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True, **kwargs)
    val_loader = DataLoader(val_ds, batch_size=config.batch_size, shuffle=False, **kwargs)
    test_loader = DataLoader(test_ds, batch_size=config.batch_size, shuffle=False, **kwargs)

    counts: Dict[Tuple[int, int], int] = {}
    for m in train_ids:
        k = (groups[m], int(labels[m]['label']))
        counts[k] = counts.get(k, 0) + 1
    train_loader.group_weight = {k: 1.0 / c for k, c in counts.items()}
    if return_datasets:
        return train_loader, val_loader, test_loader, (train_ds, val_ds, test_ds)
    return train_loader, val_loader, test_loader
