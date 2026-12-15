#!/usr/bin/env python3
"""Train the original CGCNN (txie-93/cgcnn) under the evaluation protocol of CMoNet.

Nothing inside the cgcnn package is modified (CIFData, collate_pool and CrystalGraphConvNet are imported as they are).
Only three parts follow the CMoNet protocol, so that the comparison is between architectures, not protocols:
  1. data split: the group-based split.json instead of a random ratio
  2. loss: NLLLoss weighted by class weight x (duplicate group, class) weight
  3. evaluation: material level, i.e. probabilities averaged within each (group, class) unit

Usage
    python train_cgcnn.py --run_name cgcnn_s22 --seed 22
    python train_cgcnn.py --run_name cgcnn_s22 --seed 22 \\
        --atom_fea_len 128 --n_conv 4 --h_fea_len 256 --n_h 2 \\
        --lr 3e-4 --weight_decay 1e-3 --batch_size 128
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (roc_auc_score, accuracy_score, f1_score,
                             precision_score, recall_score, confusion_matrix)
from torch.utils.data import DataLoader, Subset

# the cgcnn repository must be importable
try:
    from cgcnn.data import CIFData, collate_pool
    from cgcnn.model import CrystalGraphConvNet
except ImportError:
    print("[STOP] the cgcnn package could not be imported.")
    print("       Put the CGCNN repository next to this file")
    print("       or add it to PYTHONPATH:")
    print("         git clone https://github.com/txie-93/cgcnn.git")
    print("         PYTHONPATH=.:cgcnn python train_cgcnn.py ...")
    raise


# ════════════════════════════════════════════════════════════════
# 0. graph cache
# ════════════════════════════════════════════════════════════════
class CachedCIFData(CIFData):
    """Same output as CIFData, but the neighbour list is read from disk
         instead of recomputed. Atom features and the Gaussian expansion are
         reconstructed on the fly; both are cheap.
    """

    def __init__(self, root_dir, cache_dir, **kw):
        """CGCNN data set that reads stored neighbour lists instead of the CIF files."""
        super().__init__(root_dir, **kw)
        self.cache_dir = Path(cache_dir)
        meta_path = self.cache_dir / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"{meta_path} not found; run cache_graphs.py first")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

        # a cache built with other settings would silently give wrong graphs: always compare
        for k, v in (("radius", self.radius),
                     ("max_num_nbr", self.max_num_nbr)):
            if abs(float(meta[k]) - float(v)) > 1e-9:
                raise ValueError(
                    f"cache {k}={meta[k]} differs from the current value {v}; "
                    "rerun cache_graphs.py with the same settings")

        # lookup table so atom features are one fancy-index away
        zs = sorted(self.ari._embedding.keys())
        dim = len(self.ari.get_atom_fea(zs[0]))
        lut = np.zeros((max(zs) + 1, dim), dtype=np.float32)
        for z in zs:
            lut[z] = self.ari.get_atom_fea(z)
        self._lut = lut

    def __getitem__(self, idx):
        """Inputs, target and id of one structure."""
        cif_id, target = self.id_prop_data[idx]
        d = np.load(self.cache_dir / f"{cif_id}.npz")
        atom_fea = torch.Tensor(self._lut[d["atomic_numbers"]])
        nbr_fea = torch.Tensor(self.gdf.expand(d["nbr_dist"]))
        nbr_fea_idx = torch.LongTensor(d["nbr_fea_idx"].astype(np.int64))
        target = torch.Tensor([float(target)])
        return (atom_fea, nbr_fea, nbr_fea_idx), target, cif_id


# ════════════════════════════════════════════════════════════════
# 1. reproducibility
# ════════════════════════════════════════════════════════════════
def set_seed(seed: int):
    """Seed Python, NumPy and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


# ════════════════════════════════════════════════════════════════
# 2. duplicate groups
# ════════════════════════════════════════════════════════════════
def load_groups(path: str):
    """map each structure id to its duplicate group."""
    import csv
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{path} is empty")
    cols = rows[0].keys()
    id_col = "coreid" if "coreid" in cols else "mof_id"
    if id_col not in cols or "group_id" not in cols:
        raise ValueError(f"{path} has no '{id_col}' or 'group_id' column; "
                         f"columns: {list(cols)}")
    return {r[id_col]: str(r["group_id"]) for r in rows}


def group_weights(ids, labels, groups):
    """weight 1/n for each structure, n = size of its (group, label) unit.
    """
    from collections import Counter
    keys = [f"{groups.get(i, i)}__{int(l)}" for i, l in zip(ids, labels)]
    cnt = Counter(keys)
    return np.array([1.0 / cnt[k] for k in keys], dtype=np.float64), keys


# ════════════════════════════════════════════════════════════════
# 3. metrics (same definitions as CMoNet)
# ════════════════════════════════════════════════════════════════
def per_class(y_true, y_pred, prefix=""):
    """Precision, recall and F1-score of each class."""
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


@torch.no_grad()
def evaluate(model, loader, device, groups):
    """structure-level and material-level metrics; probabilities are
         averaged within a unit before scoring.
    """
    model.eval()
    probs, labels, ids = [], [], []
    for inputs, target, cif_ids in loader:
        x = [inputs[0].to(device), inputs[1].to(device),
             inputs[2].to(device), [c.to(device) for c in inputs[3]]]
        out = model(*x)                       # log-softmax
        p = torch.exp(out)[:, 1]              # probability of class 1
        probs.append(p.cpu().numpy())
        labels.append(target.view(-1).numpy())
        ids += list(cif_ids)
    probs = np.concatenate(probs)
    labels = np.concatenate(labels).astype(int)

    m = {
        "auc_structure": float(roc_auc_score(labels, probs)),
        "accuracy_structure": float(accuracy_score(labels, probs >= 0.5)),
        "f1_weighted_structure": float(
            f1_score(labels, probs >= 0.5, average="weighted")),
        "n_structures": int(len(labels)),
    }

    keys = np.array([f"{groups.get(i, i)}__{l}" for i, l in zip(ids, labels)])
    uniq = np.unique(keys)
    g_prob = np.array([probs[keys == k].mean() for k in uniq])
    g_label = np.array([labels[keys == k][0] for k in uniq])
    g_pred = (g_prob >= 0.5).astype(int)

    m.update({
        "auc_material": float(roc_auc_score(g_label, g_prob)),
        "accuracy_material": float(accuracy_score(g_label, g_pred)),
        "f1_weighted_material": float(
            f1_score(g_label, g_pred, average="weighted")),
        "n_materials": int(len(uniq)),
    })
    m.update(per_class(g_label, g_pred, prefix="mat_"))
    m["_probs"] = probs
    m["_labels"] = labels
    m["_ids"] = ids
    m["_keys"] = keys
    return m


# ════════════════════════════════════════════════════════════════
# 4. training
# ════════════════════════════════════════════════════════════════
def build(args, dataset, device):
    """The original CGCNN model; only its arguments are set here."""
    structures, _, _ = dataset[0]
    orig_atom_fea_len = structures[0].shape[-1]
    nbr_fea_len = structures[1].shape[-1]
    model = CrystalGraphConvNet(
        orig_atom_fea_len, nbr_fea_len,
        atom_fea_len=args.atom_fea_len,
        n_conv=args.n_conv,
        h_fea_len=args.h_fea_len,
        n_h=args.n_h,
        classification=True,
    ).to(device)
    return model


def run(args, quiet=False):
    """Train CGCNN on one split and evaluate it."""
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- data ----
    if args.graph_cache:
        dataset = CachedCIFData(args.data_root, args.graph_cache)
    else:
        dataset = CIFData(args.data_root)
    id_list = [dataset.id_prop_data[i][0] for i in range(len(dataset))]
    pos = {mid: i for i, mid in enumerate(id_list)}

    split = json.loads(Path(args.split_file).read_text(encoding="utf-8"))
    idx = {k: [pos[m] for m in split[k]] for k in ("train", "val", "test")}
    groups = load_groups(args.group_file)

    loaders = {}
    for k in ("train", "val", "test"):
        loaders[k] = DataLoader(
            Subset(dataset, idx[k]),
            batch_size=args.batch_size,
            shuffle=(k == "train"),
            num_workers=args.num_workers,
            collate_fn=collate_pool,
            pin_memory=(device.type == "cuda"),
        )

    # --- weights of the training set ----
    tr_ids = [id_list[i] for i in idx["train"]]
    tr_lab = np.array([float(dataset.id_prop_data[i][1])
                       for i in idx["train"]]).astype(int)
    gw_arr, tr_keys = group_weights(tr_ids, tr_lab, groups)
    gw_map = {mid: w for mid, w in zip(tr_ids, gw_arr)}

    n_strong = int((tr_lab == 1).sum())
    n_weak = int((tr_lab == 0).sum())
    total = n_strong + n_weak
    cw = torch.tensor([total / (2 * n_weak), total / (2 * n_strong)],
                      dtype=torch.float32, device=device)

    if not quiet:
        print(f"Device: {device}   Run: {args.run_name}   seed: {args.seed}")
        print(f"  train {len(idx['train'])} / val {len(idx['val'])} "
              f"/ test {len(idx['test'])}")
        print(f"  train units {len(set(tr_keys))}  "
              f"(weak {n_weak}, strong {n_strong})")
        print(f"  class weights [{cw[0]:.4f}, {cw[1]:.4f}]")
        print(f"  graph cache   {args.graph_cache or 'not used (CIFs parsed on every access)'}")
        n_par = sum(p.numel() for p in build(args, dataset, device).parameters()
                    if p.requires_grad)
        print(f"  trainable parameters {n_par:,}")

    model = build(args, dataset, device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr,
                                 weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.max_epochs)
    # reduction='none' and an explicit weighted mean: the original CGCNN averages nn.NLLLoss() directly,
    # here each sample is weighted by class weight x group weight
    criterion = nn.NLLLoss(reduction="none")

    best_auc, best_state, patience = -1.0, None, 0
    history = {"train_loss": [], "val_auc": []}

    for epoch in range(1, args.max_epochs + 1):
        model.train()
        num, den = 0.0, 0.0
        t0 = time.time()
        for inputs, target, cif_ids in loaders["train"]:
            x = [inputs[0].to(device), inputs[1].to(device),
                 inputs[2].to(device), [c.to(device) for c in inputs[3]]]
            y = target.view(-1).long().to(device)
            out = model(*x)
            ell = criterion(out, y)                       # (B,)

            gw = torch.tensor([gw_map[c] for c in cif_ids],
                              dtype=torch.float32, device=device)
            w = cw[y] * gw                                # class x group
            loss = (w * ell).sum() / w.sum()              # weighted mean

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

            num += float((w * ell).sum().item())
            den += float(w.sum().item())
        scheduler.step()
        train_loss = num / max(den, 1e-12)

        vm = evaluate(model, loaders["val"], device, groups)
        history["train_loss"].append(train_loss)
        history["val_auc"].append(vm["auc_material"])

        if not quiet:
            print(f"Epoch {epoch:03d} | loss={train_loss:.4f} | "
                  f"val_auc={vm['auc_material']:.4f} | "
                  f"lr={scheduler.get_last_lr()[0]:.2e} | "
                  f"{time.time()-t0:.1f}s")

        if vm["auc_material"] > best_auc:
            best_auc = vm["auc_material"]
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= args.patience:
                if not quiet:
                    print(f"Early stopping after epoch {epoch}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    tm = evaluate(model, loaders["test"], device, groups)

    if not quiet:
        print(f"\nBest val AUC (material-level): {best_auc:.4f}")
        print(f"{'':13s}{'material':>10s}{'structure':>11s}")
        print(f"  Test AUC   {tm['auc_material']:10.4f}"
              f"{tm['auc_structure']:11.4f}")
        print(f"  Test Acc   {tm['accuracy_material']:10.4f}"
              f"{tm['accuracy_structure']:11.4f}")
        print(f"  Test F1    {tm['f1_weighted_material']:10.4f}"
              f"{tm['f1_weighted_structure']:11.4f}")
        print(f"  n          {tm['n_materials']:10d}{tm['n_structures']:11d}")
        print()
        print("  per class (material)")
        print(f"    {'':10s} {'precision':>10s} {'recall':>9s} {'F1':>9s} {'n':>6s}")
        for nm, ko in (("weak", "weak (0)"), ("strong", "strong (1)")):
            print(f"    {ko:10s} {tm[f'mat_precision_{nm}']:10.4f} "
                  f"{tm[f'mat_recall_{nm}']:9.4f} {tm[f'mat_f1_{nm}']:9.4f} "
                  f"{tm[f'mat_support_{nm}']:6d}")
        print(f"    {'macro F1':10s} {'':10s} {'':9s} "
              f"{tm['mat_f1_macro']:9.4f}")

    # --- save ----
    outdir = Path(args.result_dir) / args.run_name
    outdir.mkdir(parents=True, exist_ok=True)

    result = {
        "run_name": args.run_name,
        "model": "CGCNN",
        "seed": args.seed,
        "auc_material": round(tm["auc_material"], 4),
        "accuracy_material": round(tm["accuracy_material"], 4),
        "f1_weighted_material": round(tm["f1_weighted_material"], 4),
        "f1_macro_material": round(tm["mat_f1_macro"], 4),
        "n_materials": tm["n_materials"],
        "per_class_material": {
            c: {k: (round(tm[f"mat_{k}_{c}"], 4) if k != "support"
                    else tm[f"mat_support_{c}"])
                for k in ("precision", "recall", "f1", "support")}
            for c in ("weak", "strong")},
        "auc_structure": round(tm["auc_structure"], 4),
        "accuracy_structure": round(tm["accuracy_structure"], 4),
        "f1_weighted_structure": round(tm["f1_weighted_structure"], 4),
        "n_structures": tm["n_structures"],
        "n_params": int(n_params),
        "best_val_auc_material": round(best_auc, 4),
        "hyperparameters": {
            "atom_fea_len": args.atom_fea_len, "n_conv": args.n_conv,
            "h_fea_len": args.h_fea_len, "n_h": args.n_h,
            "lr": args.lr, "weight_decay": args.weight_decay,
            "batch_size": args.batch_size,
            "max_epochs": args.max_epochs, "patience": args.patience},
    }
    (outdir / "results.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    (outdir / "history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8")
    # keep the weights of the selected (best validation) epoch
    if best_state is not None:
        torch.save(best_state, outdir / "best.pt")

    import csv as _csv
    with open(outdir / "test_predictions.csv", "w", newline="",
              encoding="utf-8") as f:
        w = _csv.writer(f)
        w.writerow(["mof_id", "group_id", "y_true", "y_pred_proba"])
        for i, mid in enumerate(tm["_ids"]):
            w.writerow([mid, groups.get(mid, mid),
                        int(tm["_labels"][i]), f"{tm['_probs'][i]:.10g}"])

    if not quiet:
        print(f"results saved: {outdir}/results.json")
    return best_auc, result


def get_parser():
    """Command-line options."""
    p = argparse.ArgumentParser(
        description="Train stock CGCNN under the CMoNet protocol",
        formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--run_name", required=True)
    p.add_argument("--seed", type=int, default=42,
                   help="seed of weight initialization, shuffling and dropout")
    # data
    p.add_argument("--data_root", default="data/inputs/bench/cgcnn_root")
    p.add_argument("--split_file",
                   default="data/splits/split_group/cv5_folds/split_fold0.json")
    p.add_argument("--group_file",
                   default="data/groups/groups.csv")
    p.add_argument("--result_dir", default="results")
    p.add_argument("--graph_cache", default=None,
                   help="cache folder made by cache_graphs.py (much faster: the CIFs are not parsed again)")
    # CGCNN architecture (original arguments)
    p.add_argument("--atom_fea_len", type=int, default=64)
    p.add_argument("--n_conv", type=int, default=3)
    p.add_argument("--h_fea_len", type=int, default=128)
    p.add_argument("--n_h", type=int, default=1)
    # training
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--max_epochs", type=int, default=300)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--num_workers", type=int, default=2)
    return p


if __name__ == "__main__":
    sys.exit(0 if run(get_parser().parse_args())[0] > -1 else 1)
