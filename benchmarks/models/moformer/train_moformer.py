#!/usr/bin/env python3
"""Fine-tune the pretrained MOFormer Transformer for binary classification and report material-level metrics."""

from __future__ import annotations

import argparse
import csv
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
                             precision_score, recall_score)
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent / "MOFormer"))   # bundled MOFormer source
try:
    from model.transformer import Transformer
except ImportError:
    print("[STOP] could not import MOFormer from benchmarks/models/moformer/MOFormer")
    print("       (source: https://github.com/zcao0420/MOFormer)")
    raise


SMI_REGEX_PATTERN = (
    r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|"
    r"\/|:|~|@|\?|>>?|\*|\$|\%[0-9]{2}|[0-9]+)")


class MOFTokenizerLite:

    """Minimal MOFormer tokenizer (SMILES regex plus topology token)."""
    def __init__(self, vocab_file, max_length=512):
        """Read the MOFormer vocabulary."""
        self.vocab = {}
        with open(vocab_file, encoding="utf-8") as f:
            for i, line in enumerate(f):
                self.vocab[line.rstrip("\n")] = i
        self.max_length = max_length
        self.regex = __import__("re").compile(SMI_REGEX_PATTERN)
        for t in ("[PAD]", "[UNK]", "[CLS]", "[SEP]"):
            if t not in self.vocab:
                raise ValueError(f"{t} not in vocab: {vocab_file}")
        self.pad_id = self.vocab["[PAD]"]
        self.unk_id = self.vocab["[UNK]"]
        self.cls_id = self.vocab["[CLS]"]
        self.sep_id = self.vocab["[SEP]"]

    def _tokenize(self, text):
        """Tokens of a MOFid string (SMILES tokens, then topology and catenation)."""
        if "&&" not in text:
            raise ValueError(
                f"missing '&&'. Expected the `<smiles>&&<topo>.catN` format: "
                f"{text[:80]}")
        smiles, topo = text.split("&&", 1)
        smi_tokens = self.regex.findall(smiles)
        parts = topo.split(".")
        if len(parts) < 2:
            topo_tokens = parts[0].split(",")
        else:
            topo_tokens = parts[0].split(",") + [parts[1]]
        return smi_tokens + ["&&"] + topo_tokens

    def encode(self, text, max_length=None, truncation=True,
               padding="max_length"):
        """Token ids with start and end tokens, truncated and padded to max_length."""
        n = max_length or self.max_length
        ids = [self.vocab.get(t, self.unk_id) for t in self._tokenize(text)]
        ids = [self.cls_id] + ids + [self.sep_id]
        if truncation and len(ids) > n:
            ids = ids[:n - 1] + [self.sep_id]
        if padding == "max_length" and len(ids) < n:
            ids += [self.pad_id] * (n - len(ids))
        return ids


def set_seed(seed: int):
    """Seed Python, NumPy and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


class MOFidDataset(Dataset):

    """MOFormer CSV split with structure ids."""
    def __init__(self, csv_path, id_map_path, split_name, tokenizer):
        """MOFid strings, labels and ids of one set, tokenized once."""
        with open(csv_path, encoding="utf-8") as f:
            rows = [r for r in csv.reader(f) if r]
        self.mofid = [r[0] for r in rows]
        self.label = np.array([float(r[1]) for r in rows], dtype=np.int64)

        with open(id_map_path, encoding="utf-8") as f:
            m = [r for r in csv.DictReader(f) if r["split"] == split_name]
        m.sort(key=lambda r: int(r["row"]))
        self.ids = [r["coreid"] for r in m]
        if len(self.ids) != len(self.mofid):
            raise ValueError(
                f"{split_name}: id_map {len(self.ids)} rows vs csv {len(self.mofid)} rows")

        self.tokens = np.array([
            tokenizer.encode(s, max_length=512, truncation=True,
                             padding="max_length") for s in self.mofid])

    def __len__(self):
        """Number of structures."""
        return len(self.label)

    def __getitem__(self, i):
        """Token ids, label and id of one structure."""
        return (torch.LongTensor(self.tokens[i]),
                int(self.label[i]),
                self.ids[i])


def collate(batch):
    """Stack the token ids, labels and ids of a batch."""
    x = torch.stack([b[0] for b in batch])
    y = torch.LongTensor([b[1] for b in batch])
    ids = [b[2] for b in batch]
    return x, y, ids


class MOFormerClassifier(nn.Module):

    """MOFormer backbone with a binary classification head."""
    def __init__(self, backbone, d_model=512, dropout=0.1):
        """Pretrained MOFormer transformer with a prediction head on the first token."""
        super().__init__()
        self.transformer = backbone
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.Softplus(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 2),
        )

    def forward(self, x):
        """Outputs of the head."""
        seq = self.transformer(x)
        z = seq[:, 0, :]
        return self.head(z)


def load_pretrained(backbone, ckpt_path, verbose=True):
    """Load pretrained Transformer weights into the backbone."""
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model_state = backbone.state_dict()
    loaded, skipped = 0, []
    for name, param in state.items():
        if name not in model_state:
            skipped.append(name)
            continue
        if isinstance(param, nn.parameter.Parameter):
            param = param.data
        if model_state[name].shape != param.shape:
            skipped.append(f"{name} (shape)")
            continue
        model_state[name].copy_(param)
        loaded += 1
    if verbose:
        print(f"  pretrained weights  {loaded}/{len(state)} loaded"
              f"{', skipped ' + str(len(skipped)) if skipped else ''}")
    if loaded == 0:
        raise RuntimeError(
            "no pretrained weights were loaded. "
            "Check the checkpoint path and the Transformer arguments.")
    return backbone


def load_groups(path):
    """Read structure id -> group_id."""
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    cols = rows[0].keys()
    id_col = "coreid" if "coreid" in cols else "mof_id"
    return {r[id_col]: str(r["group_id"]) for r in rows}


def group_weights(ids, labels, groups):
    """Per-structure weight 1/n over (group_id, label) units."""
    from collections import Counter
    keys = [f"{groups.get(i, i)}__{int(l)}" for i, l in zip(ids, labels)]
    cnt = Counter(keys)
    return {i: 1.0 / cnt[k] for i, k in zip(ids, keys)}, keys


def per_class(y_true, y_pred, prefix=""):
    """Per-class precision, recall and F1."""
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
    """Structure- and material-level metrics on a loader."""
    model.eval()
    probs, labels, ids = [], [], []
    for x, y, cid in loader:
        p = torch.softmax(model(x.to(device)), dim=1)[:, 1]
        probs.append(p.cpu().numpy())
        labels.append(y.numpy())
        ids += list(cid)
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
    m["_probs"], m["_labels"], m["_ids"] = probs, labels, ids
    return m


def run(args, quiet=False):
    """Train with early stopping on validation material AUC and evaluate on test."""
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tok = MOFTokenizerLite(args.vocab_path, max_length=512)
    dsets, loaders = {}, {}
    for k in ("train", "val", "test"):
        dsets[k] = MOFidDataset(Path(args.data_dir) / f"{k}.csv",
                                Path(args.data_dir) / "id_map.csv", k, tok)
        loaders[k] = DataLoader(dsets[k], batch_size=args.batch_size,
                                shuffle=(k == "train"),
                                num_workers=args.num_workers,
                                collate_fn=collate,
                                pin_memory=(device.type == "cuda"))

    groups = load_groups(args.group_file)
    gw_map, tr_keys = group_weights(dsets["train"].ids,
                                    dsets["train"].label, groups)

    tr_lab = dsets["train"].label
    n_strong = int((tr_lab == 1).sum())
    n_weak = int((tr_lab == 0).sum())
    total = n_strong + n_weak
    cw = torch.tensor([total / (2 * n_weak), total / (2 * n_strong)],
                      dtype=torch.float32, device=device)

    if not quiet:
        print(f"Device: {device}   Run: {args.run_name}   seed: {args.seed}")
        print(f"  train {len(dsets['train'])} / val {len(dsets['val'])} "
              f"/ test {len(dsets['test'])}")
        print(f"  train units {len(set(tr_keys))}  "
              f"(weak {n_weak}, strong {n_strong})")
        print(f"  class weights [{cw[0]:.4f}, {cw[1]:.4f}]")

    backbone = Transformer(ntoken=args.ntoken, d_model=args.d_model,
                           nhead=args.nhead, d_hid=args.d_hid,
                           nlayers=args.nlayers, dropout=args.dropout)
    if args.pretrained:
        load_pretrained(backbone, args.pretrained, verbose=not quiet)
    elif not quiet:
        print("  [WARNING] training from random initialization (no --pretrained)")

    model = MOFormerClassifier(backbone, args.d_model, args.dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if not quiet:
        print(f"  trainable parameters {n_params:,}")

    head_params = list(model.head.parameters())
    base_params = list(model.transformer.parameters())
    optimizer = torch.optim.Adam(
        [{"params": base_params, "lr": args.lr * args.backbone_lr_mult},
         {"params": head_params, "lr": args.lr}],
        weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.max_epochs)
    criterion = nn.CrossEntropyLoss(reduction="none")

    best_auc, best_state, patience = -1.0, None, 0
    history = {"train_loss": [], "val_auc": []}

    for epoch in range(1, args.max_epochs + 1):
        model.train()
        num, den = 0.0, 0.0
        t0 = time.time()
        for x, y, cid in loaders["train"]:
            x, y = x.to(device), y.to(device)
            ell = criterion(model(x), y)
            gw = torch.tensor([gw_map[c] for c in cid],
                              dtype=torch.float32, device=device)
            w = cw[y] * gw
            loss = (w * ell).sum() / w.sum()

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
                  f"lr={scheduler.get_last_lr()[-1]:.2e} | "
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
        print(f"  Test AUC   {tm['auc_material']:10.4f}{tm['auc_structure']:11.4f}")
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
        print(f"    {'macro F1':10s} {'':10s} {'':9s} {tm['mat_f1_macro']:9.4f}")

    outdir = Path(args.result_dir) / args.run_name
    outdir.mkdir(parents=True, exist_ok=True)
    result = {
        "run_name": args.run_name, "model": "MOFormer", "seed": args.seed,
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
        "pretrained": args.pretrained,
        "hyperparameters": {
            "lr": args.lr, "weight_decay": args.weight_decay,
            "batch_size": args.batch_size, "dropout": args.dropout,
            "backbone_lr_mult": args.backbone_lr_mult,
            "max_epochs": args.max_epochs, "patience": args.patience},
    }
    (outdir / "results.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    (outdir / "history.json").write_text(json.dumps(history, indent=2),
                                         encoding="utf-8")
    with open(outdir / "test_predictions.csv", "w", newline="",
              encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["mof_id", "group_id", "y_true", "y_pred_proba"])
        for i, mid in enumerate(tm["_ids"]):
            w.writerow([mid, groups.get(mid, mid), int(tm["_labels"][i]),
                        f"{tm['_probs'][i]:.10g}"])
    if not quiet:
        print(f"results saved: {outdir}/results.json")
    return best_auc, result


def get_parser():
    """Command-line options."""
    p = argparse.ArgumentParser(
        description="Fine-tune MOFormer under the CMoNet protocol",
        formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--run_name", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data_dir", default="data/benchmark/moformer")
    p.add_argument("--group_file",
                   default="data/splits/split_assignment.csv")
    p.add_argument("--result_dir", default="results/benchmark/moformer")
    p.add_argument("--vocab_path", default=str(Path(__file__).resolve().parent / "MOFormer/tokenizer/vocab_full.txt"))
    p.add_argument("--pretrained",
                   default=str(Path(__file__).resolve().parent / "MOFormer/ckpt/pretraining/model_transformer_14.pth"),
                   help="pretrained MOFormer backbone (from the MOFormer repository); empty string = random initialization")
    p.add_argument("--ntoken", type=int, default=4021)
    p.add_argument("--d_model", type=int, default=512)
    p.add_argument("--nhead", type=int, default=8)
    p.add_argument("--d_hid", type=int, default=512)
    p.add_argument("--nlayers", type=int, default=6)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--backbone_lr_mult", type=float, default=0.2,
                   help="learning-rate multiplier for the backbone (the original MOFormer also lowers it)")
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--max_epochs", type=int, default=50)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--num_workers", type=int, default=2)
    return p


if __name__ == "__main__":
    sys.exit(0 if run(get_parser().parse_args())[0] > -1 else 1)
