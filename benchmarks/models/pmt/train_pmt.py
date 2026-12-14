#!/usr/bin/env python3
"""Fine-tune PMTransformer for binary classification with class and duplicate-group weighted loss."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (roc_auc_score, accuracy_score, f1_score,
                             precision_score, recall_score)

try:
    import moftransformer
    from moftransformer.modules import objectives
except ImportError:
    print("[STOP] could not import moftransformer.")
    print("       conda activate <PMTransformer environment>")
    raise


def load_groups(path):
    """Read structure id -> group_id."""
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    cols = rows[0].keys()
    id_col = "coreid" if "coreid" in cols else "mof_id"
    return {r[id_col]: str(r["group_id"]) for r in rows}


def build_weights(split_json, label_json, groups):
    """Class weights and per-structure group weights for training."""
    labels = json.loads(Path(label_json).read_text(encoding="utf-8"))
    labels = {k.replace(".cif", ""): int(v) for k, v in labels.items()}
    ids = list(labels)

    keys = [f"{groups.get(i, i)}__{labels[i]}" for i in ids]
    cnt = Counter(keys)
    gw = {i: 1.0 / cnt[k] for i, k in zip(ids, keys)}

    n_strong = sum(1 for v in labels.values() if v == 1)
    n_weak = sum(1 for v in labels.values() if v == 0)
    total = n_strong + n_weak
    cw = [total / (2 * n_weak), total / (2 * n_strong)]
    return cw, gw, len(set(keys)), n_weak, n_strong


def make_patched_classification(cw, gw, verbose=True):
    """Return a classification objective using class x group weighted cross-entropy."""
    def compute_classification(pl_module, batch):
        infer = pl_module.infer(batch)
        logits, binary = pl_module.classification_head(infer["cls_feats"])
        labels = torch.LongTensor(batch["target"]).to(logits.device)
        assert len(labels.shape) == 1

        cif_ids = infer["cif_id"]
        cw_t = torch.tensor(cw, dtype=torch.float32, device=logits.device)
        gw_t = torch.tensor([gw.get(c, 1.0) for c in cif_ids],
                            dtype=torch.float32, device=logits.device)

        if binary:
            logits = logits.squeeze(dim=-1)
            ell = F.binary_cross_entropy_with_logits(
                input=logits, target=labels.float(), reduction="none")
        else:
            ell = F.cross_entropy(logits, labels, reduction="none")

        w = cw_t[labels] * gw_t
        loss = (w * ell).sum() / w.sum()

        ret = {
            "cif_id": infer["cif_id"],
            "cls_feats": infer["cls_feats"],
            "classification_loss": loss,
            "classification_logits": logits,
            "classification_labels": labels,
        }

        phase = "train" if pl_module.training else "val"
        _loss = getattr(pl_module, f"{phase}_classification_loss")(
            ret["classification_loss"])
        _acc = getattr(pl_module, f"{phase}_classification_accuracy")(
            ret["classification_logits"], ret["classification_labels"])
        if pl_module.write_log:
            pl_module.log(f"classification/{phase}/loss", _loss, sync_dist=True)
            pl_module.log(f"classification/{phase}/accuracy", _acc, sync_dist=True)
        return ret

    if verbose:
        print(f"  loss patched  class weights [{cw[0]:.4f}, {cw[1]:.4f}] x group weights")
    return compute_classification


def per_class(y, pred, prefix=""):
    out = {}
    for cls, name in ((0, "weak"), (1, "strong")):
        out[f"{prefix}precision_{name}"] = float(
            precision_score(y, pred, pos_label=cls, zero_division=0))
        out[f"{prefix}recall_{name}"] = float(
            recall_score(y, pred, pos_label=cls, zero_division=0))
        out[f"{prefix}f1_{name}"] = float(
            f1_score(y, pred, pos_label=cls, zero_division=0))
        out[f"{prefix}support_{name}"] = int((np.asarray(y) == cls).sum())
    out[f"{prefix}f1_macro"] = float(f1_score(y, pred, average="macro"))
    return out


def evaluate_predictions(ids, y, prob, groups):
    y = np.asarray(y).astype(int)
    prob = np.asarray(prob)
    m = {
        "auc_structure": float(roc_auc_score(y, prob)),
        "accuracy_structure": float(accuracy_score(y, prob >= 0.5)),
        "f1_weighted_structure": float(
            f1_score(y, prob >= 0.5, average="weighted")),
        "n_structures": int(len(y)),
    }
    keys = np.array([f"{groups.get(i, i)}__{l}" for i, l in zip(ids, y)])
    uniq = np.unique(keys)
    g_prob = np.array([prob[keys == k].mean() for k in uniq])
    g_true = np.array([y[keys == k][0] for k in uniq])
    g_pred = (g_prob >= 0.5).astype(int)
    m.update({
        "auc_material": float(roc_auc_score(g_true, g_prob)),
        "accuracy_material": float(accuracy_score(g_true, g_pred)),
        "f1_weighted_material": float(
            f1_score(g_true, g_pred, average="weighted")),
        "n_materials": int(len(uniq)),
    })
    m.update(per_class(g_true, g_pred, prefix="mat_"))
    return m


def main() -> int:
    p = argparse.ArgumentParser(
        description="Fine-tune PMTransformer under the CMoNet protocol",
        formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--run_name", required=True)
    p.add_argument("--seed", type=int, default=22)
    p.add_argument("--root_dataset", default="data/benchmark/pmt_prepared")
    p.add_argument("--downstream", default="hydrophobicity")
    p.add_argument("--group_file",
                   default="data/splits/split_assignment.csv")
    p.add_argument("--result_dir", default="results/benchmark/pmtransformer")
    p.add_argument("--log_dir", default="logs/pmtransformer")
    p.add_argument("--load_path", default="pmtransformer.ckpt",
                   help="pretrained PMTransformer checkpoint (MOFTransformer release)")
    p.add_argument("--max_epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--per_gpu_batchsize", type=int, default=8)
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--devices", default="auto",
                   help="'auto', an integer (e.g. 1), or comma-separated GPU ids (e.g. 0,1)")
    p.add_argument("--test_only", action="store_true")
    args = p.parse_args()

    if isinstance(args.devices, str) and args.devices != "auto":
        if "," in args.devices:
            args.devices = [int(x) for x in args.devices.split(",") if x.strip()]
        else:
            args.devices = int(args.devices)

    root = Path(args.root_dataset)
    for split in ("train", "val", "test"):
        f = root / f"{split}_{args.downstream}.json"
        if not f.exists():
            print(f"[STOP] {f} not found.")
            print("       run prepare_pmt_cifs.py --stage post first")
            return 2

    groups = load_groups(args.group_file)
    cw, gw, n_units, n_weak, n_strong = build_weights(
        root / f"train_{args.downstream}.json",
        root / f"train_{args.downstream}.json", groups)

    print(f"Run: {args.run_name}   seed: {args.seed}")
    for split in ("train", "val", "test"):
        d = json.loads((root / f"{split}_{args.downstream}.json")
                       .read_text(encoding="utf-8"))
        c = Counter(int(v) for v in d.values())
        tot = sum(c.values())
        print(f"  {split:5s} {tot:5d}  " +
              "  ".join(f"{k}:{v} ({100*v/tot:.1f}%)" for k, v in sorted(c.items())))
    print(f"  train units {n_units}  (weak {n_weak}, strong {n_strong})")
    print(f"  class weights [{cw[0]:.4f}, {cw[1]:.4f}]")

    ckpt = Path(args.load_path)
    if not ckpt.exists():
        print(f"[STOP] pretrained weights not found: {ckpt}")
        return 2
    print(f"  pretrained  {ckpt}  ({ckpt.stat().st_size/1e6:.0f} MB)")

    objectives.compute_classification = make_patched_classification(cw, gw)

    log_dir = Path(args.log_dir) / args.run_name
    log_dir.mkdir(parents=True, exist_ok=True)

    print()
    moftransformer.run(
        root_dataset=str(root),
        downstream=args.downstream,
        log_dir=str(log_dir),
        load_path=str(ckpt),
        max_epochs=args.max_epochs,
        batch_size=args.batch_size,
        per_gpu_batchsize=args.per_gpu_batchsize,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        n_classes=2,
        num_workers=args.num_workers,
        devices=args.devices,
        seed=args.seed,
        test_only=args.test_only,
        loss_names={"classification": 1, "regression": 0},
        exp_name=args.run_name,
    )

    print()
    print("Training finished. Run predict_pmt.py to produce predictions.")
    print(f"  checkpoints: {log_dir}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
