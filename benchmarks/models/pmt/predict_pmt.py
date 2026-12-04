#!/usr/bin/env python3
"""Predict with a fine-tuned PMTransformer checkpoint and compute structure- and material-level test metrics."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import (roc_auc_score, accuracy_score, f1_score,
                             precision_score, recall_score)

try:
    import moftransformer
except ImportError:
    print("[STOP] could not import moftransformer.")
    raise

from train_pmt import load_groups, per_class


def find_checkpoint(log_dir: Path):
    """Locate best.ckpt under a log directory."""
    cands = sorted(log_dir.rglob("*.ckpt"), key=lambda p: p.stat().st_mtime)
    if not cands:
        return None
    best = [c for c in cands if "last" not in c.name.lower()]
    return (best or cands)[-1]


def _logit_columns(keys):
    return [k for k in keys
            if k.startswith("classification_logits")
            and not k.endswith("_index")]


def _parse_vec(v):
    v = str(v).strip()
    v = re.sub(r"^tensor\(|\)$", "", v).strip()
    if v.startswith("[") and v.endswith("]"):
        inner = v[1:-1]
        return np.array([float(x) for x in re.split(r"[,\s]+", inner.strip())
                         if x.strip()], dtype=float)
    return np.array([float(v)], dtype=float)


def softmax_pos(row, keys):
    cols = _logit_columns(keys)
    if not cols:
        raise KeyError(f"classification_logits column not found. Columns: {keys}")
    if len(cols) >= 2:
        z = np.array([float(row[c]) for c in cols], dtype=float)
    else:
        z = _parse_vec(row[cols[0]])
        if z.size == 1:
            return float(1.0 / (1.0 + np.exp(-z[0])))
    z = z - z.max()
    e = np.exp(z)
    return float(e[1] / e.sum())


def main() -> int:
    p = argparse.ArgumentParser(
        description="Predict with a trained PMTransformer and evaluate",
        formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--run_name", required=True)
    p.add_argument("--seed", type=int, default=22)
    p.add_argument("--root_dataset", default="data/benchmark/pmt_prepared")
    p.add_argument("--downstream", default="hydrophobicity")
    p.add_argument("--log_dir", default="logs/pmtransformer")
    p.add_argument("--checkpoint", default=None,
                   help="if omitted, searched automatically under <log_dir>/<run_name>/")
    p.add_argument("--group_file",
                   default="data/splits/split_assignment.csv")
    p.add_argument("--result_dir", default="results/benchmark/pmtransformer")
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--devices", default="auto",
                   help="'auto', an integer (e.g. 1), or comma-separated GPU ids (e.g. 0,1)")
    args = p.parse_args()

    if isinstance(args.devices, str) and args.devices != "auto":
        if "," in args.devices:
            args.devices = [int(x) for x in args.devices.split(",") if x.strip()]
        else:
            args.devices = int(args.devices)

    log_dir = Path(args.log_dir) / args.run_name
    ckpt = Path(args.checkpoint) if args.checkpoint else find_checkpoint(log_dir)
    if ckpt is None or not ckpt.exists():
        print(f"[STOP] checkpoint not found: {log_dir}")
        print("       specify it with --checkpoint")
        return 2
    print(f"checkpoint  {ckpt}")

    save_dir = Path(args.result_dir) / args.run_name
    save_dir.mkdir(parents=True, exist_ok=True)

    import copy
    import torch
    import pytorch_lightning as pl
    from moftransformer.config import config as _default_config
    from moftransformer.datamodules.datamodule import Datamodule
    from moftransformer.modules.module import Module
    from moftransformer.modules.module_utils import set_task
    from moftransformer.utils.validation import get_valid_config

    cfg = copy.deepcopy(_default_config())
    cfg.update({
        "root_dataset": args.root_dataset,
        "downstream": args.downstream,
        "load_path": str(ckpt),
        "n_classes": 2,
        "loss_names": {"classification": 1, "regression": 0},
        "num_workers": args.num_workers,
        "devices": 1,
        "num_nodes": 1,
        "test_only": True,
        "visualize": False,
        "split": "test",
        "log_dir": str(save_dir),
        "seed": args.seed,
    })
    cfg = get_valid_config(cfg)

    pl.seed_everything(args.seed)
    model = Module(cfg)
    model.eval()
    dm = Datamodule(cfg)
    dm.setup("test")
    set_task(model)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    def _to_dev(b):
        out = {}
        for k, v in b.items():
            if torch.is_tensor(v):
                out[k] = v.to(device)
            elif isinstance(v, (list, tuple)) and v and torch.is_tensor(v[0]):
                out[k] = [x.to(device) for x in v]
            else:
                out[k] = v
        return out

    ids, ys, logit_list = [], [], []
    with torch.no_grad():
        for batch in dm.test_dataloader():
            b = _to_dev(batch)
            infer = model.infer(b)
            raw, binary = model.classification_head(infer["cls_feats"])
            lg = raw.detach().float().cpu()
            if binary:
                lg = lg.squeeze(dim=-1)
            lb = torch.LongTensor(b["target"]).cpu()
            ids += list(infer["cif_id"])
            ys.append(lb.numpy())
            logit_list.append(lg.numpy())

    y = np.concatenate(ys).astype(int)
    logits = np.concatenate(logit_list)
    print(f"predictions {len(ids)} rows,  logit shape {logits.shape}")

    if logits.ndim == 1 or logits.shape[-1] == 1:
        prob = 1.0 / (1.0 + np.exp(-logits.reshape(-1)))
    else:
        z = logits - logits.max(axis=1, keepdims=True)
        e = np.exp(z)
        prob = e[:, 1] / e.sum(axis=1)

    with open(save_dir / "raw_logits.csv", "w", newline="",
              encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["cif_id", "y_true", "logit", "prob"])
        for i, mid in enumerate(ids):
            lg = logits[i] if logits.ndim == 1 else logits[i].tolist()
            w.writerow([mid, int(y[i]), lg, f"{prob[i]:.10g}"])

    print(f"  probability range  min {prob.min():.4f}  median {np.median(prob):.4f}  "
          f"max {prob.max():.4f}  unique {len(np.unique(np.round(prob,6)))}")
    if len(np.unique(np.round(prob, 6))) < 5:
        print("  [WARNING] probabilities are nearly constant. Check the column parsing.")

    groups = load_groups(args.group_file)

    m = {
        "auc_structure": float(roc_auc_score(y, prob)),
        "accuracy_structure": float(accuracy_score(y, prob >= 0.5)),
        "f1_weighted_structure": float(
            f1_score(y, prob >= 0.5, average="weighted")),
        "n_structures": int(len(y)),
    }
    gk = np.array([f"{groups.get(i, i)}__{l}" for i, l in zip(ids, y)])
    uniq = np.unique(gk)
    g_prob = np.array([prob[gk == k].mean() for k in uniq])
    g_true = np.array([y[gk == k][0] for k in uniq])
    g_pred = (g_prob >= 0.5).astype(int)
    m.update({
        "auc_material": float(roc_auc_score(g_true, g_prob)),
        "accuracy_material": float(accuracy_score(g_true, g_pred)),
        "f1_weighted_material": float(
            f1_score(g_true, g_pred, average="weighted")),
        "n_materials": int(len(uniq)),
    })
    m.update(per_class(g_true, g_pred, prefix="mat_"))

    print()
    print(f"{'':13s}{'material':>10s}{'structure':>11s}")
    print(f"  Test AUC   {m['auc_material']:10.4f}{m['auc_structure']:11.4f}")
    print(f"  Test Acc   {m['accuracy_material']:10.4f}"
          f"{m['accuracy_structure']:11.4f}")
    print(f"  Test F1    {m['f1_weighted_material']:10.4f}"
          f"{m['f1_weighted_structure']:11.4f}")
    print(f"  n          {m['n_materials']:10d}{m['n_structures']:11d}")
    print()
    print("  per class (material)")
    print(f"    {'':10s} {'precision':>10s} {'recall':>9s} {'F1':>9s} {'n':>6s}")
    for nm, ko in (("weak", "weak (0)"), ("strong", "strong (1)")):
        print(f"    {ko:10s} {m[f'mat_precision_{nm}']:10.4f} "
              f"{m[f'mat_recall_{nm}']:9.4f} {m[f'mat_f1_{nm}']:9.4f} "
              f"{m[f'mat_support_{nm}']:6d}")
    print(f"    {'macro F1':10s} {'':10s} {'':9s} {m['mat_f1_macro']:9.4f}")

    n_params = None
    try:
        import torch
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)
        sd = sd.get("state_dict", sd)
        n_params = int(sum(v.numel() for v in sd.values()
                           if hasattr(v, "numel")))
    except Exception:
        pass

    result = {
        "run_name": args.run_name,
        "model": "PMTransformer",
        "seed": args.seed,
        "auc_material": round(m["auc_material"], 4),
        "accuracy_material": round(m["accuracy_material"], 4),
        "f1_weighted_material": round(m["f1_weighted_material"], 4),
        "f1_macro_material": round(m["mat_f1_macro"], 4),
        "n_materials": m["n_materials"],
        "per_class_material": {
            c: {k: (round(m[f"mat_{k}_{c}"], 4) if k != "support"
                    else m[f"mat_support_{c}"])
                for k in ("precision", "recall", "f1", "support")}
            for c in ("weak", "strong")},
        "auc_structure": round(m["auc_structure"], 4),
        "accuracy_structure": round(m["accuracy_structure"], 4),
        "f1_weighted_structure": round(m["f1_weighted_structure"], 4),
        "n_structures": m["n_structures"],
        "n_params": n_params,
        "checkpoint": str(ckpt),
    }
    (save_dir / "results.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    with open(save_dir / "test_predictions.csv", "w", newline="",
              encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["mof_id", "group_id", "y_true", "y_pred_proba"])
        for i, mid in enumerate(ids):
            w.writerow([mid, groups.get(mid, mid), int(y[i]), f"{prob[i]:.10g}"])

    print(f"\nresults saved: {save_dir}/results.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
